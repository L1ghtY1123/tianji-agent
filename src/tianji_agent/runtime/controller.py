"""Compose model planning, evidence judgments and registered robot operations."""
import asyncio
import copy
import os
import time

from ..orchestration.decisions import DecisionsJudgments
from ..orchestration.fixed_tasks import fixed_graphs, resolve_route
from ..orchestration.visual_contracts import visual_needs
from ..orchestration.responses import ResponsesBudget, ResponsesCompiler
from ..orchestration.schema import (
    MissingInitialSubjects,
    TaskSpec,
    skill_catalog,
)
from ..orchestration.compilation_memory import CompilationMemory
from ..planning.observation_motion import observation_poses, source_view_evidence
from ..workcell.named_positions import task1_phases
from ..planning.timing import measured, timed_stage
from ..task_graph.decisions import ChoiceRequest, GraphDecisionRequest, GraphDecisionResult, JudgmentRequest
from ..memory.references import bound_identity_coverage_source
from ..memory.manager import MemoryManager
from ..perception.geometry.observation_geometry import observed_object
from ..perception.geometry.object_surface import require_grasp_surface
from ..robot_skills.operations import DESTINATION_ID, RobotOperations, configured_destination
from ..robot_skills.processing import ProcessingSkills
from ..robot_skills.unpack import VLAUnpack
from .runner import Runner, public_summary
from ..task_graph.registry import SkillSelectionError
from .skill_bindings import SceneObserveArguments, register_skills
from ..orchestration.visual_api import VisualAPI
from ..workcell.unpack import vla_unpack_configuration
from ..robot.errors import DiagnosticError, exception_details
from .diagnostics import failure_record, judgment_details, skill_error_result
from .execution_state import bind_failure_context, result_status
from .native_graph import NativeGraphExecutor
from .placement import discard_pose_request, invalidate_placement
from .support import check_task_source
from .task_ledger import PolicyTaskProgress


class PolicyController(RobotOperations, ProcessingSkills, Runner):
    """The composition root owns model calls; skills receive only bound state."""

    def __init__(self, *args, compiler=None, judgments=None, known_assets=None,
                 environment_assumptions=None, object_database=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.environment_assumptions = copy.deepcopy(environment_assumptions or {})
        register_skills(self)
        config = VisualAPI.from_environment()
        self.judgments = judgments or DecisionsJudgments(api_key=config.api_key, timeout_s=config.timeout_s)
        self.instance_directory = self.data_dir / 'instances'
        if object_database is not None:
            self.memory = MemoryManager(object_database, on_invalidated=self._invalidate_scene_facts)
        self.compiler = compiler or ResponsesCompiler(api_key=config.api_key,
            budget=ResponsesBudget(),
            compilation_memory=CompilationMemory(self.data_dir / 'compilation-memory.sqlite3'),
            timeout_s=float(os.environ.get('LUNA_RESPONSES_TIMEOUT_S', '600')),
            registry=self.registry, known_assets=known_assets, configured_regions={DESTINATION_ID: {
                'description': 'configured unmarked work area on the measured main table',
                'region': self.region}})
        self.unpack_effect = VLAUnpack(self.simulation)
        self.task_spec = None
        self.active_object_task = None
        self.object_tasks = {}
        self.graph_executor = None
        self.observation_epoch = 0

    def clear(self):
        super().clear()
        self.graph_executor = None

    def open_experiment_memory(self, run_id):
        self.graph_executor = None
        self.memory = MemoryManager.open(self.instance_directory, run_id, on_invalidated=self._invalidate_scene_facts)

    def _invalidate_scene_facts(self):
        self.state['facts'].update(scene_available=False, scene_ready=False, views_ready=False,
                                   observation_map_ready=False, observation_motion_scene_ready=False,
                                   grasp_plan_ready=False, place_plan_ready=False)

    async def start(self, instruction, *, experiment=None):
        if (self.state.get('partial_execution_failure')
                and self.simulation.robot_snapshot()['generation'] == self.state.get('generation')):
            raise ValueError('partial_execution_requires_operator_check')
        if self.holding_state is not None:
            raise ValueError('held_object_requires_operator_check')
        return await super().start(instruction, experiment=experiment)

    async def motor(self, function, *args, **kwargs):
        # Every dispatched actuator change invalidates previously captured evidence,
        # including a partially executed action that later fails.
        self._require_known_execution_state()
        step = self.state.get('current_step')
        receipt = None
        if step is not None:
            step.setdefault('motor_commands', []).append(function.__name__)
            if step['skill'] in ('execute_grasp', 'execute_place'):
                receipt = {'command': function.__name__, 'stage': step.get('stage'), 'disposition': 'uncertain'}
                step.setdefault('motor_receipts', []).append(receipt)
        self.state['facts'].update(observation_pose_ready=False, grasp_view_ready=False)
        self.state['facts']['task_verified'] = False
        self.observation_epoch += 1
        try:
            result = await super().motor(function, *args, **kwargs)
        except Exception as error:
            if receipt is not None:
                from ..robot.errors import rejected_dispatch
                details = getattr(error, 'details', None)
                if rejected_dispatch(details):
                    receipt['disposition'] = 'not_dispatched'
                if isinstance(details, dict):
                    receipt.update({k: details[k] for k in ('execution_id', 'dispatched', 'dispatch_uncertain',
                                                            'submitted_points') if k in details})
            raise
        if receipt is not None:
            receipt['disposition'] = 'completed'
        return result

    def _require_known_execution_state(self):
        if self.state.get('partial_execution_failure'):
            raise ValueError('partial_execution_requires_operator_check')

    def _record_partial_execution_failure(self, context, result):
        step = self.state.get('current_step') or {}
        if step.get('skill') == 'execute_place':
            from ..robot.errors import all_commands_rejected
            invalidate_placement(self, context)
            if (all_commands_rejected(step) and result.get('error_code') == 'trajectory_start_changed_after_collision_check'
                    and not (result.get('details') or {}).get('motion_cleanup_error')):
                return
        if (not step.get('motor_commands') and not step.get('effect_commands')
                or self.state.get('partial_execution_failure')):
            return
        failure = {**copy.deepcopy(result), 'partial_execution': copy.deepcopy(step)}
        self.state['partial_execution_failure'] = failure
        if self.task_progress is not None:
            self.record_failure(context, step.get('stage', step['skill']),
                                result.get('reason', 'partial_execution_unconfirmed'), failure)
        else:
            self.state['facts'].update(grasp_plan_ready=False, place_plan_ready=False)
            self.state['failed_step'] = copy.deepcopy(step)

    async def capture_observation(self, context, *, capture=None, bootstrap=False, after_time=None):
        if (context.get('single_transfer') and capture is None and not context.get('recovery_observation')
                and not context.get('recovery_view')
                and context.get('capture_authority') not in {'verify_placement', 'verify_unpack'}):
            raise DiagnosticError('single_transfer_frame_unavailable', {'purpose': context.get('capture_authority')})
        authority = context.get('capture_authority')
        if capture is None and not bootstrap and not authority:
            raise ValueError('observation_requires_graph_capture_contract')
        epochs = context.setdefault('capture_epochs', {})
        if capture is not None and epochs.get(capture['observation_id'], 0) != self.observation_epoch:
            raise ValueError('fresh_observation_required_after_action')
        view = context.get('observation_view') or {}
        after_return = (view.get('source') != 'task_start_capture' and view.get('gripper_open_verified')
                        and view['epoch'] == self.observation_epoch)
        if after_return and capture is None:
            after_time = max(after_time or 0., view['feedback_time'])
        trigger = (self.state.get('current_step') or {}).get('trigger') or {}
        if (capture is None and authority in {'verify_placement', 'verify_unpack'}
                and trigger.get('source') == 'recovery' and trigger.get('kind') == 'observation'):
            # A retry must be newer than the inconclusive triplet, not merely newer than the return.
            after_time = max(after_time or 0., context['latest_capture']['time'])
        result = await super().capture_observation(context, capture=capture, after_time=after_time)
        if after_return:
            from ..planning.observation_motion import at_open_observation_pose

            if not at_open_observation_pose(result, observation_poses(context['planning_settings'])):
                raise DiagnosticError('observation_pose_unconfirmed', {'observation_id': result['observation_id']})
        if capture is None:
            result['capture_authority'] = 'task_bootstrap' if bootstrap else authority
        epochs[result['observation_id']] = self.observation_epoch
        context['latest_capture'] = result
        return result

    async def capture_recovery_frame(self, context):
        previous = context['latest_capture']
        after_time = max(previous['time'], context['recovery_observation'].get('after_time') or previous['time'])
        capture = await self.capture_observation(context, after_time=after_time)
        if (capture['time'] <= after_time or capture['observation_id'] == previous['observation_id'] or capture['session_id'] != previous['session_id']
                or capture['generation'] != previous['generation'] or set(capture['views']) != {'1', '2', '3'}):
            raise DiagnosticError('recovery_capture_binding_changed', {'observation_id': capture['observation_id']})
        self.emit('recovery_capture', '恢复采集新的三路 RGBD', {**context['recovery_observation'],
                  'observation_id': capture['observation_id'], 'previous_observation_id': previous['observation_id']})
        return capture

    def _scene_analysis_scope(self, context, frame, checkpoint):
        from .grounding import retained_transfer_roles

        release_id = (context.get('post_place_capture') or {}).get('observation_id')
        next_input = bool(frame and (context.get('delivery_view') or {}).get('next_capture_id') == frame)
        release_frame = bool(release_id and release_id == frame and not next_input)
        # While an owned product awaits delivery, sensing serves its pickup, not a new source census.
        product_transfer = bool(context.get('pending_unpack_product')) and not next_input
        skip_role_binding = (product_transfer or bool(context.get('recovery_observation', {}).get('target_id')) or release_frame and (context.get('single_transfer') or checkpoint == 'post_place')
            or retained_transfer_roles(context['initial_plan'], context.get('grounded_refs'), self.task_progress))
        return release_frame, next_input, skip_role_binding

    def _has_current_scene_measurement(self, context, frame):
        from .observation_inputs import analysis_key

        previous = context.get('_observation_analysis') or {}
        measured = context.get('observation') or {}
        if (not previous.get('key') or previous.get('failure') or measured.get('return_motion')
                or measured.get('observation_id') != frame):
            return False
        _, _, scene_only = self._scene_analysis_scope(context, frame, 'initial')
        return previous['key'] == analysis_key(context, frame, 'initial', scene_only, self.memory.objects, self.memory.geometry.revision)

    def _scene_capture_rejection(self, context, capture):
        from ..robot_skills.observation import capture_reuse_rejection

        feedback = self.simulation.robot_snapshot(include_tcp=False, expected_generation=self.state['generation'])
        return capture_reuse_rejection(capture, feedback,
            epoch_matches=context.get('capture_epochs', {}).get(capture.get('observation_id')) == self.observation_epoch,
            now=time.monotonic(), max_age_s=None)

    async def capture_scene_observation(self, context, arguments, *, purpose='associate_objects'):

        args = SceneObserveArguments.model_validate(arguments)
        mode = args.capture_mode
        recovery = context.get('recovery_observation')
        if recovery and mode == 'fresh':
            capture = await self.capture_recovery_frame(context)
            if args.analysis_scope == 'return_motion':
                prior = context.get('post_place_capture') or {}
                receipt = context.get('release_receipt') or {}
                retreat = context.get('place_retreat_feedback') or {}
                from ..robot_skills.observation import stationary_capture_reference

                # An unsuccessful planning call can advance the skill epoch without moving the robot.
                if (not receipt.get('receipt_id') or prior.get('release_sample_id') != receipt.get('observation_id')
                        or capture['session_id'] != retreat.get('session_id') or capture['generation'] != retreat.get('generation')
                        or not stationary_capture_reference(prior, capture)):
                    raise DiagnosticError('return_release_frame_unavailable', {'observation_id': capture['observation_id']})
                capture['release_sample_id'] = prior['release_sample_id']
                context['post_place_capture'] = capture
            elif recovery.get('target_id') and context.get('delivery_view'):
                view = context['delivery_view']
                if (view['epoch'] != self.observation_epoch or view['generation'] != capture['generation']
                        or view['session_id'] != capture['session_id'] or capture['time'] <= view['feedback_time']):
                    raise DiagnosticError('next_input_frame_invalidated', {'observation_id': capture['observation_id']})
                view['next_capture_id'] = capture['observation_id']
                view.pop('source_presence', None)
            return capture
        capture = context.get('latest_capture')
        identifier = (capture or {}).get('observation_id')
        returned = context.get('delivery_view') or {}
        after_action = self._delivery_view_ready(context)
        if (not context.get('analyzed_capture_ids') and identifier
                and identifier == context.get('initial_capture', {}).get('observation_id')
                and context.get('capture_epochs', {}).get(identifier) == self.observation_epoch):
            mode = 'reuse_current'
        if args.analysis_scope == 'return_motion':
            if not context.get('post_place_capture'):
                raise DiagnosticError('return_release_frame_unavailable', {'observation_id': identifier})
            purpose = 'return_motion'
            after_action = False
        if args.analysis_scope == 'next_input':
            if not after_action:
                raise DiagnosticError('next_input_requires_verified_action_view', {})
            if self.task_spec.scope in {'all', 'count'} and not self.state['facts'].get('more_inputs'):
                raise DiagnosticError('next_input_not_required', {})
            mode = 'reuse_current' if returned.get('next_capture_id') else 'fresh'
        elif after_action:
            # After a real return, only a graph-authorized next input can require another survey.
            if not returned.get('next_capture_id'):
                more = (bool(set(self.task_spec.target_refs) - self.task_progress.completed_input_ids())
                        if self.task_spec.scope == 'ids' else self.state['facts'].get('more_inputs'))
                if not more:
                    raise DiagnosticError('next_input_not_required', {'scope': self.task_spec.scope})
            mode = 'reuse_current' if returned.get('next_capture_id') else 'fresh'
        initial_reference = bool(identifier and not context.get('analyzed_capture_ids')
            and identifier == context.get('initial_capture', {}).get('observation_id')
            == context.get('identity_reference', {}).get('observation_id'))
        reason = 'model_requested_fresh_capture'
        if capture is not None:
            reason = self._scene_capture_rejection(context, capture)
        if initial_reference and mode == 'reuse_current' and reason is not None:
            raise DiagnosticError('initial_reference_capture_invalidated', {
                'component': 'observation_provenance', 'observation_id': identifier,
                'reason': reason, 'scope': 'first_analysis_of_compilation_reference'})
        if args.analysis_scope == 'return_motion' and context.get('post_place_capture'):
            release_frame = context['post_place_capture']['observation_id']
            if identifier != release_frame or mode != 'reuse_current' or reason is not None:
                raise DiagnosticError('return_release_frame_unavailable', {
                    'expected_observation_id': release_frame, 'observation_id': identifier,
                    'reason': reason or 'release_capture_not_reused'})
        if (mode == 'fresh' and reason is None and not recovery and not after_action
                and purpose == 'associate_objects' and args.analysis_scope == 'scene'
                and self._has_current_scene_measurement(context, identifier)):
            mode = 'reuse_current'
        if context.get('single_transfer') and (mode == 'fresh' or reason is not None):
            raise DiagnosticError('single_transfer_frame_unavailable', {
                'purpose': purpose, 'requested_mode': mode, 'reason': reason or 'recapture_not_authorized',
                'observation_id': identifier})
        if after_action and returned.get('next_capture_id') and (identifier != returned['next_capture_id'] or reason is not None):
            raise DiagnosticError('next_input_frame_invalidated', {'observation_id': identifier, 'reason': reason})
        if mode == 'fresh':
            reason = 'model_requested_fresh_capture'
        after_time = returned['feedback_time'] if after_action and reason else None
        if args.analysis_scope == 'next_input' and mode == 'fresh':
            reason = 'pickup_after_motion'
            after_time = max(returned['feedback_time'], capture['time'])
        result = await self.capture_observation(context, capture=capture if reason is None else None,
                                                after_time=after_time)
        if after_action:
            if result['session_id'] != returned['session_id'] or result['generation'] != returned['generation']:
                raise DiagnosticError('next_input_frame_invalidated', {'observation_id': result['observation_id']})
            if result['observation_id'] != returned.get('next_capture_id'):
                returned.pop('source_presence', None)
            returned['next_capture_id'] = result['observation_id']
        context.pop('fine_capture', None)
        product_capture = context.get('unpacked_grasp_capture')
        if product_capture and product_capture['observation_id'] != result['observation_id']:
            # Drop only a stale sensing constraint; the product's verified RGB
            # references and lineage stay available to the new identity judgment.
            context.pop('unpacked_grasp_capture', None)
            context.pop('unpacked_grasp_target_id', None)
        usage = {'observation_id': result['observation_id'], 'capture_mode': mode,
                 'reused': reason is None, 'previous_observation_id': identifier,
                 'reason': reason or 'current_capture_versions_and_feedback_match',
                 'captured_monotonic_s': result.get('captured_monotonic_s'),
                 'reuse_scope': 'initial_reference_analysis' if initial_reference and reason is None else 'recent_current_capture',
                 'purpose': purpose, 'other_purpose_verdict_reused': False}
        context['observation_acquisition'] = usage
        self.emit('observation_reused' if reason is None else 'observation_acquired',
                  '复用当前观测图像' if reason is None else '采集新的观测图像', usage)
        return result

    async def _step(self, name, context, arguments, *, trigger):
        from ..robot_skills.return_pose import observation_motion_scene_ready

        self.check_generation()
        self.check_log()
        self.state['facts']['observation_motion_scene_ready'] = bool(
            self.state['facts'].get('scene_available')
            and observation_motion_scene_ready(context, collision=self.memory.collision.collision_snapshot()))
        self.begin_step(name)
        template_id = (self.state.get('active_policy_node') or {}).get('template_id')
        self.state['current_step'].update(arguments=arguments or {}, template_id=template_id, trigger=trigger)
        self._require_known_execution_state()
        started = time.monotonic()
        from .skill_effects import evaluate, check_effects

        contract = self.registry.contracts[name]
        final_return = (name == 'move_to_observe' and self.state['facts'].get('task_verified')
                        and context.get('completion_verification_epoch') == self.observation_epoch
                        and context.get('completion_verification_ledger_revision') == self.task_progress.ledger_revision)
        before = evaluate(self, context, contract.preconditions, arguments=arguments)
        facts = self.state['facts']
        if name == 'observe_scene' and context.get('recovery_view'):
            before.update(evaluate(self, context, ('recovery_bound',)))
            facts = {**facts, 'recovery_bound': before['recovery_bound']}
        inputs, input_error = context, None
        if name == 'update_scene' and all(before.values()):
            try:
                inputs = self._scene_inputs(context, bind_target=(arguments or {}).get('bind_target', False))
            except (ValueError, RuntimeError) as error:
                # Record a blocked input without hiding the original ID and measurement failure.
                before['scene_update_input'] = False
                input_error = error
        self.emit('skill_start', name, {'trigger': trigger, 'arguments': arguments, 'template_id': template_id,
                                       'target_id': self.state.get('target_id'),
                                       'preconditions': before, 'expected_effects': contract.expected_effects,
                                       'verify_by': contract.verify_by})
        effects = contract.provides
        unmet = {key: value for key, value in before.items() if value is not True}
        termination = None
        try:
            if input_error is not None:
                raise input_error
            if unmet:
                raise DiagnosticError('skill_precondition_unmet', {'skill': name, 'unmet': unmet})
            # The approach consumes the reviewed triplet. motor() advances the epoch at dispatch.
            if contract.invalidates_observation and name != 'prepare_unpack':
                self.observation_epoch += 1
            if contract.captures_observation:
                context['capture_authority'] = name
            result = await self.registry.execute(name, facts, inputs, arguments)
            termination = 'returned'
            if name == 'update_scene':
                self._check_mapping_frame(context, inputs['observation'], inputs['target_id'])
                snapshot = result.pop('collision_snapshot', None)
                scene_evidence = result.pop('scene_evidence', None)
            status = result_status(result)
            if status in {'success', 'empty'} and status not in contract.outcomes:
                raise DiagnosticError('undeclared_skill_outcome', {'skill': name, 'status': status})
            if status == 'success':
                missing = [key for key in contract.outputs if key not in result]
                if missing:
                    raise DiagnosticError('skill_output_missing', {'skill': name, 'missing': missing})
            after = check_effects(self, context, contract, result, status)
            unverified = {k: v for k, v in after.items() if k not in contract.verify_by and v is not True}
            if status in ('success', 'empty') and unverified:
                status = 'failure' if False in unverified.values() else 'unknown'
                result = {'success': False, 'status': status, 'reason': 'skill_effect_unconfirmed',
                          'details': {'unconfirmed': unverified, 'execution_result': result}}
            if status not in {'failure', 'unknown'}:
                self.check_generation()
            if name == 'update_scene':
                if status == 'success':
                    from .transfer_skills import accept_transfer_scene
                    self.archive_scene(result, scene_evidence, snapshot)
                    self.state['scene_evidence'] = scene_evidence
                    accept_transfer_scene(self, context, inputs)
                else:
                    self.memory.collision.invalidate()
        except (Exception, asyncio.CancelledError) as error:
            if name == 'update_scene' and before.get('no_held_target'):
                self.memory.collision.invalidate()
            if name == 'observe_scene':
                invalidate_placement(self, context, zone=True)
            for fact in effects:
                self.state['facts'][fact] = False
            for fact, value in self.registry.contracts[name].failure_effects.items():
                if value is None:
                    self.state['facts'].pop(fact, None)
                else:
                    self.state['facts'][fact] = value
            failure = skill_error_result(error, self.state, arguments or {})
            if termination is None:
                if unmet or isinstance(error, SkillSelectionError):
                    termination = 'not_started'
                elif isinstance(error, asyncio.CancelledError):
                    termination = 'cancelled'
                elif isinstance(error, TimeoutError):
                    termination = 'timeout'
                else:
                    termination = 'exception'
            self.emit('skill_error', name, {'result': failure, 'termination': termination,
                                            'duration_s': time.monotonic() - started})
            self._record_partial_execution_failure(context, failure)
            raise
        finally:
            context.pop('capture_authority', None)
            self.state['facts']['observation_motion_scene_ready'] = bool(
                self.state['facts'].get('scene_available')
                and observation_motion_scene_ready(context, collision=self.memory.collision.collision_snapshot()))
            if not unmet and contract.invalidates_observation:
                # A new raw result photograph is not an ID-associated objects
                # observation. Successful provides below may explicitly restore it.
                self.state['facts']['observed'] = False
                self.state['facts']['capture_ready'] = False
                self.state['facts']['initial_capture'] = False
                self.state['facts']['task_verified'] = False
        if final_return and status == 'success':
            # Motion invalidates camera geometry. Preserve the earlier semantic proof with its original epoch.
            context['final_return_epoch'] = self.observation_epoch
            self.state['facts']['task_verified'] = True
        for fact in effects:
            self.state['facts'][fact] = status == 'success'
        if status == 'success' and name in {'observe_scene', 'clear_obstructing_arm'}:
            self.state['facts'].update(contract.planning_effects)
            if (arguments or {}).get('analysis_scope') == 'return_motion':
                self.state['facts'].update(objects_ready=False, grasp_view_ready=False, views_ready=False)
        if status in {'failure', 'unknown'}:
            for fact, value in self.registry.contracts[name].failure_effects.items():
                if value is None:
                    self.state['facts'].pop(fact, None)
                else:
                    self.state['facts'][fact] = value
            self._record_partial_execution_failure(context, result)
        self.emit('skill_complete', name, {'termination': termination, 'result': result, 'status': status,
                                           'expected_effects': after,
                                           'provided_facts': {key: self.state['facts'].get(key) for key in effects},
                                           'duration_s': time.monotonic() - started})
        if self.task_progress is not None:
            self.state['task_bindings'] = copy.deepcopy(self.task_bindings)
            if name.startswith('verify_') or name == 'observe_scene':
                objects = self.sync_memory(context)
                calls = [event for event in self.events if event['kind'] == 'vision_model_call'
                         and event.get('invocation_id') == self.state['current_step']['invocation_id']]
                self.emit('objects_snapshot', '时间记忆数据库快照', {
                    'checkpoint': name, **self.memory_state(objects=objects),
                    'model_event_ids': [event['id'] for event in calls],
                    'evidence_source': (result.get('surface_release', {}).get('source') or result.get('container_entry', {}).get('source') or
                        result.get('holding_presence', {}).get('source') or
                        result.get('visual_evidence', {}).get('source') or result.get('source') or 'visual_checkpoint')})
        return result, {key: checked for key, checked in after.items() if key not in contract.verify_by}

    @measured('memory_checkpoint')
    def record_object_observation(self, context, observation):
        from .memory import geometry_update

        measured = geometry_update(observation)
        visible_ids = self.memory.commit_observation(context['latest_capture'], observation,
                                                     run_id=self.run_id, step=self.state['current_step'])
        self.geometry_measurements.update(measured.measurements)
        return visible_ids

    async def _route_task(self):
        graphs = fixed_graphs()
        self.judgments.audit, done = self.visual_audit_sink()
        try:
            options = {key: entry['description'] for key, entry in graphs.items()}
            result = await self.call_algorithm(self.judgments.route_task, self.state['instruction'], options)
        finally:
            done.set()
        self.check_generation()
        decision = result['judgments']['task_route']['value']
        fixed, route = resolve_route(graphs, decision, self.state['instruction'])
        route['request_hash'] = result['evidence']['request_hash']
        self.state['task_route'] = route
        self.emit('task_route', '任务路由 · ' + route['name'], route)
        return fixed

    async def _bootstrap(self, context, fixed):
        world = self.simulation.world_id
        if world is None:
            raise DiagnosticError('robot_world_identity_unavailable', {})
        self.memory.bind_world(world)
        self.compiler.scene_context['grasp_parameter_defaults'] = {
            'rag_mount_advance_m': context['planning_settings']['rag_mount_advance_m']}
        from ..workcell.named_positions import TABLE_NAME, position_settings
        self.compiler.scene_context['environment_assumptions'] = copy.deepcopy(self.environment_assumptions)
        self.compiler.scene_context['completion_requirements'] = copy.deepcopy(
            self.environment_assumptions.get('completion_requirements', {}))
        self.compiler.configured_regions[DESTINATION_ID] = {
            'description': '桌面放置位置A, reserved for task1 only. Fixed Link_Base XY in metres.',
            'region': position_settings(context['planning_settings'], TABLE_NAME)}
        self.compiler.scene_context.setdefault('capabilities', {})['vla_unpack'] = vla_unpack_configuration()
        if self.compiler.compilation_memory is not None:
            self.compiler.compilation_memory.bind_context({
                'planning_settings': context['planning_settings'],
                'environment_assumptions': self.environment_assumptions,
                'known_assets': self.compiler.known_assets,
                'configured_regions': self.compiler.configured_regions,
                'skill_detail': self.compiler.skill_detail})
        initial = context['initial']
        capture = await self.capture_observation(context, bootstrap=True, after_time=initial['time'])
        from ..robot.errors import BaseFeedbackError
        if capture['session_id'] != initial['session_id']:
            raise BaseFeedbackError('initial_capture_session_changed')
        from ..planning.observation_motion import observation_view
        feedback = await asyncio.to_thread(self.simulation.joint_feedback, self.state['generation'], refresh=True)
        from ..planning.observation_motion import collision_mapping_scope
        self._check_mapping_frame(context, capture)
        collision_mapping_scope(capture, feedback)
        if (capture['generation'], capture['session_id']) != (feedback['generation'], feedback['session_id']):
            raise BaseFeedbackError('initial_capture_session_changed')
        goals = observation_poses(context['planning_settings'])
        view = observation_view(capture, self.observation_epoch, capture_id=capture['observation_id'], goals=goals)
        context['observation_view'] = view
        ready = self._observation_view_ready(context, feedback)
        if not ready:
            context['observation_view'] = None
        self.state['facts']['observation_pose_ready'] = ready
        self.compiler.initial_facts = {
            **getattr(self.compiler, 'initial_facts', {}), 'observation_pose_ready': ready}
        self.record_observation(capture, 'initial')
        audit, done = self.visual_audit_sink()
        self.compiler.audit = audit
        try:
            self.compiler.memory_reference = self.memory.reference()
            plan = await self.call_algorithm(self.compiler.compile, capture, instruction=self.state['instruction'],
                                             fixed=fixed)
            if isinstance(plan, MissingInitialSubjects):
                raise DiagnosticError('required_initial_subject_not_visible', {
                    'message': '首帧三台相机均未见任务所需物体：' + '、'.join(plan.missing_required_subjects),
                    'missing_required_subjects': plan.missing_required_subjects, 'component': 'responses',
                    'observation_id': capture['observation_id']})
            if not plan.task.supported:
                raise ValueError('task_capability_missing:' + plan.task.reason)
            from ..perception.instances.observation_labels import proposal_box_labels

            self.record_annotation(capture, proposal_box_labels(capture, plan.scene_inventory))
            self.emit('responses_localization', 'Responses 已定位首帧物体并关联任务角色', {
                'observation_id': capture['observation_id'], 'generation': capture['generation'],
                'declared_objects': [row.model_dump(mode='json') for row in plan.declared_objects],
                'scene_inventory': [row.model_dump(mode='json') for row in plan.scene_inventory],
                'task_selectors': [row.model_dump(mode='json') for row in plan.task_selectors],
                'destination_regions': [row.model_dump(mode='json') for row in plan.destination_regions]})
        finally:
            done.set()
        # Symbolic refs stay in the graph. No permanent identity is allocated during compilation.
        self.task_spec = plan.task
        self.task_bindings = {'entity_ref_bindings': {}}
        from ..task_graph.graph import direct_single_transfer
        self.policy_graph = plan.graph
        self.object_tasks = {}
        self.active_object_task = None
        context.update(initial_plan=plan, initial_capture=capture, latest_capture=capture, grounded_refs={},
                       identity_reference={'entities': {}, 'identity_references': {}})
        self.state['facts'].update(capture_ready=True, initial_capture=True, task_grounded=False)
        self.task_progress.configure_task(self.task_spec, [])
        self.task_progress.task1_required = (not any(scope.task for scope in plan.graph.subgraphs)
            and 1 in task1_phases(plan.task.model_dump(), [s.model_dump() for s in plan.task_selectors]))
        context['single_transfer'] = direct_single_transfer(plan.task.model_dump()) and not self.task_progress.task1_required
        uncertain = [s for s in plan.grounding_selectors() if s.initial_visibility == 'uncertain']
        if uncertain:
            from ..task_graph.grounding import InitialSubjectUnconfirmed
            from .grounding import prepare_grounding

            self.begin_step('initial_visibility_check')
            quotes = tuple(dict.fromkeys(s.scene_quote for s in uncertain))
            try:
                await prepare_grounding(self, context, capture, initial=True, initial_probe_quotes=quotes)
            except InitialSubjectUnconfirmed as error:
                raise DiagnosticError('initial_subject_unconfirmed', {
                    'message': '首帧 RGBD 未能确认任务所需物体：' + error.quote,
                    'subjects': [error.quote], 'observation_id': capture['observation_id']}) from error
            missing = [s.instruction_quote or s.scene_quote for s in uncertain if not context['grounded_refs'].get(s.ref)]
            if missing:
                raise DiagnosticError('initial_subject_unconfirmed', {
                    'message': '首帧 RGBD 未能确认任务所需物体：' + '、'.join(missing),
                    'subjects': missing, 'observation_id': capture['observation_id'],
                    'missing_evidence': context.get('_grounding_attempt', {}).get('details', {}).get('missing_evidence', [])})
        self.state.update(task_spec=self.task_spec.model_dump(mode='json'),
                          policy_graph=self.policy_graph.model_dump(mode='json'))
        catalog = skill_catalog(self.registry)
        self.emit('skill_catalog', '本次任务的技能契约', {'skills': catalog})
        self.emit('skill_program', '已校验主图和展开的子图', self.state['policy_graph'])

    async def observe(self, context, *, checkpoint=None, capture=None, camera_ids=None,
                      purpose=None):
        checkpoint = checkpoint or 'initial'
        from .grounding import prepare_grounding
        from .observation_inputs import analysis_key

        capture = await self.capture_observation(context, capture=capture)
        release_frame, next_input, skip_role_binding = self._scene_analysis_scope(
            context, capture['observation_id'], checkpoint)
        travel = purpose == 'return_motion'
        if travel:
            next_input, skip_role_binding = False, True

        def current_key():
            return analysis_key(context, capture['observation_id'], checkpoint, skip_role_binding,
                self.memory.objects, self.memory.geometry.revision)

        key = current_key()
        previous = context.get('_observation_analysis', {})
        if not travel and previous.get('key') == key and not (context.get('observation') or {}).get('return_motion'):
            if previous.get('failure'):
                raise DiagnosticError('observation_unchanged_since_failed_analysis', {
                    'previous_failure': previous['failure'], 'observation_id': capture['observation_id'],
                    'required_evidence': 'Change viewpoint or identity inputs; identical pixels are not new evidence.'})
            if context.get('observation', {}).get('observation_id') == capture['observation_id']:
                self.emit('observation_analysis_reused', '复用未变化的场景观测结果',
                    {'observation_id': capture['observation_id'], 'action_epoch': self.observation_epoch})
                return context['observation']
        invalidate_placement(self, context, zone=True)
        try:
            await prepare_grounding(self, context, capture, scene_only=skip_role_binding, next_input=next_input,
                                    for_motion=travel)
            if purpose == 'next_input' and self.task_spec.scope == 'all':
                presence = self._source_presence(context, capture['observation_id'])
                if presence['judgments']['source_has_remaining_input']['status'] != 'yes':
                    raise DiagnosticError('source_inventory_changed', presence['evidence'])
                context['delivery_view']['source_presence'] = presence
            observation = await Runner.observe(self, context, checkpoint=checkpoint, capture=capture,
                camera_ids=['1', '2', '3'], purpose='return_motion' if travel else 'geometry')
        except (ValueError, RuntimeError) as error:
            if any(word in str(error) for word in ('unknown', 'uncertain', 'identity_unresolved')):
                context['_observation_analysis'] = {'key': current_key(), 'failure': str(error)}
            raise
        if travel:
            # Motion sensing cannot grant target selection or claim the next work item.
            self.sync_memory(context)
            return observation
        # A configured work area is an explicit prior, not a visually invented marker.
        plan = context['initial_plan']
        referenced = {row.ref for row in plan.destination_regions if row.source == 'configured'}
        for spec in (plan.task, *(scope.task for scope in plan.graph.subgraphs if scope.task is not None)):
            referenced.update((spec.source_ref, spec.destination_ref, spec.work_area_ref, *spec.allowed_intermediate_refs,
                               *(condition.reference_ref for condition in spec.placement_conditions)))
        for identifier, configuration in self.compiler.configured_regions.items():
            # Planning binds a configured region to a measured support before the transfer.
            if release_frame or checkpoint == 'post_place' or identifier not in referenced:
                continue
            region = configured_destination(observation, configuration.get('region', self.region),
                identifier=identifier, support_id=self.task_bindings.get('support_id'))
            observation['objects'] = [obj for obj in observation['objects'] if obj['id'] != identifier]
            observation['objects'].append(region)
            self.planning_regions[identifier] = copy.deepcopy(region)
        context.update(observation=observation, objects_observation=copy.deepcopy(observation))
        self.sync_memory(context)
        context['_observation_analysis'] = {'key': current_key()}
        return observation

    def _refresh_observed_support(self, context, identifier, task):
        entities = self.memory.objects.entities()
        try:
            proof = check_task_source(self, context, identifier, task, entities)
        except DiagnosticError as error:
            self.emit('task_source_measurement', '当前任务来源核验记录', error.details)
            self.sync_memory(context)
            raise
        if proof is None:
            return
        capture = context['latest_capture']
        from ..memory.contracts import ObjectOperation
        self.memory.record_operation(ObjectOperation(entity_id=identifier,
            event_key=self.run_id + ':' + self.state['current_step']['invocation_id'] + ':support',
            kind='observed_support', observation_id=capture['observation_id'],
            observed_support=copy.deepcopy(proof), evidence=copy.deepcopy(proof)))
        if identifier in self.task_progress.records:
            self.task_progress.records[identifier]['observed_support'] = copy.deepcopy(proof)
        self.task_progress.ledger_revision += 1
        for snapshot in (context.get('observation', {}), context.get('objects_observation', {})):
            if snapshot.get('observation_id') != capture['observation_id']:
                continue
            for records in (snapshot.get('scene_entities', {}), snapshot.get('object_memory_snapshot', {}).get('entities', {})):
                if identifier in records:
                    records[identifier]['observed_support'] = copy.deepcopy(proof)
        title = 'Responses 已确认当前支撑关系' if proof.get('source_id') else '任务未限定取件来源'
        self.emit('observed_support_refreshed', title, proof)
        self.sync_memory(context)

    @measured('memory_sync')
    def sync_memory(self, context):
        objects = self.memory.objects.snapshot()
        reference = context.get('identity_reference')
        if reference is not None:
            reference['object_memory_snapshot'] = objects
            reference['entities'] = self.memory.active_entities()
            with timed_stage('memory_sync_rgbd_reference'):
                stored = self.memory.reference(reference['entities'])
            reference['identity_references'] = stored['identity_references']
            reference['previous_observation_id'] = stored['previous_observation_id']
        return objects

    def _check_source_view(self, observation):
        """Validate only the identities attached to current measured geometry."""
        visual = observation.get('visual_identity', {})
        coverage = visual.get('identity_coverage', {})
        measured = {item['id'] for item in observation['objects']
                    if item.get('kind') not in {'table', 'marker'}}
        if (not bound_identity_coverage_source(observation)
                or not measured.issubset(coverage.get('accepted_entity_ids', []))):
            raise DiagnosticError('source_objects_unknown', {
                'component': 'current_identity_evidence',
                'observation_id': observation['observation_id'],
                'identity_coverage': copy.deepcopy(coverage),
                'measured_entity_ids': sorted(measured)})

    def _classify_task_inputs(self, context):
        """Use the current Responses role binding for collection membership."""
        observation = context['observation']
        confirmed = context.get('_grounding_attempt', {})
        summary = confirmed.get('summary', {})
        inputs = None
        if self.task_spec.scope == 'ids':
            inputs = set(self.task_spec.target_refs)
        elif confirmed.get('status') == 'success' and summary.get('observation_id') == observation['observation_id']:
            refs = summary['entity_ref_bindings']
            inputs = set()
            for selector in context['initial_plan'].task_selectors:
                if selector.selection.role == 'target' and selector.ref in refs:
                    value = refs[selector.ref]
                    inputs.update(value if isinstance(value, list) else [value])
        unresolved = []
        for obj in observation['objects']:
            identifier = obj['id']
            if self.task_progress.membership.get(identifier) != 'unknown':
                continue
            if inputs is None:
                unresolved.append({'entity_id': identifier, 'reason': 'current_role_binding_required'})
            else:
                self.task_progress.membership[identifier] = 'required' if identifier in inputs else 'excluded'
        return unresolved

    def _observation_view_ready(self, context, feedback=None):
        from ..planning.observation_motion import at_open_observation_pose, current_observation_view
        if feedback is None:
            feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
        goals = observation_poses(context['planning_settings'])
        if (context.get('holding') or self.holding_state or not feedback.get('arms_idle')
                or feedback.get('enable_state') != {'A': 0, 'B': 0} or feedback.get('readiness_errors')
                or feedback.get('generation') != self.state['generation']
                or feedback.get('session_id') != context['latest_capture']['session_id']):
            return False
        view = context.get('observation_view') or {}
        if view.get('epoch') == self.observation_epoch:
            return current_observation_view(view, feedback, self.observation_epoch, goals)
        if not at_open_observation_pose(feedback, goals):
            return False
        # A stopped action can already satisfy the pose without a return command.
        context['observation_view'] = {'source': 'measured_observation_pose', 'epoch': self.observation_epoch,
            'generation': feedback['generation'], 'session_id': feedback['session_id'],
            'feedback_time': feedback['time'], 'gripper_open_verified': True}
        return True

    def _delivery_reference_frame(self, context):
        # The opening event or pre-policy image must precede the current review frame.
        returned = context.get('delivery_view') or {}
        if returned.get('processed_input_id'):
            records = self.task_progress.records
            root = records.get(returned['processed_input_id'], {})
            child = records.get(root.get('output_entity_id'), {})
            proof = child.get('creation_evidence') or {}
            if (proof.get('input_entity_id') == returned['processed_input_id']
                    and proof.get('process_id') == returned.get('process_id')
                    and proof.get('observation_id') == returned.get('review_observation_id')
                    and proof.get('request_hash') == returned.get('request_hash')):
                return proof['before_observation_id']
            return None
        frame = (context.get('post_place_capture') or {}).get('release_sample_id')
        return frame if frame and frame == returned.get('release_id') else None

    def _check_mapping_frame(self, context, observation, target_id):
        """Check the capture chain for the requested map."""

        frame = observation.get('observation_id')
        if (not frame or frame != (context.get('latest_capture') or {}).get('observation_id')
                or frame != context['observation'].get('observation_id')
                or observation.get('generation') != self.state['generation']
                or context.get('capture_epochs', {}).get(frame) != self.observation_epoch):
            raise ValueError('collision_mapping_capture_stale')
        returned = context.get('delivery_view') or {}
        next_input = bool(returned.get('next_capture_id') == frame)
        if target_id and (target_id != self.state.get('target_id') or not self.memory.has_measurement(context['observation'])):
            raise ValueError('collision_selection_target_changed')
        if target_id and (returned or context.get('pending_transfer')) and (
                not next_input or not returned.get('request_hash') or not self._delivery_view_ready(context)):
            raise ValueError('collision_mapping_return_evidence_stale')
        reference = self._delivery_reference_frame(context)
        if next_input and (returned.get('epoch') != self.observation_epoch
                           or returned.get('generation') != observation.get('generation')
                           or not reference or reference == frame):
            raise ValueError('collision_mapping_return_evidence_stale')

    def _delivery_view_ready(self, context):
        view = context.get('delivery_view') or {}
        frame = context.get('latest_capture') or {}
        if (view.get('epoch') != self.observation_epoch or view.get('generation') != self.state['generation']
                or view.get('session_id') != frame.get('session_id') or not self._delivery_reference_frame(context)):
            return False
        if not view.get('next_capture_id'):
            return self._observation_view_ready(context)
        return (view['next_capture_id'] == frame.get('observation_id')
                and not self._scene_capture_rejection(context, frame))

    async def _remaining_inputs(self, context):
        completed = self.task_progress.completed_input_ids()
        spec = self.task_spec
        returned = context.get('delivery_view') or {}
        if not self._delivery_view_ready(context):
            raise DiagnosticError('next_input_requires_verified_action_view', {})
        outstanding = set(self.task_progress.input_ids) - completed
        if outstanding and 'vla_unpack' in spec.processing:
            return {'status': 'unknown', 'reason': 'selected_input_unfinished', 'input_ids': sorted(outstanding)}
        if (not self.task_progress.input_ids or outstanding and (
                spec.scope != 'ids' or not all(self.task_progress.verified_staging(i) for i in outstanding))):
            return {'status': 'unknown', 'reason': 'delivery_not_verified'}
        if spec.scope == 'ids':
            more = bool(set(spec.target_refs) - completed)
        elif spec.scope == 'count':
            more = len(completed) < spec.quantity
        else:
            if 'source_presence' not in returned:
                from .grounding import prepare_grounding

                # Use the review until a motion or an authorized rescan invalidates its frame.
                frame = context['latest_capture']
                if not returned.get('next_capture_id'):
                    frame = await self.capture_observation(context, after_time=max(returned['feedback_time'], frame['time']))
                    if frame['session_id'] != returned['session_id'] or frame['generation'] != returned['generation']:
                        raise DiagnosticError('next_input_frame_invalidated', {'observation_id': frame['observation_id']})
                    returned['next_capture_id'] = frame['observation_id']
                await prepare_grounding(self, context, frame, next_input=True, census_only=True)
                returned['source_presence'] = self._source_presence(context, frame['observation_id'])
            status = returned['source_presence']['judgments']['source_has_remaining_input']['status']
            if status == 'unknown':
                return {'status': 'unknown', 'reason': 'source_visibility_unconfirmed'}
            more = status == 'yes'
        reference = 'process_id' if returned.get('processed_input_id') else 'release_id'
        return {'status': 'success' if more else 'empty', reference: returned[reference],
                'completed_ids': sorted(completed)}

    def _source_presence(self, context, frame):
        result = context.get('responses_source', {})
        if (result.get('observation_id') != frame or result.get('generation') != self.state['generation']
                or not result.get('request_hash')):
            raise DiagnosticError('source_survey_frame_mismatch', {'observation_id': frame})
        status = {'HAS_MATCH': 'yes', 'EMPTY_CONFIRMED': 'no', 'NOT_COVERED': 'unknown'}.get(result['status'])
        if status is None:
            raise DiagnosticError('source_survey_not_requested', result)
        return {'judgments': {'source_has_remaining_input': {'status': status}}, 'evidence': result}

    def _require_next_input_view(self, context):
        observation = context.get('observation') or {}
        frame = observation.get('observation_id')
        if (not frame or not self._delivery_view_ready(context)
                or frame != context['delivery_view'].get('next_capture_id')
                or frame != (context.get('latest_capture') or {}).get('observation_id')
                or observation.get('generation') != self.state['generation']
                or context.get('capture_epochs', {}).get(frame) != self.observation_epoch
                or observation.get('return_motion') or not self.memory.has_measurement(observation)):
            raise DiagnosticError('next_selection_requires_current_observation', {'observation_id': frame})
        if self.task_spec.scope == 'all' and self._source_presence(context, frame)['evidence']['status'] != 'HAS_MATCH':
            raise DiagnosticError('source_inventory_changed', {'observation_id': frame})

    async def _bind_next_transfer(self, context, phase):
        previous = self.task_progress
        view = context.get('delivery_view') or {}
        presence = view.get('source_presence', {}).get('judgments', {}).get('source_has_remaining_input', {})
        source_empty = (previous.task_spec.scope == 'all' and presence.get('status') == 'no'
                        and self._delivery_view_ready(context))
        progress = previous.next_transfer(self.memory.history, phase, source_empty, run_id=self.run_id,
                                          entities=self.memory.objects.entities())
        plan = context['initial_plan']
        progress.task1_required = phase in task1_phases(plan.task.model_dump(),
            [s.model_dump() for s in plan.task_selectors])
        task, history = progress.task_spec, progress.phase_history
        target = task.target_refs[0]
        self.task_spec, self.task_progress = task, progress
        self.task_bindings.update(source_id=task.source_ref, destination_id=task.destination_ref)
        self.graph_executor.bindings.update({'$source': task.source_ref, '$destination': task.destination_ref})
        self.state.update(task_spec=task.model_dump(mode='json'), task_bindings=copy.deepcopy(self.task_bindings))
        self.reset_transfer(context)
        from .transfer_skills import finish_handoff
        finish_handoff(self, context)
        for key in ('_grounding_attempt', '_observation_analysis', 'responses_target_order', 'responses_source'):
            context.pop(key, None)
        self.state['facts'].update(observed=False, grasp_view_ready=False)
        self.emit('selection_evidence', '前序交付已核验，绑定下一阶段目标', history[-1])
        return {'status': 'success', 'phase': phase, 'selected_id': target, 'proof': history[-1]}

    def _require_pickup_surface(self, observation, identifier):
        task = self.active_object_task or self.task_spec
        record = self.task_progress.records.get(identifier, {})
        if ('vla_unpack' in task.processing and not task.work_area_ref
                and not record.get('input_entity_id') and not record.get('transfers')):
            return  # An in-place unpack has no pickup of the wrapped input.
        require_grasp_surface(observed_object(observation, identifier))

    def _input_order(self, context, completed):
        if self.task_spec.selection_order == 'explicit':
            return [i for i in self.task_spec.target_refs if i not in completed][:1]
        return [i for i in context.get('responses_target_order', ()) if i not in completed]

    async def _select_target(self, context):
        observation = context['observation']
        completed = self.task_progress.completed_input_ids()
        pending = set(self.task_progress.input_ids) - completed
        if pending:
            return {'status': 'failure', 'success': False, 'reason': 'selected_input_unfinished',
                    'input_ids': sorted(pending)}
        if (context.get('pending_unpack_product') or {}).get('input_entity_id') in completed:
            context.pop('pending_unpack_product', None)
        if completed and (self.task_spec.quantity is None or len(completed) < self.task_spec.quantity):
            self._require_next_input_view(context)
        if self.task_spec.quantity is not None and len(completed) >= self.task_spec.quantity:
            return {'status': 'empty', 'success': False, 'reason': 'requested_quantity_selected'}
        unresolved_membership = self._classify_task_inputs(context)
        candidates = [obj for obj in observation['objects']
            if self.task_progress.membership.get(obj['id']) == 'required'
            and obj['id'] not in completed
            and not self.task_progress.records.get(obj['id'], {}).get('input_entity_id')
            and self.task_progress.records.get(obj['id'], {}).get('status') not in {'consumed', 'completed', 'deferred'}
            and (self.task_spec.scope != 'ids' or obj['id'] in self.task_spec.target_refs)]
        # Object membership comes from committed memory; the current observation
        # supplies measurement and visibility, never a second independent queue.
        active = self.memory.active_entities()
        candidates = [obj for obj in candidates if obj['id'] in active]
        if candidates:
            eligible = {obj['id'] for obj in candidates}
            order = self._input_order(context, completed)
            if self.task_spec.selection_order in {'left_to_right', 'right_to_left'}:
                source = context.get('responses_source') or {}
                if (source.get('observation_id') != observation['observation_id']
                        or source.get('generation') != self.state['generation']
                        or not (source.get('spatial_order') or {}).get('confirmed')):
                    return {'status': 'failure', 'reason': 'target_spatial_order_unconfirmed'}
                order = order[:1]
            selected = next((i for i in order if i in eligible), None)
            if selected is None:
                return {'status': 'failure', 'reason': 'ranked_target_not_measured'}
            self._require_pickup_surface(observation, selected)
            # Keep the previous delivery evidence intact until selection succeeds.
            pose_facts = {key: self.state['facts'].get(key, False)
                          for key in ('observation_pose_ready', 'grasp_view_ready', 'objects_ready')}
            self.reset_transfer(context)
            self.state['facts'].update(pose_facts)
            return {'status': 'success', 'success': True, 'selected_id': selected,
                    'observation_id': observation['observation_id'], 'selection_evidence': [context['responses_source']]}
        unresolved = observation.get('visual_identity', {}).get('unassociated_candidates', [])
        details = {'unassociated_candidates': copy.deepcopy(unresolved),
                   'unresolved_membership': unresolved_membership}
        missing_requested = set(self.task_spec.target_refs) - completed if self.task_spec.scope == 'ids' else set()
        if missing_requested:
            return {'status': 'unknown', 'success': False, 'reason': 'target_identity_unresolved',
                    'details': {**details, 'missing_entity_ids': sorted(missing_requested)}}
        if unresolved_membership:
            return {'status': 'unknown', 'success': False, 'reason': 'target_identity_unresolved', 'details': details}
        if completed:
            return {'status': 'unknown', 'success': False, 'reason': 'remaining_input_unlocalized', 'details': details}
        if self.task_spec.scope == 'all':
            presence = self._source_presence(context, observation['observation_id'])
            answer = presence['judgments']['source_has_remaining_input']['status']
            if answer != 'no':
                return {'status': 'failure', 'reason': 'remaining_input_unlocalized' if answer == 'yes'
                        else 'source_visibility_unconfirmed', 'details': presence}
            return {'status': 'empty', 'success': False, 'reason': 'source_confirmed_empty',
                    'observation_id': observation['observation_id'], 'source_presence': presence}
        return {'status': 'empty', 'success': False, 'reason': 'no_current_eligible_input',
                'observation_id': observation['observation_id'], 'details': details}

    async def _ground_task(self, context):
        from .grounding import prepare_grounding
        capture = (await self.capture_recovery_frame(context) if context.get('recovery_observation')
                   else context['latest_capture'])
        return await prepare_grounding(self, context, capture,
                                       initial=not self.state['facts'].get('task_grounded'))

    async def _observe_scene(self, context, *, analysis_scope, capture_mode):
        arguments = {'analysis_scope': analysis_scope, 'capture_mode': capture_mode}
        if analysis_scope == 'return_motion':
            from .return_geometry import observe_process_return, observe_release_return

            if context.get('recovery_view'):
                from .recovery_view import observe_recovery_scene
                return await observe_recovery_scene(self, context)
            if self.state['facts'].get('unpack_pending') or (context.get('delivery_view') or {}).get('processed_input_id'):
                return await observe_process_return(self, context)
            capture = await self.capture_scene_observation(context, arguments, purpose='return_motion')
            return await observe_release_return(self, context, capture)

        capture = await self.capture_scene_observation(context, arguments)
        measured = await self.observe(context, checkpoint='initial', capture=capture, purpose=analysis_scope)
        context['observation_pose_capture_id'] = measured['observation_id']
        context['observation_pose_reference'] = {
            key: copy.deepcopy(measured[key]) for key in ('observation_id', 'time', 'arms')}
        self._check_source_view(measured)
        if analysis_scope == 'next_input':
            context['observation_purpose'] = 'next_input'
            order = self._input_order(context, self.task_progress.completed_input_ids())
            if order:
                self._require_pickup_surface(measured, order[0])
        return measured

    def _scene_inputs(self, context, *, bind_target):
        """Resolve one snapshot for the entire call. The publisher receives no task or handoff state."""
        from ..scene.request import require_resolved_identity

        measured = context['observation']
        target = self.state['target_id'] if bind_target else None
        self._check_mapping_frame(context, measured, target)
        evidence = None
        if bind_target:
            evidence = source_view_evidence(measured, observed_object(measured, target))
            if not evidence['views_ready']:
                raise ValueError('current_target_geometry_required')
        observation = self.memory.scene_input(measured)
        require_resolved_identity(observation)
        return {'observation': observation, 'target_id': target, 'view_evidence': evidence,
                'planning_settings': context['planning_settings']}

    async def _move_to_observe(self, context, *, viewpoint):
        result = {**await self.move_to_observe(context), 'viewpoint': viewpoint}
        if result_status(result) == 'success':
            if context.get('delivery_view'):
                delivery = context['delivery_view']
                delivery.update(result['observation_view'])
                delivery.pop('next_capture_id', None)
                delivery.pop('source_presence', None)
            context.pop('unpacked_grasp_capture', None)
            context.pop('unpacked_grasp_target_id', None)
        return result

    async def _judge_grasp(self, capture, arm, lift_time):
        if capture.get('generation') != self.state['generation'] or self.state['arm'] != arm:
            raise ValueError('invalid_wrist_judgment_scope')
        self.judgments.audit, done = self.visual_audit_sink()
        try:
            return await self.call_algorithm(self.judgments.judge_grasp, capture, arm=arm, lift_time=lift_time,
                                             needs=visual_needs(self.registry, 'verify_grasp'))
        finally:
            done.set()

    async def _judge_scene_conditions(self, context, requests, *, extra):
        capture = context['latest_capture']
        if (capture.get('generation') != self.state['generation']
                or context.get('capture_epochs', {}).get(capture['observation_id']) != self.observation_epoch):
            raise ValueError('fresh_observation_required_before_visual_judgment')
        observation = context.get('observation', {})
        masks = None
        if observation.get('observation_id') == capture['observation_id']:
            masks = {camera: view.get('identity_masks', view.get('instance_masks', {}))
                     for camera, view in observation.get('views', {}).items()}
        caller = 'router' if extra['verification_scope'] == 'policy_condition' else self.state['current_step']['skill']
        needs = ['branch'] if caller == 'router' else visual_needs(self.registry, caller)
        question_context = {'caller': caller, 'task': self.task_spec.model_dump(mode='json'), 'needs': needs,
                            'review_context': self.task_progress.review_context(),
                            'object_task': self.active_object_task.model_dump(mode='json') if self.active_object_task else None,
                            **extra}
        reference = context.get('identity_reference')
        self.compiler.audit, done = self.visual_audit_sink()
        try:
            return await self.call_algorithm(self.compiler.evaluate_visual_conditions, capture, requests=requests,
                context=question_context, reference=reference, masks=masks)
        finally:
            done.set()

    async def _execute_graph(self, context):
        active_input = None

        async def enter_object_task(task):
            self.active_object_task = TaskSpec.model_validate(task) if task is not None else None
            self.state['active_object_task'] = copy.deepcopy(task)


        def confirmed_targets():
            completed = self.task_progress.completed_input_ids()
            return [identifier for identifier in self.task_spec.target_refs if identifier not in completed]

        async def before_target(identifier, index):
            nonlocal active_input
            if active_input is not None and active_input != identifier:
                if not self._delivery_view_ready(context):
                    raise DiagnosticError('next_input_requires_verified_action_view', {'previous_id': active_input})
                shared_evidence = {key: self.state['facts'].get(key, False)
                                   for key in ('observed', 'observation_pose_ready', 'grasp_view_ready', 'objects_ready')}
                self.reset_transfer(context)
                self.state['facts'].update(shared_evidence)
            active_input = identifier

        async def after_target(identifier):
            completed = self.task_progress.completed_input_ids()
            facts = self.state['facts']
            if identifier not in completed or (facts.get('place_execution_completed') and not facts.get('place_verification_completed')):
                return False
            await self.close_transfer_motion()
            return True

        from .recovery import TransferRecovery
        recovery = TransferRecovery(self, context)

        async def invoke(name, args):
            return await recovery.invoke(name, args)

        async def judge(request: GraphDecisionRequest):
            name, bindings = request.condition, request.bindings
            choices, branches = request.choices, request.branches
            declared = {(node.condition, tuple(node.choices), node.rule) for scope in [graph, *graph.subgraphs]
                        for node in scope.nodes if node.type == 'router'}
            if (name, tuple(choices), request.rule) not in declared:
                raise ValueError('undeclared_policy_judgment:' + name)
            if request.rule == 'unpack_approach':
                choice, evidence = self.unpack_approach(context)
                return GraphDecisionResult(status='proposed', value=choice, details=evidence)
            if request.rule == 'observation_pose':
                # Recovery may already have satisfied the pose goal for this release.
                ready = self._observation_view_ready(context)
                self.state['facts']['observation_pose_ready'] = ready
                return GraphDecisionResult(status='yes' if ready else 'no', details={
                    'source': 'robot_feedback', 'observation_epoch': self.observation_epoch,
                    'observation_pose_ready': ready})
            from .decision_inputs import available_branch_choices
            available_choices = available_branch_choices(choices, branches) if choices else ()
            if choices and not any(choice != 'unknown' for choice in available_choices):
                return GraphDecisionResult(status='unknown', value='unknown', reason='no_available_declared_branch',
                    details={'producer': 'runtime_branch_availability', 'declared_branches': list(branches)})
            concrete = tuple(v for v in available_choices if v != 'unknown')
            if len(concrete) == 1:
                concrete += ('branch_inapplicable',)
            requests = [ChoiceRequest(name='condition', instructions=name, choices=concrete,
                                      selection_mode='proposal') if choices else
                        JudgmentRequest(name='condition', instructions=name)]
            result = await self._judge_scene_conditions(context, requests, extra={
                'verification_scope': 'policy_condition', 'policy_bindings': copy.deepcopy(bindings)})
            # The executor consumes this exact typed result. A bool/None return
            # discards the probability, abstention reason and failed question.
            selected = result['judgments']['condition']
            if selected.get('value') == 'branch_inapplicable':
                return GraphDecisionResult(status='unknown', reason='no_applicable_branch', details=judgment_details(result, requests))
            return GraphDecisionResult(**selected, details=judgment_details(result, requests))

        graph = self.policy_graph
        completed = self.task_progress.completed_input_ids()
        pending = [identifier for identifier in self.task_progress.input_ids if identifier not in completed]

        author = 'responses' if self.state['task_route']['choice'] == 'online' else 'fixed'

        def emit_graph(kind, title, data):
            if kind == 'policy_node_started':
                data['author'] = 'template' if data['template_id'] else author
                self.state['active_policy_node'] = copy.deepcopy(data)
            self.emit(kind, title, data)

        from ..task_graph.registry import argument_contract
        from ..task_graph.subgraph_library import bound_template, contract_entry, library_catalog, template_checks

        catalog = skill_catalog(self.registry)
        templates = library_catalog(catalog)

        def scope_checks(scope, phase, sources=None, pending_effects=None):
            facts = self.state['facts']
            if 'subgraphs' in scope and phase == 'success':
                checks = {'task_verified': facts.get('task_verified') is True,
                          'verified_action': self.observation_epoch in (context.get('completion_verification_epoch'),
                                                                        context.get('final_return_epoch')),
                          'current_ledger': context.get('completion_verification_ledger_revision') == self.task_progress.ledger_revision}
                feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
                ready = self._observation_view_ready(context, feedback)
                checks['observation_pose_ready'] = ready
                self.state['completion_pose_evidence'] = {
                    'success': ready, 'expected_pose': 'observation',
                    'observation_view': copy.deepcopy(context.get('observation_view')), 'actual_feedback': feedback}
                return checks
            contract = bound_template(scope, templates)
            if not contract and phase == 'requires' and 'subgraphs' not in scope:
                entry = contract_entry(scope)
                if entry['type'] == 'skill':
                    contract = argument_contract(catalog[entry['skill']], entry['arguments'])
            key = 'requires' if phase == 'requires' else 'planning_effects'
            if contract and contract[key].get('observation_pose_ready'):
                facts['observation_pose_ready'] = self._observation_view_ready(context)
            checks = template_checks(contract, phase, facts)
            if contract and phase == 'requires':
                from .skill_effects import evaluate

                arguments = contract_entry(scope).get('arguments', {})
                evidence = evaluate(self, context, contract.get('preconditions', ()), arguments=arguments)
                checks.update({'evidence:' + name: value is True for name, value in evidence.items()})
            if contract and phase == 'success':
                for effect in contract['expected_effects']:
                    checks['effect:' + effect] = (effect in sources and
                        pending_effects.get(effect) == contract.get('verify_by', {}).get(effect))
            return checks

        self.graph_executor = NativeGraphExecutor(invoke, target_ids=pending, scope_checks=scope_checks,
            resolve_target_ids=confirmed_targets,
            object_task_context=enter_object_task,
            bindings={'$source': self.task_bindings.get('source_id'),
                      '$destination': self.task_bindings.get('destination_id'),
                      '$work_area': self.task_bindings.get('work_area_id')},
            judge=judge, before_target=before_target, after_target=after_target,
            result_bindings={name: contract.result_bindings
                             for name, contract in self.registry.contracts.items()},
            is_target_pending=lambda identifier: identifier not in (
                self.task_progress.completed_input_ids()),
            check_cancelled=self.check_generation, emit=emit_graph, contracts=self.registry.contracts,
            step_limit=131072)
        self.graph_executor.update_entity_refs(context.get('grounded_refs', {}))
        try:
            await self.graph_executor.run(graph)
        except BaseException as error:
            await self.close_transfer_motion(error)
            raise
        else:
            await self.close_transfer_motion()

    async def _invoke_policy_skill(self, name, args, context, *, trigger):
        from ..task_graph.outcome_evidence import outcome_state
        from ..task_graph.outcomes import GraphSkillResult
        try:
            result, effects = await self._step(name, context, args, trigger=trigger)
        except Exception as error:
            result = skill_error_result(error, self.state, args)
            effects = {}
        result = bind_failure_context(result, skill=name, arguments=args, state=self.state)
        outputs = {field: result[field] for field in self.registry.contracts[name].result_bindings.values()
                   if field in result}
        status = result_status(result)
        proof = outcome_state(result)
        if status in {'success', 'empty'}:
            proof['completion'] = {'skill': name, 'invocation_id': self.state['current_step']['invocation_id'],
                                   'effects': effects, 'verify_by': self.registry.contracts[name].verify_by}
        return GraphSkillResult(status=status, outputs=public_summary(outputs), evidence=proof)

    def completion_questions(self):
        requests = [JudgmentRequest(name=f'visual_completion_{index}', instructions=condition)
                    for index, condition in enumerate(self.task_spec.visual_completion_conditions)]
        condition_subjects = {}
        for item_index, identifier in enumerate(self.task_progress.input_ids):
            item_task = self.object_tasks.get(identifier)
            if item_task:
                condition_subjects.update({f'object_{item_index}_visual_{index}': {
                    'target_id': identifier, 'object_task': item_task.model_dump(mode='json')}
                    for index in range(len(item_task.visual_completion_conditions))})
                requests.extend(JudgmentRequest(name=f'object_{item_index}_visual_{index}', instructions=condition)
                    for index, condition in enumerate(item_task.visual_completion_conditions))
        return requests, condition_subjects

    async def _complete(self, context):
        from ..orchestration.completion import (
            completion_expected_status,
            completion_failures,
            completion_obligations,
            source_presence_request,
        )

        root = self.task_progress.sequence_task or self.task_spec
        if len(self.task_progress.phase_history) != len(root.then_transfers):
            raise ValueError('transfer_sequence_incomplete')
        completed = self.task_progress.completed_input_ids()
        returned = context.get('delivery_view') or {}
        if context.get('post_place_capture') or returned.get('processed_input_id'):
            if not self._delivery_view_ready(context):
                raise DiagnosticError('completion_requires_verified_action_view', {})
        initial_hold = context.get('initial_hold_evidence')
        if initial_hold:
            frame = initial_hold['observation_id']
            if (self.task_progress.input_ids or completed or context.get('post_place_capture') or context.get('holding')
                    or self.holding_state is not None or initial_hold['generation'] != self.state['generation']
                    or frame != context['initial_capture']['observation_id'] or frame != context['latest_capture']['observation_id']
                    or context.get('capture_epochs', {}).get(frame) != self.observation_epoch
                    or set(initial_hold['counted_ids']) != set(self.task_spec.target_refs)):
                raise DiagnosticError('initial_no_motion_evidence_invalidated', {'observation_id': frame})
        elif (set(completed) != set(self.task_progress.input_ids)
                or self.task_spec.scope == 'ids' and set(completed) != set(self.task_spec.target_refs)
                or self.task_spec.quantity is not None and len(completed) != self.task_spec.quantity):
            raise ValueError('policy_finished_with_pending_targets')
        capture = context.get('latest_capture')
        if returned and (not capture or returned.get('next_capture_id') != capture['observation_id']
                         or context['capture_epochs'].get(capture['observation_id']) != self.observation_epoch):
            raise DiagnosticError('completion_requires_verified_action_view', {})
        requests, condition_subjects = self.completion_questions()
        if (requests and not returned and self.task_spec.scope != 'all'
                and not context.get('placement_conditions_result')):
            capture = await self.capture_scene_observation(context, {'capture_mode': 'reuse_current'}, purpose='task_completion')
        if not capture:
            raise DiagnosticError('completion_frame_unavailable', {})
        self.record_observation(capture, 'task_completion')
        if self.task_spec.scope == 'all':
            if context['capture_epochs'].get(capture['observation_id']) != self.observation_epoch:
                raise DiagnosticError('source_survey_frame_mismatch', {'observation_id': capture['observation_id']})
            presence = self._source_presence(context, capture['observation_id'])
            if (presence['judgments']['source_has_remaining_input']['status'] != 'no'
                    or presence['evidence'].get('source_match_count') != 0):
                raise DiagnosticError('source_not_confirmed_empty', presence)
        checked = context.get('placement_conditions_result') or {}
        proof = checked.get('evidence', {})
        if (requests and proof.get('observation_id') == capture['observation_id']
                and proof.get('generation') == capture['generation'] and proof.get('request_hash')
                and proof['request_hash'] == returned.get('request_hash')
                and context['capture_epochs'].get(capture['observation_id']) == self.observation_epoch
                and checked.get('condition_subjects') == condition_subjects
                and set(checked['judgments']) == {request.name for request in requests}
                and all(q.model_dump(mode='json') in proof['questions'] for q in requests)):
            result = copy.deepcopy(checked)
        elif requests:
            current = context.get('latest_capture') or {}
            if (context.get('capture_epochs', {}).get(current.get('observation_id')) != self.observation_epoch
                    or returned and returned.get('next_capture_id') != current.get('observation_id')):
                current = await self.capture_observation(context, after_time=returned.get('feedback_time'))
            self.record_observation(current, 'visual_task_completion')
            result = await self._judge_scene_conditions(context, requests, extra={'verification_scope': 'task_completion',
                'condition_subjects': condition_subjects})
        else:
            result = {'judgments': {}, 'evidence': {'source': 'verified_task_ledger',
                      'model_called': False}, 'verified_obligations': completion_obligations(
                          self.task_progress.snapshot(), self.memory.objects.snapshot())}
        if initial_hold:
            result['initial_no_motion'] = copy.deepcopy(initial_hold)
        if self.task_spec.scope == 'all':
            requests.append(source_presence_request())
            result['judgments']['source_has_remaining_input'] = copy.deepcopy(
                presence['judgments']['source_has_remaining_input'])
            result['reused_source_presence'] = {'result': copy.deepcopy(presence)}
        if self.task_progress.phase_history:
            result['completed_phases'] = copy.deepcopy(self.task_progress.phase_history)
            result['final_placements'] = self.task_progress.phase_placements(self.memory.history, run_id=self.run_id)
        self.state['completion_evidence'] = result
        result['expected_status'] = {request.name: completion_expected_status(request.name) for request in requests}
        failed = completion_failures(result['judgments'])
        if failed:
            details = judgment_details(result, requests, failed_names=failed)
            for check in details['diagnostic_checks']:
                check['expected_status'] = completion_expected_status(check['name'])
            raise DiagnosticError('task_completion_unconfirmed', details)
        context['completion_verification_epoch'] = self.observation_epoch
        context['completion_verification_ledger_revision'] = self.task_progress.ledger_revision
        return {'success': True, 'evidence': copy.deepcopy(self.state['completion_evidence'])}

    async def _run(self, run_id, initial):
        from ..scene.objects import measured_arm_joints

        context = {'initial': initial, 'planning_settings': copy.deepcopy(self.state['planning_settings'])}
        graph_started = False
        self.geometry_measurements = {}
        self.planning_regions = {}
        self.task_spec = self.task_bindings = self.policy_graph = None
        self.object_tasks = {}
        self.active_object_task = None
        self.observation_epoch = 0
        self.graph_executor = None
        self.state.pop('partial_execution_failure', None)
        for key in ('failure_report', 'policy_failure', 'error_details', 'error_code', 'failed_step', 'failure_source',
                    'task_route', 'policy_graph', 'task_spec', 'grounding', 'scene_association', 'task_bindings',
                    'completion_pose_evidence', 'completion_evidence'):
            self.state.pop(key, None)
        self.compiler.reset()
        self.task_progress = PolicyTaskProgress(self.state['instruction'], 'collection', None,
                                                selection_order='visual')
        self.state.update(task='grasp_place', controller='policy_graph',
                          requested_arm=None, attributes={'kind': 'any', 'color': 'any'},
                          destination_attributes={'kind': 'any', 'color': 'any'})
        self.state['facts'].update(needs_place=True, collection_task=True,
                                   objects_ready=False,
                                   observed=False, task_verified=False)
        self.emit('run_start', '启动任务', {'instruction': self.state['instruction']})
        try:
            for arm in ('A', 'B'):
                measured_arm_joints(initial.get('arms', {}).get(arm, {}).get('joints_rad'),
                                    arm=arm, sample='task_start')
            self.state['facts'].update(grasp_view_ready=False, capture_ready=False, task_grounded=False)
            self.begin_step('route_task')
            fixed = await self._route_task()
            self.begin_step('initial_scene' if fixed else 'compile_task')
            await self._bootstrap(context, fixed)
            self.begin_step('initialize_task_geometry')
            self.check_generation()
            cleared = await self.call_algorithm(self.algorithms.clear_carrying)
            self.check_generation()
            if cleared.get('ok') is not True or cleared.get('attached') is not False:
                raise DiagnosticError('task_geometry_reset_unconfirmed', {
                    'stage': 'initialize_task_geometry',
                    'diagnostic_checks': [{'name': 'clear_previous_task_geometry', 'actual': cleared,
                                          'expected': {'ok': True, 'attached': False}}]})
            graph_started = True
            await self._execute_graph(context)
            # A graph can finish without a subsequent motion taking over the arms.
            await asyncio.to_thread(self.simulation.release_vla)
            self.state['status'] = 'succeeded'
        except asyncio.CancelledError:
            self.state['status'] = 'cancelled'
            raise
        except Exception as error:  # noqa: BLE001 -- task boundary records unexpected failures and stops motion
            record = failure_record(error, self.state)
            failed_step = copy.deepcopy(self.state.get('current_step'))
            report = record['failure_report']
            message = record['error_details'].get('message')
            validation = record['error_details'].get('validation_errors') or []
            if not message and validation:
                first = validation[0]
                message = first.get('message') if isinstance(first, dict) else str(first)
            parts = [report.get('skill') or report.get('stage'), record['error_code'], message]
            display_error = ' · '.join(dict.fromkeys(str(part) for part in parts if part))
            self.state.update(status='needs_attention', error=display_error[:1000], **record,
                              failed_step=failed_step)
            if not graph_started:
                self.emit('initial_scene_stopped', '任务在执行前停止', {
                    'code': record['error_code'], 'failure_source': record['failure_source'], 'details': record['error_details']})
                return
            try:
                stopped = await asyncio.to_thread(self.simulation.stop_motion)
                if stopped.get('ok') is not True:
                    record['failure_report']['stop_error'] = {'failure_source': 'tianji_base',
                        'message': 'robot_stop_unconfirmed', 'details': stopped}
            except Exception as stop_error:
                record['failure_report']['stop_error'] = {'failure_source': 'tianji_base',
                    'message': str(stop_error)[:1000], 'details': exception_details(stop_error)}
            memory = getattr(self.compiler, 'compilation_memory', None)
            if memory is not None and record['failure_source'] == 'task':
                try:
                    memory.record_execution_failure(catalog=skill_catalog(self.registry), run_id=self.run_id,
                                                    report=record['failure_report'])
                except Exception as memory_error:  # noqa: BLE001 -- preserve the original task failure and its evidence
                    self.emit('compilation_memory_error', '执行经验写入失败', {'error': str(memory_error)})
            self.emit('task_failure', '策略执行需要处理', {
                **(self.state.get('failure') or {}), 'code': record['error_code'],
                'failure_source': record['failure_source'], 'details': record['error_details'],
                'failure_report': record['failure_report']})
        finally:
            discard_pose_request(context)
            self.state.update(self.memory_state())
            self.state['current_step'] = None
            calls = [event['data'] for event in self.events if event['kind'] == 'vision_model_call']
            endpoints = [c.get('endpoint') for c in calls]
            self.state['metrics'] = {'run_duration_s': time.monotonic() - self.run_started_at,
                'responses_call_count': endpoints.count('/v1/responses'),
                'compile_responses_call_count': sum(c.get('purpose') == 'compile_task' for c in calls),
                'initial_responses_call_count': sum(c.get('purpose') in ('compile_task', 'initial_scene') for c in calls),
                'decisions_call_count': endpoints.count('/v1/decisions'),
                'runtime_stages': copy.deepcopy(self.runtime_timings)}
            self.emit('run_end', '任务结束', self.state)
            if self.experiment is not None:
                self.experiment.stop(self.state)
