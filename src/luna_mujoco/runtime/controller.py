"""Compose model planning, evidence judgments and registered robot operations."""
import asyncio
import copy
import os
import time
from functools import partial
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..agent.decisions import DecisionsJudgments
from ..agent.registration import ObjectRegistrar
from ..agent.responses import ResponsesBudget, ResponsesCompiler
from ..agent.schema import (
    MissingInitialSubjects,
    TaskSpec,
    skill_catalog,
)
from ..compilation_memory import CompilationMemory
from ..planning_timing import measured, timed_stage
from ..core.decisions import ChoiceRequest, GraphDecisionRequest, GraphDecisionResult, JudgmentRequest
from ..memory_reference import bound_identity_coverage_source, current_memory_entities
from ..object_database import ObjectDatabase
from ..placement import observed_object
from ..robot_skills.container_geometry import container_transport_region
from ..robot_skills.operations import DESTINATION_ID, RobotOperations, configured_destination
from ..robot_skills.placement_region import measured_table_region
from ..robot_skills.placement_zone import measured_object_region
from ..robot_skills.unpack import VLAUnpack
from ..runner import Runner, public_summary
from ..skills import NoArguments
from ..visual_api import VisualAPI
from ..vla_configuration import vla_unpack_configuration
from .diagnostics import DiagnosticError, exception_details, failure_record, judgment_details, skill_error_result
from .execution_state import bind_failure_context, result_status
from .memory import execution_snapshot
from .native_graph import NativeGraphExecutor
from .placement import (
    invalidate_placement,
    perceive_for_controller,
    prepare_fixed_placement,
)
from .support import check_task_source
from .task_ledger import PolicyTaskProgress


class TargetArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    target_id: str


class DestinationArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    destination_id: str
    destination_kind: Literal['support_region', 'container']
    release_mode: Literal['surface_setdown', 'container_release'] = Field(description=(
        'Use surface_setdown for a configured support_region. Use container_release for a container, '
        'with release TCP Z equal to measured rim Z plus pre-grasp object height along base Z plus the configured margin. '
        'Gentle placement on a container floor is unsupported.'))
    placement_mode: Literal['configured_xy'] = Field(default='configured_xy', description=(
        'Use the operator-configured release point XY. TCP Z is the measured tabletop or container rim Z '
        'plus the pre-grasp object height along base Z plus the configured margin.'))
    placement_preference: Literal['clearance', 'reach'] = Field(default='clearance', description=(
        'Support-region candidate ranking: clearance first seeks separation from measured occupied '
        'areas up to the configured soft-clearance distance, then favors arm reach; reach favors '
        'shorter shoulder-to-wrist distance. Both retain workspace, IK and carried collision checks. '
        'Exact configured XY is immutable. Decisions approves the entire region or numbered candidates; '
        'this numerical preference ranks only candidates that satisfy the original requirement.'))
    orientation_mode: Literal['preserve'] = Field(default='preserve', description=(
        'Use the orientation bound to the release mode and the operator settings. Surface setdown preserves the measured grasp.'))


    @model_validator(mode='after')
    def coherent_release_mode(self):
        if self.release_mode == 'container_release' and self.destination_kind != 'container':
            raise ValueError('container_release_requires_container')
        if self.destination_kind == 'container' and self.release_mode != 'container_release':
            raise ValueError('container_requires_container_release')
        return self


class ArmArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    arm: Literal['auto', 'A', 'B'] = 'auto'


class PrepareUnpackArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class VerifyReleaseArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    release_mode: Literal['bound', 'surface_setdown', 'container_release'] = Field(default='bound', description=(
        'Declare the same mode as identify_destination and the executed transfer. surface_setdown '
        'requires current mapping before later movement. Ordinary container_release can publish '
        'operator-authorized contents occupancy. bound resolves an existing direct caller binding.'))


class ObserveArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    capture_mode: Literal['reuse_current', 'fresh'] = Field(default='reuse_current', description=(
        'Use the latest three-camera capture when its action/scene/command versions and measured '
        'arm/gripper feedback still match. fresh always acquires a new capture. With reuse_current, age alone and a '
        'failed decision do not force another capture. A changed viewpoint or scene requires acquisition. '
        'An identical failed analysis is not repeated. Reuse preserves the original observation ID/time.'))


class SceneObserveArguments(ObserveArguments):
    analysis_scope: Literal['scene', 'return_motion', 'next_input'] = 'scene'
    # Saved graphs can carry this retired argument. Scope follows task initialization.
    full_collision_survey: SkipJsonSchema[bool] = Field(default=False, exclude=True)


class ObservationMotionArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    viewpoint: Literal['configured'] = 'configured'


class BuildSceneArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    reason: str = ''
    exclusion_state: Literal['selected', 'observation'] = 'selected'


class PolicyController(RobotOperations):
    """The composition root owns model calls; skills receive only bound state."""

    def __init__(self, *args, compiler=None, judgments=None, known_assets=None,
                 environment_assumptions=None, object_database=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.environment_assumptions = copy.deepcopy(environment_assumptions or {})
        schemas = {'identify_target': TargetArguments, 'identify_destination': DestinationArguments,
                   'choose_arm': ArmArguments, 'build_scene': BuildSceneArguments,
                   'prepare_unpack': PrepareUnpackArguments, 'observe_scene': SceneObserveArguments, 'capture_scene': ObserveArguments,
                   'verify_release': VerifyReleaseArguments,
                   'move_to_observe': ObservationMotionArguments}
        names = ('ground_task', 'capture_scene', 'move_to_observe', 'return_to_initial_pose', 'observe_scene', 'check_remaining_inputs', 'select_target', 'identify_target', 'identify_destination',
                 'choose_arm', 'build_scene', 'generate_grasps', 'plan_grasp', 'execute_grasp',
                 'verify_grasp', 'perceive_placement_zone',
                 'plan_place', 'execute_place', 'verify_release', 'verify_placement', 'prepare_unpack',
                 'vla_unpack', 'verify_unpack',
                 'verify_task_completion')
        for name in names:
            self.registry.register(name, schemas.get(name, NoArguments), partial(self._dispatch, name))
        config = VisualAPI.from_environment()
        self.judgments = judgments or DecisionsJudgments(api_key=config.api_key, timeout_s=config.timeout_s)
        self.instance_directory = self.data_dir / 'instances'
        self.object_database = None
        if object_database is not None:
            self._bind_instance_database(object_database)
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
        from ..object_memory import ObjectMemory
        from ..spatial_memory import SpatialMemory

        super().clear()
        self.graph_executor = None
        self.object_database = self.object_registrar = self.memory_writer = None
        self.algorithms.perception.visual_identity.load_identity_archive = None
        self.object_memory = ObjectMemory()
        self.spatial_memory = SpatialMemory()

    def _bind_instance_database(self, database):
        from .physical_memory import PhysicalMemoryWriter

        self.object_database = database
        self.memory_writer = PhysicalMemoryWriter(database)
        self.object_registrar = ObjectRegistrar(database, self.judgments)
        database.subscribe(self._database_committed)
        self.algorithms.perception.visual_identity.load_identity_archive = database.identity_archive

    def open_experiment_memory(self, run_id):
        # Bootstrap can fail before it builds this experiment’s graph.
        self.graph_executor = None
        # The run UUID also scopes reads of RGBD references, operation history and product lineage.
        database = ObjectDatabase(self.instance_directory / run_id / 'object-memory.sqlite3')
        self._bind_instance_database(database)

    async def _dispatch(self, name, context, arguments):
        return await self.execute(name, context, arguments.model_dump())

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
        self.state['facts'].update(observation_pose_ready=False, grasp_view_ready=False, at_initial_pose=False)
        self.state['facts']['task_verified'] = False
        self.observation_epoch += 1
        try:
            result = await super().motor(function, *args, **kwargs)
        except Exception as error:
            if receipt is not None:
                from ..robot_errors import rejected_dispatch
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
            from ..robot_errors import all_commands_rejected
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
            self.state['facts'].update(plan_ready=False, place_plan_ready=False)
            self.state['failed_step'] = copy.deepcopy(step)

    async def capture_observation(self, context, *, capture=None, bootstrap=False, after_time=None):
        if context.get('single_transfer') and capture is None:
            raise DiagnosticError('single_transfer_frame_unavailable', {'purpose': context.get('capture_authority')})
        authority = context.get('capture_authority')
        if capture is None and not bootstrap and not authority:
            raise ValueError('observation_requires_graph_capture_contract')
        epochs = context.setdefault('capture_epochs', {})
        if capture is not None and epochs.get(capture['observation_id'], 0) != self.observation_epoch:
            raise ValueError('fresh_observation_required_after_action')
        result = await super().capture_observation(context, capture=capture, after_time=after_time)
        if capture is None:
            result['capture_authority'] = 'task_bootstrap' if bootstrap else authority
        epochs[result['observation_id']] = self.observation_epoch
        context['latest_capture'] = result
        return result

    async def _post_release_frame(self, context):
        sample = context['release_feedback_sample']
        current = context.get('post_place_capture') or {}
        if current.get('release_sample_id') == sample['observation_id']:
            return current
        capture = await asyncio.to_thread(self.simulation.fresh_scene_after, sample['generation'], sample['time'])
        self.check_generation()
        if capture.get('session_id') != sample['session_id']:
            raise DiagnosticError('post_release_capture_session_changed', {})
        capture.update(release_sample_id=sample['observation_id'], capture_authority=context['capture_authority'])
        context.setdefault('capture_epochs', {})[capture['observation_id']] = self.observation_epoch
        await self.capture_observation(context, capture=capture)
        context['post_place_capture'] = capture
        self.record_observation(capture, 'post_release_scene')
        return capture

    async def capture_scene_observation(self, context, arguments, *, purpose='associate_objects'):
        from ..robot_skills.observation import capture_reuse_rejection

        args = SceneObserveArguments.model_validate(arguments)
        mode = args.capture_mode
        if (context.get('release_feedback_sample') and not context.get('post_place_capture')
                and context.get('pending_transfer', {}).get('verified')):
            await self._post_release_frame(context)
        capture = context.get('latest_capture')
        identifier = (capture or {}).get('observation_id')
        returned = context.get('delivery_return') or {}
        at_return = (returned.get('epoch') == self.observation_epoch and returned.get('generation') == self.state['generation']
                     and returned.get('release_id') == (context.get('post_place_capture') or {}).get('observation_id'))
        if (not context.get('analyzed_capture_ids') and identifier
                and identifier == context.get('initial_capture', {}).get('observation_id')
                and context.get('capture_epochs', {}).get(identifier) == self.observation_epoch):
            mode = 'reuse_current'
        if args.analysis_scope == 'next_input' and not at_return:
            raise DiagnosticError('next_input_before_verified_return', {})
        if at_return:
            if returned.get('next_capture_id'):
                mode = 'reuse_current'
            else:
                remaining = await self._remaining_after_return(context)
                if remaining['status'] != 'success':
                    raise DiagnosticError('next_input_not_required', remaining)
                mode = 'reuse_current' if returned.get('next_capture_id') else 'fresh'
                capture = context.get('latest_capture')
                identifier = (capture or {}).get('observation_id')
        initial_reference = bool(identifier and not context.get('analyzed_capture_ids')
            and identifier == context.get('initial_capture', {}).get('observation_id')
            == context.get('identity_reference', {}).get('observation_id'))
        reason = 'model_requested_fresh_capture'
        if capture is not None:
            reason = capture_reuse_rejection(capture, self.simulation.robot_snapshot(
                include_tcp=False, expected_generation=self.state['generation']),
                epoch_matches=context.get('capture_epochs', {}).get(identifier) == self.observation_epoch,
                now=time.monotonic(), max_age_s=None)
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
        if context.get('single_transfer') and (mode == 'fresh' or reason is not None):
            raise DiagnosticError('single_transfer_frame_unavailable', {
                'purpose': purpose, 'requested_mode': mode, 'reason': reason or 'recapture_not_authorized',
                'observation_id': identifier})
        if at_return and returned.get('next_capture_id') and (identifier != returned['next_capture_id'] or reason is not None):
            raise DiagnosticError('next_input_frame_invalidated', {'observation_id': identifier, 'reason': reason})
        if mode == 'fresh':
            reason = 'model_requested_fresh_capture'
        result = await self.capture_observation(context, capture=capture if reason is None else None)
        if at_return:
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

    async def _step(self, name, context, arguments=None):
        from ..robot_skills.return_pose import observation_motion_scene_ready

        self.check_generation()
        if context.get('landing_failure'):
            raise DiagnosticError('post_release_outside_destination', context['landing_failure'])
        if name == 'execute_grasp':
            pending = context.get('pending_landings', {})
            target = self.state.get('target_id')
            if target in pending:
                # A new manipulation ends the evidential window for the last transfer.
                record = self.task_progress.records[target]
                if (record.get('observed_landing') or {}).get('release_feedback_id') != pending[target]['release_feedback_id']:
                    raise DiagnosticError('post_release_observation_required', {'target_id': target})
                raise DiagnosticError('post_release_landing_unverified', {'target_id': target})
        self.check_log()
        self.state['facts']['observation_motion_scene_ready'] = observation_motion_scene_ready(
            context, collision=self.spatial_memory.collision_snapshot())
        self.begin_step(name)
        self._require_known_execution_state()
        started = time.monotonic()
        self.emit('skill_start', name, {'arguments': arguments or {}, 'target_id': self.state.get('target_id')})
        effects = self.registry.contracts[name].provides
        if self.registry.contracts[name].invalidates_observation:
            self.observation_epoch += 1
        try:
            if self.registry.contracts[name].captures_observation:
                context['capture_authority'] = name
            result = await self.registry.execute(name, self.state['facts'], context, arguments or {})
        except (Exception, asyncio.CancelledError) as error:
            for fact in effects:
                self.state['facts'][fact] = False
            for fact, value in self.registry.contracts[name].failure_effects.items():
                if value is None:
                    self.state['facts'].pop(fact, None)
                else:
                    self.state['facts'][fact] = value
            failure = skill_error_result(error, self.state, arguments or {})
            self._record_partial_execution_failure(context, failure)
            if self.task_progress is not None:
                self._persist_memory(context, name, failure)
            raise
        finally:
            context.pop('capture_authority', None)
            self.state['facts']['observation_motion_scene_ready'] = observation_motion_scene_ready(
                context, collision=self.spatial_memory.collision_snapshot())
            if self.registry.contracts[name].invalidates_observation:
                # A new raw result photograph is not an ID-associated objects
                # observation. Successful provides below may explicitly restore it.
                self.state['facts']['observed'] = False
                self.state['facts']['capture_ready'] = False
                self.state['facts']['task_verified'] = False
        status = result_status(result)
        if status not in {'failure', 'unknown'}:
            self.check_generation()
        for fact in effects:
            self.state['facts'][fact] = status == 'success'
        if status in {'failure', 'unknown'}:
            for fact, value in self.registry.contracts[name].failure_effects.items():
                if value is None:
                    self.state['facts'].pop(fact, None)
                else:
                    self.state['facts'][fact] = value
            self._record_partial_execution_failure(context, result)
        self.emit('skill_complete', name, {'result': result, 'duration_s': time.monotonic() - started})
        if self.task_progress is not None:
            if name != 'observe_scene' or status != 'success':
                self._persist_memory(context, name, result)
            self.sync_memory(context)
            if name.startswith('verify_') or name == 'observe_scene':
                calls = [event for event in self.events if event['kind'] == 'visual_decisions_call'
                         and event.get('invocation_id') == self.state['current_step']['invocation_id']]
                self.emit('objects_snapshot', '时间记忆数据库快照', {
                    'checkpoint': name, 'task_progress': self.state['task_progress'],
                    'temporal_memory': self.object_memory.snapshot(),
                    'model_event_ids': [event['id'] for event in calls],
                    'evidence_source': (result.get('container_entry', {}).get('source') or
                        result.get('holding_presence', {}).get('source') or
                        result.get('visual_evidence', {}).get('source') or 'visual_checkpoint')})
        return result

    def record_object_operation(self, context, operation):
        """Commit at the physical checkpoint, before any later stage can fail."""
        self.object_memory = self.memory_writer.operation(self.object_memory, operation)
        if self.task_progress is not None:
            self.sync_memory(context)

    def _database_committed(self, changes):
        self.spatial_memory.synchronize_database(changes, world_key=self.object_registrar.world_key)
        if changes and self.object_registrar.world_key is not None:
            from ..object_memory import ObjectMemory, restored_object_record

            refreshed = ObjectMemory()
            active_ids = set(self.object_memory.entities()) if self.task_spec is not None else None
            refreshed.restore(tuple(restored_object_record(row) for row in
                                    self.object_database.entities(world_key=self.object_registrar.world_key)
                                    if active_ids is None or row['id'] in active_ids))
            self.object_memory = refreshed
        if self.spatial_memory.refresh_required:
            self.state['facts'].update(scene_available=False, scene_ready=False,
                                       observation_map_ready=False, observation_motion_scene_ready=False)

    async def verify_scene(self, context):
        self._database_committed(self.object_database.changes_since(self.spatial_memory.database_revision))
        return await super().verify_scene(context)

    def record_object_observation(self, context, observation):
        """Persist accepted measurements before exposing either memory's new version."""
        self.object_memory, proposed_geometry = self.memory_writer.observation(
            self.object_memory, self.geometry_measurements, capture=context['latest_capture'],
            observation=observation, run_id=self.run_id, step=self.state['current_step'])
        if proposed_geometry != self.geometry_measurements:
            self.spatial_memory.invalidate([])
        self.geometry_measurements = proposed_geometry

    @measured('memory_checkpoint')
    def _persist_memory(self, context, skill, result, *, source_memory=None):
        """Record dated evidence without deciding graph control or task completion."""
        self.object_memory = self.memory_writer.checkpoint(
            self.object_memory if source_memory is None else source_memory,
            skill=skill, result=result, status=result_status(result),
            capture=context.get('latest_capture', {}), observation=context.get('observation', {}),
            target_id=self.state.get('target_id'), run_id=self.run_id, step=self.state['current_step'],
            release_execution=context.get('release_execution_evidence'),
            release_attempt=context.get('release_verification_attempt'),
            container_receipt=context.get('container_entry_receipt') if skill == 'verify_release' else None)
        if (skill == 'verify_release' and result.get('success') is True
                and not result.get('container_entry')):
            receipt = result['visual_evidence']
            context.setdefault('pending_landings', {})[receipt['target_id']] = receipt

    async def _bootstrap(self, context):
        self.object_registrar.world_key = self.simulation.world_id
        if self.object_registrar.world_key is None:
            raise DiagnosticError('robot_world_identity_unavailable', {})
        self._database_committed(self.object_database.changes_since(0))
        self.compiler.scene_context['grasp_parameter_defaults'] = {
            key: context['planning_settings'][key] for key in
            ('cad_grasp_insertion_m', 'rag_grasp_insertion_m')}
        from ..named_positions import TABLE_NAME, position_settings
        self.compiler.scene_context['environment_assumptions'] = copy.deepcopy(self.environment_assumptions)
        self.compiler.scene_context['completion_requirements'] = copy.deepcopy(
            self.environment_assumptions.get('completion_requirements', {}))
        if context.get('initial_joint_reference'):
            self.compiler.scene_context['initial_joint_reference'] = copy.deepcopy(context['initial_joint_reference'])
        capability = vla_unpack_configuration(context['planning_settings'])
        self.compiler.configured_regions[DESTINATION_ID] = {
            'description': '桌面放置位置A, fixed Link_Base XY in metres.',
            'region': position_settings(context['planning_settings'], TABLE_NAME)}
        self.compiler.scene_context.setdefault('capabilities', {})['vla_unpack'] = copy.deepcopy(capability)
        self.compiler.configured_regions[capability['input_region_id']] = {
            'description': ('Unmarked VLA input area on the measured table. Its polygon describes the '
                'processing capability acceptance area, not permission to change a requested placement XY. '
                'When the user requests the designated/configured region, identify_destination uses '
                'placement_mode=configured_xy and fixes the supplied center_world_xy_m. '
                'The capability region precise_xy flag describes processing tolerance only.'),
            'capability': 'vla_unpack', 'region': copy.deepcopy(capability['input_region'])}
        if self.compiler.compilation_memory is not None:
            self.compiler.compilation_memory.bind_context({
                'planning_settings': context['planning_settings'],
                'environment_assumptions': self.environment_assumptions,
                'known_assets': self.compiler.known_assets,
                'configured_regions': self.compiler.configured_regions,
                'skill_detail': self.compiler.skill_detail})
        initial = context['initial']
        capture = await self.capture_observation(context, bootstrap=True, after_time=initial['time'])
        if capture['session_id'] != initial['session_id']:
            from ..robot_errors import BaseFeedbackError
            raise BaseFeedbackError('initial_capture_session_changed')
        self._mapping_scope(context, capture, capture)
        self.state['facts']['observation_pose_ready'] = True
        self.compiler.initial_facts = {
            **getattr(self.compiler, 'initial_facts', {}), 'observation_pose_ready': True,
            'collision_map_initialized': self.spatial_memory.initialized, 'at_initial_pose': True}
        self.begin_step('compile_task')
        self.record_observation(capture, 'initial')
        warm = getattr(self.simulation, 'prefetch_collision', None)
        if warm is not None:
            run_id = self.run_id
            loop = asyncio.get_running_loop()
            def record_ready(future):
                if not future.cancelled() and self.run_id == run_id and self.state['status'] == 'running':
                    self.emit('collision_model_ready', 'Base 双臂静态几何准备', future.result())
            def notify_ready(future):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(record_ready, future)
            warm(capture).add_done_callback(notify_ready)
        audit, done = self.visual_audit_sink()
        self.compiler.audit = audit
        try:
            self.compiler.memory_reference = self.object_registrar.reference()
            plan = await self.call_algorithm(self.compiler.compile, capture, instruction=self.state['instruction'])
            if isinstance(plan, MissingInitialSubjects):
                raise DiagnosticError('required_initial_subject_not_visible', {
                    'message': '首帧三台相机均未见任务所需物体：' + '、'.join(plan.missing_required_subjects),
                    'missing_required_subjects': plan.missing_required_subjects, 'component': 'responses',
                    'observation_id': capture['observation_id']})
            if not plan.task.supported:
                raise ValueError('task_capability_missing:' + plan.task.reason)
            from ..observation_labels import proposal_box_labels

            self.record_annotation(capture, proposal_box_labels(capture, plan.scene_inventory))
            self.emit('responses_localization', 'Responses 已定位声明物体并生成任务选择器', {
                'observation_id': capture['observation_id'], 'generation': capture['generation'],
                'declared_objects': [row.model_dump(mode='json') for row in plan.declared_objects],
                'scene_inventory': [row.model_dump(mode='json') for row in plan.scene_inventory],
                'task_selectors': [row.model_dump(mode='json') for row in plan.task_selectors],
                'destination_regions': [row.model_dump(mode='json') for row in plan.destination_regions]})
        finally:
            done.set()
        # Symbolic refs stay in the graph. No permanent identity is allocated during compilation.
        from ..object_memory import ObjectMemory
        self.task_spec = plan.task
        self.task_bindings = {'entity_ref_bindings': {}}
        from ..core.graph import direct_single_transfer
        context['single_transfer'] = direct_single_transfer(plan.task.model_dump())
        self.policy_graph = plan.graph
        self.object_tasks = {}
        self.active_object_task = None
        self.object_memory = ObjectMemory()
        context.update(initial_plan=plan, initial_capture=capture, latest_capture=capture, grounded_refs={},
                       identity_reference={'entities': {}, 'identity_references': {}})
        self.state['facts'].update(capture_ready=True, task_grounded=False)
        self.task_progress.configure_task(self.task_spec, [])
        uncertain = [s for s in plan.task_selectors if s.initial_visibility == 'uncertain']
        if uncertain:
            from ..core.grounding import InitialSubjectUnconfirmed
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
        self.emit('skill_catalog', '本次 graph 使用的 skills 契约', {'skills': skill_catalog(self.registry)})
        self.emit('skill_program', 'Responses 已校验执行 graph', self.state['policy_graph'])

    async def observe(self, context, *, checkpoint=None, capture=None, camera_ids=None,
                      purpose=None):
        checkpoint = checkpoint or 'initial'
        from .grounding import prepare_grounding, retained_transfer_roles

        release_id = (context.get('post_place_capture') or {}).get('observation_id')
        release_frame = bool(release_id and release_id == (capture or {}).get('observation_id'))
        receipt = context.get('container_entry_receipt') or {}
        next_input = bool(capture and (context.get('delivery_return') or {}).get('next_capture_id') == capture['observation_id'])
        return_motion = (purpose == 'return_motion' and release_frame
                         and receipt.get('observation_id') in (release_id, (capture or {}).get('release_sample_id')))
        if purpose == 'return_motion' and release_frame and context.get('post_place_processed') == release_id:
            checkpoint = 'post_place'
        skip_role_binding = (return_motion or release_frame and (context.get('single_transfer') or checkpoint == 'post_place')
            or retained_transfer_roles(context['initial_plan'], context.get('grounded_refs'), self.task_progress))
        capture = await self.capture_observation(context, capture=capture)
        from .observation_inputs import analysis_key

        def current_key():
            return analysis_key(context, capture['observation_id'], checkpoint, skip_role_binding, return_motion,
                self.object_memory, self.spatial_memory)

        key = current_key()
        previous = context.get('_observation_analysis', {})
        verified_return = purpose == 'return_motion' and release_frame and previous.get('verified_return_key') == key
        if previous.get('key') == key or verified_return:
            if previous.get('failure'):
                raise DiagnosticError('observation_unchanged_since_failed_analysis', {
                    'previous_failure': previous['failure'], 'observation_id': capture['observation_id'],
                    'required_evidence': 'Change viewpoint or identity inputs; identical pixels are not new evidence.'})
            if context.get('observation', {}).get('observation_id') == capture['observation_id']:
                self.emit('observation_analysis_reused', '复用未变化的场景观测结果',
                    {'observation_id': capture['observation_id'], 'action_epoch': self.observation_epoch})
                return context['observation']
        try:
            await prepare_grounding(self, context, capture, scene_only=skip_role_binding, return_motion=return_motion, next_input=next_input)
            observation = await Runner.observe(self, context, checkpoint=checkpoint, capture=capture,
                camera_ids=['1', '2', '3'], purpose='geometry')
        except (ValueError, RuntimeError) as error:
            if any(word in str(error) for word in ('unknown', 'uncertain', 'identity_unresolved')):
                context['_observation_analysis'] = {'key': current_key(), 'failure': str(error)}
            raise
        # A configured work area is an explicit prior, not a visually invented marker.
        plan = context['initial_plan']
        referenced = {row.ref for row in plan.destination_regions if row.source == 'configured'}
        for spec in (plan.task, *(scope.task for scope in plan.graph.subgraphs if scope.task is not None)):
            referenced.update((spec.source_ref, spec.destination_ref, spec.work_area_ref, *spec.allowed_intermediate_refs,
                               *(condition.reference_ref for condition in spec.placement_conditions)))
        for identifier, configuration in self.compiler.configured_regions.items():
            # A release is verified against its bound layout. The current table fit supplies landing evidence.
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

    async def _record_observed_landing(self, context, observation, target_id):
        from ..memory_contracts import ObjectOperation
        from ..observed_landing import placement_evidence, release_frame_is_current

        pending = context.get('pending_landings', {})
        for identifier, receipt in list(pending.items()):
            if identifier != target_id:
                continue
            record = self.task_progress.records[identifier]
            transfers = record.get('transfers', ())
            if not transfers or transfers[-1].get('release_feedback_id') != receipt['release_feedback_id']:
                raise ValueError('landing_release_binding_changed')
            previous = record.get('observed_landing') or {}
            if (previous.get('observation_id') == observation['observation_id']
                    and previous.get('release_feedback_id') == receipt['release_feedback_id']):
                continue
            if not release_frame_is_current(receipt, observation):
                continue
            attempts = context.setdefault('landing_observations', {}).setdefault(receipt['binding_id'], [])
            if observation['observation_id'] in attempts or len(attempts) >= 2:
                continue
            attempts.append(observation['observation_id'])
            outcome, overlay = placement_evidence(receipt, observation, goal=record.get('placement_goal'))
            if 'visual_region' in outcome:
                from ..agent.placement_verification import apply_landing_judgment
                assignment = (context.get('_responses_assignment') or {}).get('answer', {})
                outcome = apply_landing_judgment(outcome, overlay, observation, assignment)
            state = outcome['status']
            key = f"{self.run_id}:landing:{receipt['binding_id']}:{observation['observation_id']}"
            status = {'inside': 'confirmed', 'outside': 'outside_destination', 'unconfirmed': 'position_unconfirmed'}[state]
            fields = {'transport_status': status, 'current_region': None, 'confirmed_observation_id': None}
            if state == 'inside':
                fields.update(current_region=record.get('destination_ref', receipt['destination_id']),
                              confirmed_observation_id=observation['observation_id'])
            if outcome.get('measured_relation', {}).get('status') == 'yes':
                fields['observed_support'] = outcome['measured_relation']
            operation = ObjectOperation(entity_id=identifier, event_key=key, kind='observed_landing',
                observation_id=observation['observation_id'], observed_landing=outcome, evidence=outcome, **fields)
            self.record_object_operation(context, operation)
            record.update(fields)
            record['observed_landing'] = outcome
            if state == 'inside':
                self.task_progress.refresh_completion(identifier)
            self.task_progress.ledger_revision += 1
            titles = {'inside': '放置后观测：目标位于目的区域', 'outside': '放置后观测：目标明确在目的区域外',
                      'unconfirmed': '放置后观测：落点待确认，保留释放回执'}
            self.emit('observed_landing', titles[state], outcome)
            if state != 'unconfirmed':
                del pending[identifier]
            if state == 'outside':
                record.update(status='misplaced', current_region=None)
                if identifier in self.task_progress.completed_ids:
                    self.task_progress.completed_ids.remove(identifier)
                context['landing_failure'] = outcome
                self.sync_memory(context)
                raise DiagnosticError('post_release_outside_destination', outcome)

    def _refresh_observed_support(self, context, identifier, task):
        entities = self.object_memory.entities()
        try:
            proof = check_task_source(self, context, identifier, task, entities)
        except DiagnosticError as error:
            self.emit('task_source_measurement', '当前任务来源的测量记录', error.details)
            self.sync_memory(context)
            raise
        if proof is None:
            return
        capture = context['latest_capture']
        from ..memory_contracts import ObjectOperation
        self.record_object_operation(context, ObjectOperation(entity_id=identifier,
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
        self.emit('observed_support_refreshed', '实测几何确认任务来源关系', proof)
        self.sync_memory(context)

    @measured('memory_sync')
    def sync_memory(self, context):
        objects = self.object_memory.snapshot()
        self.state['task_bindings'] = copy.deepcopy(self.task_bindings)
        self.state['task_progress'] = execution_snapshot(
            self.task_progress, self.object_memory, self.geometry_measurements, self.planning_regions, memory=objects)
        reference = context.get('identity_reference')
        if reference is not None:
            reference['object_memory_snapshot'] = objects
            reference['entities'] = current_memory_entities(reference)
            with timed_stage('memory_sync_rgbd_reference'):
                stored = self.object_database.reference(reference['entities'])
            reference['identity_references'] = stored['identity_references']
            reference['previous_observation_id'] = stored['previous_observation_id']

    def _check_source_view(self, observation):
        """Validate only the identities attached to current measured geometry."""
        visual = observation.get('visual_identity', {})
        coverage = visual.get('identity_coverage', {})
        evidence = visual.get('evidence', {})
        measured = {item['id'] for item in observation['objects']
                    if item.get('kind') not in {'table', 'marker'}}
        if (not bound_identity_coverage_source(observation)
                or coverage.get('observation_id') != observation['observation_id']
                or (coverage.get('source') != 'rgbd_instance_association' and (
                    not coverage.get('request_hash') or coverage['request_hash'] != evidence.get('request_hash')
                    or coverage.get('selection_rule') != 'probability_argmax'))
                or not measured.issubset(coverage.get('accepted_entity_ids', []))):
            raise DiagnosticError('source_objects_unknown', {
                'component': 'current_identity_evidence',
                'observation_id': observation['observation_id'],
                'identity_coverage': copy.deepcopy(coverage),
                'measured_entity_ids': sorted(measured)})

    async def _classify_task_inputs(self, context):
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

    async def _remaining_after_return(self, context):
        returned = context.get('delivery_return') or {}
        capture = context.get('post_place_capture') or {}
        if (not capture or returned.get('release_id') != capture['observation_id']
                or returned.get('generation') != self.state['generation'] or returned.get('epoch') != self.observation_epoch
                or not self.is_observation_pose(context)):
            raise DiagnosticError('next_selection_requires_observation_pose', {})
        completed = self.task_progress.completed_input_ids()
        spec = self.task_spec
        outstanding = set(self.task_progress.input_ids) - completed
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
                next_frame = await self.capture_observation(context, after_time=returned['feedback_time'])
                if (next_frame['session_id'] != returned['session_id']
                        or not all(self.is_observation_pose(context, view) for view in next_frame['views'].values())):
                    raise DiagnosticError('next_selection_requires_observation_pose', {'observation_id': next_frame['observation_id']})
                returned['next_capture_id'] = next_frame['observation_id']
                await prepare_grounding(self, context, next_frame, next_input=True)
                returned['source_presence'] = self._source_presence(context, next_frame['observation_id'])
            status = returned['source_presence']['judgments']['source_has_remaining_input']['status']
            if status == 'unknown':
                return {'status': 'failure', 'reason': 'source_visibility_unconfirmed'}
            if status == 'yes' and not context.get('responses_target_order'):
                return {'status': 'failure', 'reason': 'remaining_input_unlocalized'}
            more = status == 'yes'
        return {'status': 'success' if more else 'empty', 'release_id': returned['release_id'],
                'completed_ids': sorted(completed)}

    def _source_presence(self, context, frame):
        result = context.get('responses_source', {})
        if result.get('observation_id') != frame or result.get('generation') != self.state['generation']:
            raise DiagnosticError('source_survey_frame_mismatch', {'observation_id': frame})
        status = {'HAS_MATCH': 'yes', 'EMPTY_CONFIRMED': 'no', 'NOT_COVERED': 'unknown'}.get(result['status'])
        if status is None:
            raise DiagnosticError('source_survey_not_requested', result)
        return {'judgments': {'source_has_remaining_input': {'status': status}}, 'evidence': result}

    def _require_next_input_view(self, context):
        observation = context.get('observation') or {}
        frame = observation.get('observation_id')
        if not self.is_observation_pose(context):
            raise DiagnosticError('next_selection_requires_observation_pose', {})
        if (not frame or frame == (context.get('post_place_capture') or {}).get('observation_id')
                or observation.get('generation') != self.state['generation']
                or context.get('capture_epochs', {}).get(frame) != self.observation_epoch
                or not self.is_observation_pose(context, observation)
                or self.spatial_memory.scene.get('global_observation_id') != frame
                or self.spatial_memory.refresh_required):
            raise DiagnosticError('next_selection_requires_current_observation', {'observation_id': frame})

    async def _select_target(self, context):
        observation = context['observation']
        completed = self.task_progress.completed_input_ids()
        pending = set(self.task_progress.input_ids) - completed
        if pending:
            return {'status': 'failure', 'success': False, 'reason': 'selected_input_unfinished',
                    'input_ids': sorted(pending)}
        if completed and context.get('delivery_return', {}).get('epoch') == self.observation_epoch:
            remaining = await self._remaining_after_return(context)
            if remaining['status'] != 'success':
                return remaining
        if completed and (self.task_spec.quantity is None or len(completed) < self.task_spec.quantity):
            self._require_next_input_view(context)
        elif completed and not self.is_observation_pose(context):
            raise DiagnosticError('next_selection_requires_observation_pose', {'completed_ids': sorted(completed)})
        pose_facts = {key: self.state['facts'].get(key, False)
                      for key in ('observation_pose_ready', 'grasp_view_ready')}
        self.reset_transfer(context)
        self.state['facts'].update(pose_facts)
        if self.task_spec.quantity is not None and len(completed) >= self.task_spec.quantity:
            return {'status': 'empty', 'success': False, 'reason': 'requested_quantity_selected'}
        unresolved_membership = await self._classify_task_inputs(context)
        candidates = [obj for obj in observation['objects']
            if self.task_progress.membership.get(obj['id']) == 'required'
            and obj['id'] not in completed
            and not self.task_progress.records.get(obj['id'], {}).get('input_entity_id')
            and self.task_progress.records.get(obj['id'], {}).get('status') not in {'consumed', 'completed', 'deferred'}
            and (self.task_spec.scope != 'ids' or obj['id'] in self.task_spec.target_refs)]
        # Object membership comes from committed memory; the current observation
        # supplies measurement and visibility, never a second independent queue.
        remembered = {row['id']: row for row in self.object_database.entities(
            world_key=self.object_registrar.world_key)}
        candidates = [obj for obj in candidates if obj['id'] in remembered
                      and remembered[obj['id']].get('status', 'active') == 'active']
        if candidates:
            eligible = {obj['id'] for obj in candidates}
            order = context.get('responses_target_order', [])
            if self.task_spec.selection_order == 'explicit':
                order = [i for i in self.task_spec.target_refs if i not in completed][:1]
            selected = next((i for i in order if i in eligible), None)
            if selected is None:
                return {'status': 'failure', 'reason': 'ranked_target_not_measured'}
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
        if self.task_spec.scope == 'all':
            presence = self._source_presence(context, observation['observation_id'])
            context['source_presence_evidence'] = {'observation_id': observation['observation_id'],
                'epoch': self.observation_epoch, 'result': presence}
            answer = presence['judgments']['source_has_remaining_input']['status']
            if answer != 'no':
                return {'status': 'failure', 'reason': 'remaining_input_unlocalized' if answer == 'yes'
                        else 'source_visibility_unconfirmed', 'details': presence}
            return {'status': 'empty', 'success': False, 'reason': 'source_confirmed_empty',
                    'observation_id': observation['observation_id'], 'source_presence': presence}
        return {'status': 'empty', 'success': False, 'reason': 'no_current_eligible_input',
                'observation_id': observation['observation_id'], 'details': details}

    async def build_scene(self, context, exclusion_state):
        if self.task_progress is None:
            return await super().build_scene(context, exclusion_state)
        from .memory import measurement_reference

        records = self.object_memory.entities()
        for current_object in context['observation']['objects']:
            stored = records.get(current_object['id'])
            if stored is not None and stored.get('geometry_reference') != measurement_reference(
                    current_object, context['observation']):
                raise ValueError('collision_geometry_not_committed_to_database:' + current_object['id'])
        memory = self.object_memory.snapshot()
        observation = context['observation']
        anonymous = set(memory['lost_entity_ids'])
        if self.spatial_memory.initialized:
            # The mapping service preserves the parent's obstacle and fuses current
            # anonymous depth for IDs without an attributable current surface.
            # The object's database identity remains active for the next observation.
            measured_ids = {obj['id'] for obj in observation['objects']}
            anonymous.update(key for key, evidence in context.get('unconfirmed_deliveries', {}).items()
                             if key not in measured_ids and evidence['observation_id'] == observation['observation_id']
                             and evidence['generation'] == observation['generation'] and evidence['measured_release_views'])
        from ..container_occupancy import completed_box_entries

        retired_geometry = set(memory['retired_entity_ids']) | completed_box_entries(records).keys()
        self.spatial_memory.require_entities(self._collision_entity_ids(context), retired_geometry, anonymous - retired_geometry)
        return await super().build_scene(context, exclusion_state)

    def _collision_entity_ids(self, context):
        """Keep active physical identities in scope through partial observations."""
        entities = self.object_memory.entities()
        return {identifier for identifier, row in entities.items()
                if row.get('kind') not in {'table', 'marker'} and row.get('status', 'active') == 'active'}

    def _bind_region(self, observation):
        identifier = self.state.get('destination_id') or self.task_bindings.get('destination_id')
        if identifier.startswith(('table-region:', 'surface-region:')):
            destination = (measured_table_region(observation, identifier.removeprefix('table-region:'))
                if identifier.startswith('table-region:') else
                measured_object_region(observation, identifier.removeprefix('surface-region:')))
            goal = self.task_progress.records[self.task_progress.current_id].get('placement_goal') or {}
            if goal.get('conditions'):
                from ..placement_relations import resolve_on_support
                destination = resolve_on_support(observation, self.task_progress.current_id, destination, goal['conditions'])
            observation['objects'] = [obj for obj in observation['objects'] if obj['id'] != identifier]
            observation['objects'].append(destination)
            observation.setdefault('scene_entities', {})[identifier] = copy.deepcopy(destination)
            self.planning_regions[identifier] = copy.deepcopy(destination)
            self.task_progress.bind_shared_work_area(destination, observation)
            request = self.task_progress.placement_requests[(self.task_progress.current_id, self.task_progress.transfer_index(), identifier)]
            request['release_mode'] = self.task_progress.records[self.task_progress.current_id]['release_mode']
            request['source'] = destination['source']
            request['free_placement'] = not destination['placement_reference'].get('fixed_xy', False)
            if not request['free_placement']:
                request.update(fixed_xy=True, selected_reference_world_xy_m=destination['placement_reference']['position_world_m'][:2])
            request['placement_preference'] = self.task_progress.records[self.task_progress.current_id].get(
                'placement_preference', 'clearance')
            return self.task_progress.placement_request(identifier)
        destination = observed_object(observation, identifier)
        if (destination['kind'] == 'bin' and self.task_progress.records[self.task_progress.current_id]['release_mode']
                == 'container_release'):
            from ..container_release import configure_release_region

            goal = self.task_progress.records[self.task_progress.current_id].get('placement_goal') or {}
            configure_release_region(destination, self.state['planning_settings'], position=goal.get('position'))
        self.task_progress.bind_shared_work_area(destination, observation)
        key = (self.task_progress.current_id, self.task_progress.transfer_index(), identifier)
        request = self.task_progress.placement_requests[key]
        request['release_mode'] = self.task_progress.records[self.task_progress.current_id]['release_mode']
        reference = destination['placement_reference']
        request['free_placement'] = not (reference.get('precise_xy') or reference.get('fixed_xy'))
        request.pop('fixed_xy', None)
        request['placement_preference'] = self.task_progress.records[self.task_progress.current_id].get(
            'placement_preference', 'clearance')
        if reference.get('precise_xy'):
            request.update(selected_reference_world_xy_m=copy.deepcopy(reference['position_world_m'][:2]),
                           xy_tolerance_m=reference['xy_tolerance_m'], precise_xy=True)
        else:
            request.pop('precise_xy', None)
            if reference.get('fixed_xy'):
                request.update(fixed_xy=True,
                    selected_reference_world_xy_m=copy.deepcopy(reference['position_world_m'][:2]))
        return self.task_progress.placement_request(identifier)

    async def execute(self, skill, context, arguments=None):
        if skill not in self.registry.handlers:
            raise ValueError('unregistered_skill:' + skill)
        arguments = arguments or {}
        if skill in {'identify_target', 'identify_destination', 'observe_scene', 'build_scene', 'choose_arm',
                     'generate_grasps'}:
            invalidate_placement(self, context, zone=skill in {'identify_target', 'identify_destination', 'observe_scene'})
        if skill == 'capture_scene':
            capture = await self.capture_scene_observation(context, arguments)
            return {'success': True, 'observation_id': capture['observation_id'], 'source': 'base_rgbd'}
        if skill == 'ground_task':
            from .grounding import prepare_grounding
            return await prepare_grounding(self, context, context['latest_capture'],
                                           initial=not self.state['facts'].get('task_grounded'))
        if skill == 'perceive_placement_zone':
            invalidate_placement(self, context, zone=True)
            if self.state['destination_id'].startswith(('table-region:', 'surface-region:')):
                self._bind_region(context['observation'])
            return await perceive_for_controller(self, context)
        if skill == 'identify_target' and self.task_progress.input_ids:
            identifier = arguments['target_id']
            root = self.task_progress.records.get(identifier, {}).get('root_input_id') or identifier
            if root not in self.task_progress.input_ids or (root == identifier and self.task_progress.verified_staging(root)):
                self._require_next_input_view(context)
        if skill == 'identify_target' and self.object_tasks:
            identifier = arguments['target_id']
            record = self.task_progress.records.get(identifier, {})
            root = record.get('root_input_id', identifier)
            if self.active_object_task is not None and root != self.active_object_task.target_refs[0]:
                raise ValueError('target_outside_active_object_task:' + identifier)
        if skill == 'check_remaining_inputs':
            return await self._remaining_after_return(context)
        if skill == 'select_target':
            return await self._select_target(context)
        if skill == 'verify_task_completion':
            await self._complete(context)
            self.state['status'] = 'running'
            context['completion_verification_epoch'] = self.observation_epoch
            context['completion_verification_ledger_revision'] = self.task_progress.ledger_revision
            return {'success': True, 'evidence': copy.deepcopy(self.state['completion_evidence'])}
        if skill == 'build_scene':
            mapping = BuildSceneArguments.model_validate(arguments)
            if mapping.exclusion_state == 'selected' and not (
                    self.state['facts'].get('target_selected') and self.state.get('target_id')):
                raise ValueError('selected_mapping_requires_current_target')
            if mapping.exclusion_state == 'observation':
                self.state['facts'].update(scene_ready=False, views_ready=False)
                return await self.build_scene(context, 'observation')
        if skill == 'identify_target' and self.state['facts'].get('target_selected'):
            if context.get('holding') or self.state.get('partial_execution_failure'):
                raise ValueError('target_change_requires_verified_release')
            previous = self.task_progress.records.get(self.state.get('target_id'), {})
            if (self.state['facts'].get('grasp_completed') and not previous.get('confirmed_observation_id')
                    and not previous.get('container_entry')):
                raise ValueError('target_change_requires_verified_release')
            pose_facts = {key: self.state['facts'].get(key, False)
                          for key in ('observation_pose_ready', 'grasp_view_ready')}
            self.reset_transfer(context)
            self.state['facts'].update(pose_facts)
        if skill == 'identify_target':
            identifier = arguments['target_id']
            # A shared staging transfer uses the root source; a later owned pickup can require its new location.
            task = self.active_object_task or self.task_spec
            self._refresh_observed_support(context, identifier, task)
        if skill == 'vla_unpack':
            return await self._vla_unpack(context)
        if skill == 'move_to_observe':
            result = await super().execute(skill, context, arguments)
            if result_status(result) == 'success':
                if arguments.get('viewpoint', 'configured') == 'configured':
                    arrival = self.simulation.joint_feedback(self.state['generation'])
                    self.require_observation_pose(context, arrival)
                    release = context.get('post_place_capture') or {}
                    transfer = context.get('pending_transfer') or {}
                    if (transfer.get('verified') and release.get('observation_id')
                            and (context.get('latest_capture') or {}).get('observation_id') == release['observation_id']):
                        context['delivery_return'] = {'release_id': release['observation_id'],
                            'generation': release['generation'], 'epoch': self.observation_epoch,
                            'feedback_time': arrival['time'], 'session_id': arrival['session_id']}
                        result.pop('capture_required', None)
                        result['next_observation'] = ('survey_source' if self.task_spec.scope == 'all' else 'check_task_ledger')
                        context['view_evidence'].update(geometry_analysis_pending=False, reason='delivery_return_completed')
                        context['observation_checkpoint'] = 'delivery_return_completed'
                context.pop('unpacked_grasp_capture', None)
                context.pop('unpacked_grasp_target_id', None)
            return result
        if skill == 'generate_grasps':
            # Candidate replacement revokes any plan built for the previous set,
            # including when the new sampling attempt fails.
            self.state['facts'].update(plan_ready=False, grasps_ready=False)
            for key in ('plan', 'plan_binding', 'plan_observation_id', 'grasps', 'grasps_observation_id'):
                context.pop(key, None)
            self.emit('skill_configuration', '本次抓取使用工作台配置', {
                'source': 'operator_configuration',
                'parameters': {key: context['planning_settings'][key] for key in (
                    'cad_grasp_insertion_m', 'rag_grasp_insertion_m')},
                'target_id': self.state['target_id'], 'arm': self.state['arm']})
            observation = context['observation']
            destination = observed_object(observation, self.state['destination_id'])
            if destination['kind'] == 'bin':
                self._bind_region(observation)
                self.require_grasp_view(context)
                if not self.state['facts'].get('views_ready'):
                    raise ValueError('current_target_geometry_required')
                context['grasp_placement_request'] = {
                    'object_id': self.state['target_id'],
                    'transport_region': container_transport_region(destination, self.spatial_memory.scene, observation),
                    'orientation_mode': 'preserve',
                    'release_mode': self.task_progress.records[self.state['target_id']]['release_mode'],
                    'free_placement': not destination['placement_reference'].get('fixed_xy', False)}
                context['grasps'] = await self.generate_bound_grasps(context, observation)
                context['grasps_observation_id'] = observation['observation_id']
                return context['grasps']
        if skill == 'verify_placement':
            target = self.state['target_id']
            record = self.task_progress.records[target]
            if record.get('release_mode') == 'container_release':
                from ..demo_transfer_verification import valid_container_entry

                entry = record.get('container_entry') or {}
                if (entry.get('source') != 'bound_container_release'
                        or not valid_container_entry(entry, target, record.get('destination_id'), record.get('release_feedback_id'))):
                    raise DiagnosticError('container_release_unconfirmed', {'target_id': target})
                return {'success': True, 'status': 'success', 'verification_scope': 'bound_container_release',
                        'target_id': target, 'receipt_id': entry['receipt_id']}
            receipt = context.get('pending_landings', {}).get(target)
            if not receipt or receipt.get('release_feedback_id') != record.get('release_feedback_id'):
                raise DiagnosticError('release_receipt_missing', {'target_id': target})
            frame = await self._post_release_frame(context)
            observation = await self.observe(context, capture=frame, checkpoint='post_place')
            await self._record_observed_landing(context, observation, target)
            result = record.get('observed_landing') or {}
            if (result.get('release_feedback_id') != receipt['release_feedback_id'] or
                    result.get('observation_id') != observation['observation_id'] or result.get('status') != 'inside'):
                raise DiagnosticError('post_release_landing_unverified', result)
            if not context.get('pending_landings') and context.get('post_place_processed') == frame['observation_id']:
                # The receipt changed transport status. The verified scene still measures this exact exposure.
                from .observation_inputs import analysis_key
                context['_observation_analysis']['verified_return_key'] = analysis_key(
                    context, frame['observation_id'], 'post_place', True, False, self.object_memory, self.spatial_memory)
            self.state['facts']['table_release_verified'] = receipt['destination_id'] == self.task_bindings.get('work_area_id')
            return {'status': 'success', 'success': True, 'observed_landing': result}
        if skill == 'identify_destination':
            if arguments['release_mode'] == 'container_release' and arguments['destination_kind'] != 'container':
                raise ValueError('container_release_requires_container')
            identifier = arguments['destination_id']
            observation = context['observation']
            entity = observation.get('scene_entities', {}).get(identifier, {})
            if entity.get('kind') == 'table':
                destination = measured_table_region(observation, identifier)
                identifier = destination['id']
            else:
                destination = observed_object(observation, identifier)
                if destination['kind'] not in {'marker', 'bin'} and arguments['destination_kind'] == 'support_region':
                    destination = measured_object_region(observation, identifier)
                    identifier = destination['id']
            if destination['kind'] not in {'marker', 'bin'}:
                raise ValueError('destination_requires_measured_region_or_container')
            measured_kind = 'container' if destination['kind'] == 'bin' else 'support_region'
            if arguments['destination_kind'] != measured_kind:
                raise DiagnosticError('destination_kind_mismatch', {
                    'destination_id': identifier, 'declared_kind': arguments['destination_kind'],
                    'measured_kind': measured_kind, 'entity_kind': destination['kind'],
                    'observation_id': observation.get('observation_id')})
            local_task = self.active_object_task or self.task_spec
            final_goal = (local_task if local_task and arguments['destination_id'] == local_task.destination_ref else None)
            if destination['kind'] == 'bin' and arguments['release_mode'] == 'container_release':
                from ..container_release import configure_release_region

                configure_release_region(destination, self.state['planning_settings'],
                    position=final_goal.placement_position if final_goal and final_goal.placement_position else '盒内')
            if (arguments.get('placement_mode') == 'configured_xy'
                    and not (final_goal and final_goal.placement_conditions)
                    and destination.get('source') != 'measured_object_surface'
                    and destination.get('position_source') != 'configured_xy_measured_support'
                    and not destination.get('placement_reference', {}).get('configured_release_region')):
                raise ValueError('fixed_xy_requires_configured_region')
            if local_task is not None and arguments['destination_id'] not in {
                    local_task.destination_ref, local_task.work_area_ref, *local_task.allowed_intermediate_refs}:
                return {'success': False, 'status': 'failure', 'reason': 'intermediate_destination_not_compiled'}
            if destination.get('position_source') == 'configured_xy_measured_support':
                if destination['placement_reference'].get('named_position') or arguments.get('placement_mode') == 'configured_xy':
                    destination['placement_reference']['fixed_xy'] = True
                else:
                    destination['placement_reference'].pop('fixed_xy', None)
            for key in ('grasps', 'plan', 'place_plan', 'place_plan_binding', 'place_plan_observation_id',
                        'grasp_placement_request', 'reachability_evaluations'):
                context.pop(key, None)
            for fact in ('grasps_ready', 'plan_ready', 'place_plan_ready',
                         'arm_selected', 'arms_evaluated',
                         'destination_is_container'):
                self.state['facts'][fact] = False
            self.state['destination_id'] = identifier
            destination = {**destination, 'reference_id': arguments['destination_id']}
            context['destination'] = destination
            context['destination_orientation_mode'] = 'preserve'
            self.task_progress.records[self.state['target_id']].update(
                destination_id=identifier, destination_ref=arguments['destination_id'],
                destination_kind=destination['kind'], release_mode=arguments['release_mode'],
                placement_goal=({'position': final_goal.placement_position, 'quote': final_goal.placement_quote,
                                 'conditions': [c.model_dump() for c in final_goal.placement_conditions]}
                                if final_goal and final_goal.placement_position else None),
                placement_preference=arguments.get('placement_preference', 'clearance'))
            if destination['kind'] == 'marker':
                self._bind_region(context['observation'])
            self.state['facts']['destination_is_container'] = measured_kind == 'container'
            self.state['facts']['container_release_mode'] = arguments['release_mode'] == 'container_release'
            return {'destination_id': identifier, 'success': True, 'release_mode': arguments['release_mode'],
                    'placement_preference': arguments.get('placement_preference', 'clearance'),
                    'selection_scope': 'bound_region_not_yet_validated_motion_goal'}
        if skill == 'choose_arm':
            target = observed_object(context['observation'], self.state['target_id'])
            requested = arguments.get('arm', 'auto')
            locked = self.task_progress.bound_arm()
            if locked is not None:
                if requested not in ('auto', locked):
                    raise ValueError('single_arm_transfer_cannot_switch_arm')
                requested = locked
            evaluations = await self.call_algorithm(self.algorithms.evaluate_reachability,
                context['observation'], self.state['target_id'], self.state['destination_id'],
                requested_arm=None if requested == 'auto' else requested,
                scene=self.spatial_memory.scene,
                release_mode=self.task_progress.records[self.state['target_id']]['release_mode'],
                planning_settings=context['planning_settings'])
            context['reachability_evaluations'] = evaluations
            available = [arm for arm in ('A', 'B') if evaluations.get(arm, {}).get('reachable')
                         and requested in ('auto', arm)]
            if context.get('holding'):
                available = [arm for arm in available if arm == context['holding']['arm']]
            if not available:
                return {'success': False, 'reason': 'no_common_arm_for_source_and_fixed_destination', 'evaluations': evaluations}
            target_position = np.asarray(target['points_world_m'], float).mean(axis=0)
            arm_costs = {}
            for candidate_arm in available:
                tcp = np.asarray(context['observation']['arms'][candidate_arm]['tcp'], float)
                arm_costs[candidate_arm] = float(np.linalg.norm(target_position - tcp[:3, 3]))
            arm = min(available, key=lambda value: (arm_costs[value], value))
            context['arm_selection'] = {'source': 'numerical_feasibility_and_tcp_distance',
                'eligible_arms': available, 'source_distance_m': arm_costs,
                'selected_arm': arm}
            self.task_progress.bind_arm(arm)
            self.state['arm'] = arm
            return {'arm': arm, 'evaluations': evaluations, 'success': True}
        if skill == 'plan_place':
            for key in ('place_plan', 'place_plan_binding', 'place_plan_observation_id'):
                context.pop(key, None)
            self.state['facts']['place_plan_ready'] = False
            await self.verify_scene(context)
            observation = self.measured_state(context)
            await self.execution_stage(context, 'prepare_attachment', self.prepare_attachment, context, observation)
            self.state['current_step'].update(stage='prepare_fixed_placement', stage_started_at=time.time())
            request = self._bind_region(context['observation'])
            selection = await prepare_fixed_placement(self, context, observation, request)
            if selection.get('status') != 'success':
                return selection
            self.state['current_step'].update(stage='plan_place_path', stage_started_at=time.time())
            binding = self.motion_plan_binding(context, observation=observation)
            context['place_plan'] = await self.call_algorithm(self.algorithms.plan_place, observation,
                self.state['target_id'], self.state['arm'], self.spatial_memory.scene, context['holding'],
                self.state['destination_id'], planning_settings=context['planning_settings'],
                placement_request=self._bind_region(context['observation']),
                placement_resolution=context['placement_resolution'], report_progress=True)
            binding.require_current(self.motion_plan_binding(context))
            context['place_plan']['input_binding'] = binding.model_dump()
            context['place_plan_observation_id'] = context['observation']['observation_id']
            context['place_plan_binding'] = {key: self.state[key] for key in ('target_id', 'destination_id', 'arm')}
            return context['place_plan']
        if skill == 'execute_place':
            expected = {key: self.state[key] for key in ('target_id', 'destination_id', 'arm')}
            if context.get('place_plan_binding') != expected:
                raise ValueError('place_plan_binding_changed')
        if skill == 'verify_unpack':
            result = await super().execute(skill, context, arguments)
            if result.get('success'):
                result['product_id'] = result['output_entity_id']
            return result
        return await super().execute(skill, context, arguments)

    async def _judge(self, context, requests, *, extra=None, include_task=True, reference=None, verification_capture=None):
        capture = context['latest_capture'] if verification_capture is None else verification_capture
        if verification_capture is not None and (extra or {}).get('verification_scope') in {'delivery_source', 'task_completion'}:
            returned = context.get('delivery_return') or {}
            if (not returned.get('release_id') or returned['release_id'] != capture['observation_id']
                    or returned.get('epoch') != self.observation_epoch or capture.get('generation') != self.state['generation']
                    or (context.get('post_place_capture') or {}).get('observation_id') != capture['observation_id']):
                raise ValueError('completion_release_frame_changed')
        elif verification_capture is not None:
            from ..robot_skills.grasp_verification import WRIST_CAMERAS
            arm = self.state['arm']
            if ((extra or {}).get('verification_scope') != 'grasp_result'
                    or set(capture.get('views', {})) != {WRIST_CAMERAS[arm]}
                    or capture.get('generation') != self.state['generation'] or capture.get('source') != 'gripper_wrist_rgbd'
                    or capture.get('arm') != arm or (extra or {}).get('selected_arm') != arm
                    or len(requests) != 1 or requests[0].name != 'object_held'):
                raise ValueError('invalid_wrist_judgment_scope')
        elif context.get('capture_epochs', {}).get(capture['observation_id']) != self.observation_epoch:
            raise ValueError('fresh_observation_required_before_visual_judgment')
        audit, done = self.visual_audit_sink()
        self.judgments.audit = audit
        try:
            judgment_context = ({'task': self.task_spec.model_dump(mode='json'),
                         'object_task': self.active_object_task.model_dump(mode='json') if self.active_object_task else None,
                         'environment_assumptions': copy.deepcopy(self.environment_assumptions),
                         'target_id': self.state.get('target_id'),
                         'destination_id': self.state.get('destination_id')} if include_task else {})
            judgment_context = {**judgment_context, **(extra or {})}
            observation = context.get('observation', {})
            scope = judgment_context.get('verification_scope')
            if scope == 'input_membership' and observation.get('observation_id') == capture['observation_id']:
                identifiers = {judgment_context.get('subject', {}).get('id')}
                masks = {camera: {'ID' + identifier: mask for identifier, mask in {**view.get('identity_masks', {}), **view.get('instance_masks', {})}.items()
                                  if identifier in identifiers}
                         for camera, view in observation.get('views', {}).items()}
                judgment_context.update(visual_modalities=['rgb'], visual_masks=masks)
            elif (scope in {'policy_condition', 'task_completion'}
                    and observation.get('observation_id') == capture['observation_id']):
                judgment_context.setdefault('visual_masks', {camera: view.get('identity_masks', view.get('instance_masks', {}))
                    for camera, view in observation.get('views', {}).items()})
            return await self.call_algorithm(self.judgments.judge, capture, requests=requests,
                context=judgment_context,
                reference=context['identity_reference'] if reference is None else reference)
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
                if not self.is_observation_pose(context, self.simulation.joint_feedback(self.state['generation'])):
                    raise DiagnosticError('next_selection_requires_observation_pose', {'previous_id': active_input})
                shared_evidence = {key: self.state['facts'].get(key, False)
                                   for key in ('observed', 'observation_pose_ready', 'grasp_view_ready')}
                self.reset_transfer(context)
                self.state['facts'].update(shared_evidence)
            active_input = identifier

        async def after_target(identifier):
            completed = self.task_progress.completed_input_ids()
            if identifier not in completed:
                return {'status': 'unknown', 'success': False,
                        'reason': 'policy_target_not_verified:' + identifier}
            await self.close_transfer_motion()

        async def invoke(name, args):
            return await self._invoke_policy_skill(name, args, context)

        async def judge(request: GraphDecisionRequest):
            name, bindings = request.condition, request.bindings
            choices, branches = request.choices, request.branches
            declared = {(node.condition, tuple(node.choices), node.rule) for scope in [graph, *graph.subgraphs]
                        for node in scope.nodes if node.type == 'router'}
            if (name, tuple(choices), request.rule) not in declared:
                raise ValueError('undeclared_policy_judgment:' + name)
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
            result = await self._judge(context, requests, extra={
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
        repeatable = {name for name, contract in self.registry.contracts.items() if contract.repeatable}

        def emit_graph(kind, title, data):
            if kind == 'policy_node_started':
                self.state['active_policy_node'] = copy.deepcopy(data)
            self.emit(kind, title, data)

        self.graph_executor = NativeGraphExecutor(invoke, target_ids=pending,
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
            check_cancelled=self.check_generation, emit=emit_graph, repeatable_skills=repeatable,
            step_limit=131072)
        self.graph_executor.update_entity_refs(context.get('grounded_refs', {}))
        try:
            await self.graph_executor.run(graph)
        except BaseException as error:
            await self.close_transfer_motion(error)
            raise
        else:
            await self.close_transfer_motion()

    async def _invoke_policy_skill(self, name, args, context):
        from ..core.outcome_evidence import outcome_state
        from ..core.outcomes import GraphSkillResult
        try:
            result = await self._step(name, context, args)
        except Exception as error:
            result = skill_error_result(error, self.state, args)
        result = bind_failure_context(result, skill=name, arguments=args, state=self.state)
        outputs = {field: result[field] for field in self.registry.contracts[name].result_bindings.values()
                   if field in result}
        return GraphSkillResult(status=result_status(result), outputs=public_summary(outputs),
                                evidence=outcome_state(result))

    async def _complete(self, context):
        from ..agent.completion import (
            completion_expected_status,
            completion_failures,
            completion_obligations,
            source_presence_request,
        )

        for identifier, receipt in context.get('pending_landings', {}).items():
            raise DiagnosticError('post_release_landing_unverified', {'target_id': identifier,
                'observations': context.get('landing_observations', {}).get(receipt['binding_id'], [])})
        completed = self.task_progress.completed_input_ids(require_landing=True)
        if context.get('post_place_capture') and self.task_spec.completion_pose in {None, 'observation'}:
            returned = context.get('delivery_return') or {}
            if (returned.get('release_id') != context['post_place_capture']['observation_id']
                    or returned.get('epoch') != self.observation_epoch or not self.is_observation_pose(context)):
                raise DiagnosticError('completion_requires_verified_return', {})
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
        pose_proof = None
        if self.task_spec.completion_pose == 'observation':
            feedback = self.simulation.joint_feedback(self.state['generation'])
            if not self.is_observation_pose(context, feedback):
                raise DiagnosticError('completion_pose_unconfirmed', {
                    'component': 'robot_feedback', 'expected_pose': 'observation',
                    'actual_feedback': feedback})
            pose_proof = {'success': True, 'expected_pose': 'observation',
                          'source': 'actual_joint_feedback', 'actual_feedback': feedback}
        if self.task_spec.completion_pose == 'initial':
            from ..robot_skills.return_pose import initial_pose_verdict
            if context.get('holding') or self.holding_state is not None:
                raise DiagnosticError('completion_pose_unconfirmed', {'reason': 'empty_hands_unconfirmed'})
            pose_proof = initial_pose_verdict(context['initial_joint_reference'], self.simulation.joint_feedback(self.state['generation']))
            self.state['completion_pose_evidence'] = pose_proof
            self.state['facts']['at_initial_pose'] = bool(pose_proof['success'])
            if not pose_proof['success']:
                raise DiagnosticError('completion_pose_unconfirmed', pose_proof)
        self.state['completion_pose_evidence'] = copy.deepcopy(pose_proof)
        returned = context.get('delivery_return') or {}
        capture = context.get('latest_capture') if (not returned or returned.get('next_capture_id')) else context.get('post_place_capture')
        if not context.get('post_place_capture') and (self.task_spec.scope == 'all'
                or self.task_spec.visual_completion_conditions or any(task.visual_completion_conditions for task in self.object_tasks.values())):
            capture = await self.capture_scene_observation(context, {'capture_mode': 'reuse_current'}, purpose='task_completion')
        if not capture:
            raise DiagnosticError('completion_frame_unavailable', {})
        self.record_observation(capture, 'task_completion')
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
        presence = context.get('source_presence_evidence', {})
        reuse_presence = (self.task_spec.scope == 'all' and presence.get('observation_id') == capture['observation_id']
                         and presence.get('epoch') == self.observation_epoch)
        if self.task_spec.scope == 'all' and returned:
            remaining = await self._remaining_after_return(context)
            if remaining['status'] != 'empty':
                raise DiagnosticError('source_not_confirmed_empty', remaining)
            presence = {'result': returned['source_presence']}
            reuse_presence = True
        if self.task_spec.scope == 'all' and not reuse_presence:
            presence = {'result': self._source_presence(context, capture['observation_id'])}
            reuse_presence = True
        if requests:
            result = await self._judge(context, requests, verification_capture=capture if returned else None, extra={'verification_scope': 'task_completion',
                'verified_robot_pose': pose_proof, 'condition_subjects': condition_subjects})
        else:
            result = {'judgments': {}, 'evidence': {'source': 'verified_task_ledger_and_joint_feedback',
                      'model_called': False}, 'verified_obligations': completion_obligations(
                          self.task_progress.snapshot(), self.object_memory.snapshot())}
        if initial_hold:
            result['initial_no_motion'] = copy.deepcopy(initial_hold)
        if reuse_presence:
            requests.append(source_presence_request())
            result['judgments']['source_has_remaining_input'] = copy.deepcopy(
                presence['result']['judgments']['source_has_remaining_input'])
            result['reused_source_presence'] = copy.deepcopy(presence)
        self.state['completion_evidence'] = result
        result['expected_status'] = {request.name: completion_expected_status(request.name) for request in requests}
        failed = completion_failures(result['judgments'])
        if failed:
            details = judgment_details(result, requests, failed_names=failed)
            for check in details['diagnostic_checks']:
                check['expected_status'] = completion_expected_status(check['name'])
            raise DiagnosticError('task_completion_unconfirmed', details)
        self.state['status'] = 'succeeded'

    async def _run(self, run_id, initial):
        from ..robot_skills.return_pose import initial_joint_reference
        context = {'initial': initial, 'planning_settings': copy.deepcopy(self.state['planning_settings'])}
        graph_started = False
        from ..object_memory import ObjectMemory
        from ..spatial_memory import SpatialMemory
        self.object_memory = ObjectMemory()
        self.spatial_memory = SpatialMemory()
        self.geometry_measurements = {}
        self.planning_regions = {}
        self.task_spec = self.task_bindings = self.policy_graph = None
        self.object_tasks = {}
        self.active_object_task = None
        self.observation_epoch = 0
        self.graph_executor = None
        self.state.pop('partial_execution_failure', None)
        for key in ('failure_report', 'policy_failure', 'error_details', 'error_code', 'failed_step', 'failure_source',
                    'policy_graph', 'task_spec', 'grounding', 'scene_association', 'task_bindings'):
            self.state.pop(key, None)
        self.compiler.reset()
        self.task_progress = PolicyTaskProgress(self.state['instruction'], 'collection', None,
                                                selection_order='visual')
        self.state.update(task='grasp_place', controller='responses_policy_graph',
                          requested_arm=None, attributes={'kind': 'any', 'color': 'any'},
                          destination_attributes={'kind': 'any', 'color': 'any'})
        self.state['facts'].update(needs_place=True, collection_task=True, center_reachability_enabled=True,
                                   objects_ready=False, collision_map_initialized=False,
                                   observed=False, task_verified=False)
        self.emit('run_start', '执行在线策略图', {'instruction': self.state['instruction']})
        try:
            context['initial_joint_reference'] = initial_joint_reference(initial)
            self.state['facts'].update(grasp_view_ready=False, capture_ready=False, task_grounded=False)
            self.begin_step('compile_task')
            await self._bootstrap(context)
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
            if (not self.state['facts'].get('task_verified')
                    or context.get('completion_verification_epoch') != self.observation_epoch
                    or context.get('completion_verification_ledger_revision') != self.task_progress.ledger_revision):
                raise ValueError('policy_finished_without_current_completion_verification')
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
            self.emit('skill_error', '策略执行需要处理', {'code': record['error_code'], 'failure_source': record['failure_source'],
                      'details': record['error_details'], 'failure_report': record['failure_report']})
        finally:
            self.state['task_progress'] = execution_snapshot(
                self.task_progress, self.object_memory, self.geometry_measurements, self.planning_regions)
            self.state['current_step'] = None
            memory_calls = sum(event['kind'] == 'visual_decisions_call'
                and event.get('data', {}).get('purpose') == 'update_object_memory' for event in self.events)
            self.state['metrics'] = {'run_duration_s': time.monotonic() - self.run_started_at,
                'responses_call_count': self.compiler.budget.used + memory_calls,
                'compile_responses_call_count': self.compiler.budget.used,
                'objects_responses_call_count': memory_calls,
                'runtime_stages': copy.deepcopy(self.runtime_timings)}
            self.emit('run_end', '任务结束', self.state)
            if self.experiment is not None:
                self.experiment.stop(self.state)
