"""Execution adapters for unpack skills and data-only product evidence projection."""
import asyncio
import copy

import numpy as np

from ..memory.contracts import ObjectRecord, ProductRegistration, valid_product_creation, valid_timed_unpack, valid_unpack_input
from ..runtime.diagnostics import DiagnosticError
from ..robot.motion_sequence import CONTROLLER_DT_S, controller_points
from ..robot.errors import joint_feedback_matches
from ..workcell.unpack import vla_processing_effect, vla_unpack_configuration


def unpack_product_proposal(input_id, action, visual, *, owner_id, source: ObjectRecord, input_evidence, generation):
    """Create a lineage proposal from matching motion and visual evidence for this input."""
    raw = action.get('provenance') or {}
    receipt_keys = ('ok', 'completed', 'run_id', 'completion_method', 'duration_s', 'elapsed_s',
                    'policy_stopped', 'stop_epoch', 'accepted_frames',
                    'policy_started_mono_us', 'post_stop_sample_mono_us')
    evidence = {**visual, 'source': 'visually_verified_unpack', 'verification_source': 'openai_responses',
        'processing_skill': action.get('processing_skill'), 'process_id': action.get('process_id'),
        'input_entity_id': input_id, 'owner_id': owner_id, 'action_id': action.get('action_id'),
        'generation': generation, **input_evidence,
        'timed_receipt': {key: raw.get(key) for key in receipt_keys},
        'relationship': 'product_inherits_input_task'}
    if (visual.get('generation') != generation or visual.get('input_entity_id') != input_id
            or visual.get('process_id') != action.get('process_id') or visual.get('owner_id') != owner_id
            or source.id != input_id or source.color != 'pink' or action.get('target_id') != input_id
            or action.get('owner_id') != owner_id or action.get('generation') != generation
            or action.get('completed') is not True or action.get('kind') != 'unpack'
            or any(action.get(k) != v for k, v in input_evidence.items())
            or action.get('source') != 'tianji_base_vla'
            or not valid_product_creation(evidence, input_id, action.get('process_id'))):
        raise ValueError('unpack_requires_bound_visual_and_timed_receipts')
    output = vla_processing_effect()['output']
    boxes = visual['boxes']
    camera = max(boxes, key=lambda c: (boxes[c][2] - boxes[c][0]) * (boxes[c][3] - boxes[c][1]))
    frame = visual['observation_id']
    return ProductRegistration(event_key='process:' + action['process_id'], attributes={
        **output, 'world_key': source.world_key, 'process_id': action['process_id'], 'input_entity_id': input_id,
        'processing_skill': 'vla_unpack', 'identity_source': 'responses_scene_assignment', 'creation_evidence': evidence,
        'reference_observation_id': frame, 'reference_camera_id': camera, 'bbox': boxes[camera],
        'current_identity_proposal': {'observation_id': frame, 'boxes': boxes, 'request_hash': visual['request_hash']},
        'observation_id': frame, 'confirmed_observation_id': frame, 'visibility': 'visible',
        'identity_request_hash': visual['request_hash'],
        'roles': ['product', 'collision'], 'processing_history': [*source.processing_history, 'vla_unpack'],
        'segmentation_query': {'kind': output['kind'], 'color': output['color'], 'asset_id': output['asset_id'],
                               'scene_quote': output['description'], 'prompt': 'black mechanical part'}})


class ProcessingSkills:
    def _verified_processing_release(self, context):
        target = self.state['target_id']
        verification = context.get('place_verification', {})
        release = verification.get('visual_evidence', {})
        pending = context.get('pending_transfer')
        if pending is None:
            from .transfer_receipts import release_execution_evidence_id
            if (not release_execution_evidence_id(release) or
                    context.get('release_execution_evidence', {}).get('owner_id') != self.run_id):
                raise ValueError('unpack_requires_verified_table_release_and_empty_hands')
            pending = {'target_id': release.get('target_id'),
                       'destination_id': release.get('destination_id'), 'verified': True}
        work_area_id = self.task_progress.object_tasks.get(target, self.task_spec).work_area_ref
        if (context.get('holding') or verification.get('success') is not True
                or release.get('status') != 'released' or release.get('target_id') != target
                or release.get('destination_id') != work_area_id or not work_area_id
                or pending.get('target_id') != target or pending.get('destination_id') != work_area_id
                or pending.get('verified') is not True or not release.get('release_feedback_id')
                or release.get('generation') != self.state['generation']):
            raise ValueError('unpack_requires_verified_table_release_and_empty_hands')
        return release

    def _unpack_input(self, context, observation_id):
        """Bind one physical input to the task's requested preceding operation."""
        target = self.state['target_id']
        spec = self.task_progress.object_tasks.get(target, self.task_spec)
        entity = self.object_memory.entities().get(target, {})
        if (context.get('holding') or 'vla_unpack' not in spec.processing
                or entity.get('color') != vla_processing_effect()['input']['color']):
            raise ValueError('unpack_requires_selected_input_and_empty_hands')
        if spec.work_area_ref:
            release = self._verified_processing_release(context)
            return {'table_release_feedback_id': release['release_feedback_id']}

        record = self.task_progress.records[target]
        proof = record.get('observed_support') or {}
        pending = context.get('pending_transfer') or {}
        if (self.task_progress.current_id != target or record.get('transfers')
                or (pending and (pending.get('target_id') == target or pending.get('verified') is not True))
                or proof.get('target_id') != target or not proof.get('request_hash')
                or proof.get('generation') != self.state['generation']
                or not proof.get('observation_id') or proof['observation_id'] != record.get('source_observation_id')
                or proof['observation_id'] != observation_id
                or (spec.source_ref and (proof.get('status') != 'yes'
                                         or proof.get('requested_source_id') != spec.source_ref))):
            raise ValueError('unpack_requires_current_input_observation')
        return {'observed_input': copy.deepcopy(proof)}

    async def _released_input_on_table(self, context, staged, release_id):
        from ..task_graph.decisions import JudgmentRequest

        target = self.state['target_id']
        question = JudgmentRequest(name='input_on_table', instructions=(
            'Is the same pink package identified by the target reference now resting directly on the work table? '
            'Use all current RGB views together. One clear wrist view can suffice. No fixed XY or orientation. '
            'Answer yes only if both this identity and its support are clear. Answer no if this input is clearly '
            'elsewhere or the table is visibly empty. Use unknown for occlusion, ambiguous identity, conflicting '
            'views or insufficient coverage. A different pink package, a release receipt or an intended location '
            'cannot establish presence.'))
        from ..runtime.placement_review import PLACEMENT, placement_subject, record_review
        from ..runtime.grounding import _check_capture

        subject = placement_subject(self, context, staged)
        from ..orchestration.visual_contracts import visual_needs
        needs = visual_needs(self.registry, 'prepare_unpack')
        run_id = self.run_id
        answer = await self._judge_scene_conditions(context, [PLACEMENT, question], extra={
            'verification_scope': 'unpack_input', 'target_id': target, 'release_feedback_id': release_id,
            'needs': needs, 'subject': subject})
        _check_capture(self, context, staged, run_id)
        self.check_generation()
        evidence = answer['evidence']
        if (evidence.get('purpose') != 'verify_unpack_input' or not evidence.get('request_hash')
                or evidence.get('observation_id') != staged['observation_id']
                or sorted(evidence.get('camera_ids', ())) != ['1', '2', '3']
                or self.state['target_id'] != target or self.state['generation'] != staged['generation']
                or self._verified_processing_release(context)['release_feedback_id'] != release_id):
            raise ValueError('unpack_response_binding_changed')
        states = {answer['judgments'][name]['status'] for name in ('placement', 'input_on_table')}
        status = 'no' if 'no' in states else 'unknown' if 'unknown' in states else 'yes'
        record_review(self, context, staged, {'judgments': {'placement': {'status': status}},
            'evidence': evidence}, needs)
        return {'source': 'verify_unpack_input', 'target_id': target, 'release_feedback_id': release_id,
                'generation': staged['generation'], 'observation_id': staged['observation_id'],
                'request_hash': evidence['request_hash'], 'status': status}

    def _prepared_unpack_input(self, context):
        preparation = context.get('vla_pose_execution') or {}
        before = preparation.get('before_unpack') or {}
        binding = self._unpack_input(context, before.get('observation_id'))
        recorded = preparation.get('input_evidence') or {}
        if 'table_release_feedback_id' in binding:
            binding['observed_input'] = recorded.get('observed_input')
        target, generation = self.state['target_id'], self.state['generation']
        if (preparation.get('target_id') != target or preparation.get('generation') != generation
                or recorded != binding or not valid_unpack_input(binding, target, generation, before.get('observation_id'))):
            raise ValueError('unpack_requires_completed_vla_pose')
        return binding

    def _require_vla_preparation(self, context):
        config = vla_unpack_configuration()
        feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
        if feedback.get('enable_state') != {'A': 0, 'B': 0} or feedback.get('active_commands'):
            raise ValueError('vla_preparation_disable_unconfirmed')
        for arm, degrees in config['preparation_joints_deg'].items():
            actual = feedback.get('arms', {}).get(arm, {}).get('joints_rad')
            if not joint_feedback_matches(actual, np.deg2rad(degrees)):
                raise ValueError('vla_preparation_pose_changed:' + arm)

    async def _prepare_unpack(self, context, input_mode):
        binding = self._unpack_input(context, (context.get('observation') or {}).get('observation_id'))
        released = 'table_release_feedback_id' in binding
        if input_mode != ('released' if released else 'observed'):
            raise ValueError('unpack_input_mode_mismatch')
        if released:
            from ..runtime.recovery_view import empty_return_map
            feedback = await asyncio.to_thread(self.simulation.joint_feedback, self.state['generation'], refresh=True)
            staged = await empty_return_map(self, context, self.state['target_id'], 'vla_staged', feedback)
            scene = self.spatial_memory.scene | {'return_after_place': True}
        else:
            await self.verify_scene(context)
            staged = context['latest_capture']
            scene = self.spatial_memory.scene
            frame = binding['observed_input']['observation_id']
            if (scene.get('mapping_strategy', {}).get('requested_scope') != 'global'
                    or scene.get('global_observation_id') != frame
                    or scene.get('exclusion_state') != 'observation' or scene.get('observation_id') != frame
                    or staged.get('observation_id') != frame or staged.get('generation') != self.state['generation']):
                raise ValueError('unpack_requires_current_input_map')
            self.require_grasp_view(context, staged)
            for key in ('pending_transfer', 'post_place_capture', 'post_place_verification_input', 'delivery_view'):
                context.pop(key, None)
        if (set(staged['views']) != {'1', '2', '3'} or any(
                view.get('rgb') is None or (released and view.get('capture_time', 0) <= feedback['time'])
                for view in staged['views'].values())):
            raise DiagnosticError('unpack_reference_frame_incomplete', {'observation_id': staged['observation_id']})
        if released:
            context.setdefault('capture_epochs', {})[staged['observation_id']] = self.observation_epoch
            await self.capture_observation(context, capture=staged)
            self.record_observation(staged, 'before_unpack')
            binding['observed_input'] = await self._released_input_on_table(
                context, staged, binding['table_release_feedback_id'])
        proof = binding['observed_input']
        self.emit('unpack_input_observation', '核对本件粉色包装是否在桌面上', proof)
        if proof.get('status') != 'yes':
            unseen = proof.get('status') == 'unknown'
            return {'success': False, 'status': 'unknown' if unseen else 'failure',
                    'reason': 'unpack_input_unobservable' if unseen else 'unpack_input_not_on_table',
                    'target_id': self.state['target_id'], 'details': proof}
        if not valid_unpack_input(binding, self.state['target_id'], self.state['generation'], staged['observation_id']):
            raise ValueError('unpack_requires_current_table_evidence')
        before = {'observation_id': staged['observation_id'], 'generation': staged['generation'],
                  'session_id': staged['session_id'], 'time': staged['time'],
                  'bridge_instance_id': staged['bridge_instance_id'], 'geometry_revision': staged['geometry_revision'],
                  'rgb': {camera: view['rgb'] for camera, view in staged['views'].items()}}
        if not released:
            entity = context['observation']['scene_entities'][self.state['target_id']]
            proposal = entity.get('current_identity_proposal') or {}
            if (proposal.get('observation_id') != before['observation_id']
                    or proposal.get('generation') != before['generation'] or not proposal.get('boxes')):
                raise ValueError('unpack_input_boxes_not_current')
            before['input_boxes'] = copy.deepcopy(proposal['boxes'])
        observation = self.measured_state(context, motion_only=True)
        goals = vla_unpack_configuration()['preparation_joints_deg']
        plan = await self.call_algorithm(self.algorithms.plan_dual_vla_motion,
            observation, scene, goals, planning_settings=context['planning_settings'])
        feedback = self.simulation.robot_snapshot()
        paths = {}
        for arm in ('A', 'B'):
            path = np.asarray(plan['paths'][arm], float)
            current = feedback['arms'][arm]['joints_rad']
            if not joint_feedback_matches(current, path[0]):
                raise ValueError('vla_pose_trajectory_start_changed')
            paths[arm] = controller_points(np.vstack((current, path)), plan['dt']).tolist()
        await self.call_algorithm(self.algorithms.validate_dual_observation,
            self.measured_state(context), scene, paths, planning_settings=context['planning_settings'])
        result = await self.execution_stage(context, 'vla_pose_AB', self.motor,
            self.simulation.execute_dual_trajectory, paths, CONTROLLER_DT_S)
        self._require_vla_preparation(context)
        context['vla_pose_execution'] = {'execution': result, 'target_id': self.state['target_id'],
            'input_evidence': binding, 'generation': self.state['generation'],
            'goal_joints_deg': goals, 'before_unpack': before}
        self.state['facts'].update(observation_pose_ready=False, grasp_view_ready=False, observation_map_ready=False,
            observed=False, views_ready=False, scene_ready=False)
        return {'success': True, 'plan': plan, 'execution': result, 'rgbd_remapped': released,
                'goal_joints_deg': goals, 'input_evidence': binding}

    async def _vla_unpack(self, context):
        binding = self._prepared_unpack_input(context)
        if context.get('processing_action'):
            raise ValueError('processing_action_already_dispatched')
        self._require_vla_preparation(context)
        self.check_generation()
        step = self.state.get('current_step')
        if step is not None:
            step.setdefault('effect_commands', []).append('vla_unpack')
        try:
            receipt = await asyncio.to_thread(self.simulation.run_motor, self.motion_epoch,
                self.unpack_effect.execute, None,
                generation=self.state['generation'], target_id=self.state['target_id'], owner_id=self.run_id)
        except Exception as error:
            from ..runtime.diagnostics import exception_details

            terminal = getattr(error, 'vla_receipt', {})
            if terminal:
                error.details = {**exception_details(error), 'vla_receipt': terminal}
                if isinstance(terminal.get('error'), str) and terminal['error']:
                    error.code = terminal['error']
            self.emit('base_vla_failed', '拆包策略未完成，停止任务', {'error': str(error), 'receipt': terminal})
            raise
        self.check_generation()
        receipt.update(**binding, process_id='process-' + str(receipt.get('action_id')), processing_skill='vla_unpack')
        context['processing_action'] = copy.deepcopy(receipt)
        self.spatial_memory.invalidate([self.state['target_id']])
        self.state['facts'].update(vla_pose_ready=False, pink_on_table=False, scene_ready=False,
                                   scene_available=False, observation_map_ready=False)
        self.emit('base_vla_completed', 'VLA 策略已结束，等待拆包验收', receipt)
        return {'success': True, 'receipt': receipt, 'unpack_pending': True}

    def _stopped_unpack(self, context):
        target = self.state['target_id']
        binding = self._prepared_unpack_input(context)
        action = context.get('processing_action') or {}
        preparation = context.get('vla_pose_execution') or {}
        before = preparation.get('before_unpack') or {}
        receipt = action.get('provenance') or {}
        generation = self.state['generation']
        if (not valid_timed_unpack(receipt) or action.get('action_id') != receipt['run_id']
                or action.get('process_id') != 'process-' + str(receipt['run_id'])
                or action.get('target_id') != target or preparation.get('target_id') != target
                or action.get('owner_id') != self.run_id or action.get('generation') != generation
                or action.get('source') != 'tianji_base_vla' or action.get('completed') is not True
                or before.get('session_id') != receipt.get('expected_session_id') or before.get('generation') != generation
                or set(before.get('rgb', {})) != {'1', '2', '3'}
                or not 0 < before.get('time', 0) < receipt['policy_started_mono_us'] / 1e6
                or any(action.get(k) != v for k, v in binding.items())):
            raise ValueError('unpack_requires_bound_timed_receipt')
        return action, binding, before

    async def _verify_unpack(self, context):
        from ..memory.objects import restored_object_record
        from ..runtime.grounding import prepare_grounding

        action, binding, before = self._stopped_unpack(context)
        target, generation = self.state['target_id'], self.state['generation']
        receipt = action['provenance']
        feedback = await asyncio.to_thread(self.simulation.joint_feedback, generation, refresh=True)
        if (not feedback.get('arms_idle') or feedback.get('active_commands') or feedback.get('readiness_errors')
                or feedback.get('session_id') != receipt['expected_session_id']):
            raise DiagnosticError('unpack_stop_feedback_unconfirmed', {'process_id': action['process_id']})
        after_time = max(feedback['time'], receipt['post_stop_sample_mono_us'] / 1e6)
        self.emit('unpack_visual_start', '采集策略结束后的三图，验收拆包效果', {
            'target_id': target, 'action_id': action['action_id'], 'after_time': after_time})
        capture = await self.capture_observation(context, after_time=after_time)
        if (capture.get('generation') != generation or capture['observation_id'] == before.get('observation_id')
                or capture['session_id'] != before['session_id'] or capture['time'] <= after_time
                or any(not before.get(key) or capture.get(key) != before[key]
                       for key in ('bridge_instance_id', 'geometry_revision'))
                or set(capture['views']) != {'1', '2', '3'}
                or any(view.get('capture_time', 0) <= after_time for view in capture['views'].values())):
            raise DiagnosticError('unpack_verification_frame_stale', {'observation_id': capture.get('observation_id')})
        self.record_observation(capture, 'verify_unpack')
        pending = {'input_entity_id': target, 'process_id': action['process_id'], 'generation': generation,
                   'before_unpack': before}
        task = self.task_progress.object_tasks.get(target, self.task_spec)
        final_processing = not task.destination_ref
        survey_source = final_processing and self.task_spec.scope == 'all'
        visual = await prepare_grounding(self, context, capture, scene_only=not survey_source,
                                         next_input=survey_source, unpack_check=pending)
        visual.update(input_entity_id=target, owner_id=self.run_id, process_id=action['process_id'])
        self.emit('unpack_visual_result', 'Responses 拆包视觉验收与产物定位', visual)
        if visual['verdict'] == 'NOT_UNPACKED':
            raise DiagnosticError('unpack_visual_not_completed', visual)
        if visual['verdict'] != 'UNPACKED' or not visual['product_group'] or not visual['boxes']:
            raise DiagnosticError('unpack_visual_unconfirmed', {**visual, 'status': 'unknown'})

        self.check_generation()
        registration = unpack_product_proposal(target, action, visual, owner_id=self.run_id,
            source=restored_object_record(self.object_database.get(target)),
            input_evidence=binding, generation=generation)
        self.object_database.store_capture(capture)
        product = self.object_database.register_product(registration.event_key, registration.attributes)
        self.object_memory.restore(tuple(restored_object_record(self.object_database.get(identifier))
                                        for identifier in (target, product['id'])))
        self.task_progress.register_product(product)
        # Bind the group's existing boxes to the new permanent ID for same-frame pickup geometry.
        answer = context['_responses_assignment']['answer']
        for group in answer['groups']:
            if group['group'] == visual['product_group']:
                group['history'] = product['id']
        self.emit('product_created', '拆包已视觉确认，黑色 CAD 产物已登记', {
            **copy.deepcopy(product['creation_evidence']), 'product_entity': copy.deepcopy(product)})
        for key in ('pending_transfer', 'post_place_capture', 'post_place_verification_input', 'delivery_view'):
            context.pop(key, None)
        # A final return, if requested by the root, can use this same post-action exposure.
        release_area = None
        if final_processing and action.get('table_release_feedback_id'):
            release_area = {'action': action, 'release': context['place_verification']['visual_evidence'],
                            'endpoint': context['release_endpoint_evidence']}
        self.reset_transfer(context)
        context['pending_unpack_product'] = {'id': product['id'], 'input_entity_id': target,
            'process_id': action['process_id'], 'generation': generation, 'associated_frame': capture['observation_id'],
            'request_hash': visual['request_hash']}
        if final_processing:
            context['delivery_view'] = {
                'source': 'post_process', 'process_id': action['process_id'], 'processed_input_id': target,
                'epoch': self.observation_epoch, 'generation': generation, 'session_id': capture['session_id'],
                'feedback_time': after_time, 'next_capture_id': capture['observation_id']}
            if release_area:
                context['unpack_release'] = release_area
        self.state['target_id'] = product['id']
        self.state['facts'].update(grasp_view_ready=False, observation_map_ready=False,
                                   observed=False, scene_available=False, needs_place=not final_processing)
        return {'success': True, 'product_id': product['id'], 'output_entity_id': product['id'],
                'input_entity_id': target, 'process_id': action['process_id'],
                'completion_method': 'responses_visual_verification', 'visual_evidence': visual}
