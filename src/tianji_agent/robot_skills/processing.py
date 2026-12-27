"""Bind a measured input, approach the VLA start and execute one policy."""
import asyncio
import copy

import numpy as np

from ..memory.contracts import ObjectOperation
from ..workcell.unpack import valid_timed_unpack, valid_unpack_input
from ..planning.observation_motion import near_observation_goal
from ..robot.errors import DiagnosticError, exception_details, joint_feedback_matches
from ..workcell.unpack import vla_processing_effect, vla_unpack_configuration


class ProcessingSkills:
    def _verified_processing_release(self, context):
        target = self.state['target_id']
        verification = context.get('place_verification', {})
        release = verification.get('visual_evidence', {})
        pending = context.get('pending_transfer')
        if pending is None:
            from ..robot.transfer_receipts import release_execution_evidence_id
            if (not release_execution_evidence_id(release) or
                    context.get('release_execution_evidence', {}).get('owner_id') != self.run_id):
                raise ValueError('unpack_requires_verified_table_release_and_empty_hands')
            pending = {'target_id': release.get('target_id'),
                       'destination_id': release.get('destination_id'), 'verified': True}
        work_area_id = self.task_progress.object_tasks.get(target, self.task_spec).work_area_ref
        if (context.get('holding') or verification.get('success') is not True
                or verification.get('placement_outcome') != 'visually_confirmed'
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
        entity = self.memory.objects.entities().get(target, {})
        if (context.get('holding') or 'vla_unpack' not in spec.processing
                or entity.get('color') != vla_processing_effect()['input']['color']):
            raise ValueError('unpack_requires_selected_input_and_empty_hands')
        if spec.work_area_ref:
            release = self._verified_processing_release(context)
            review = self.task_progress.records[target].get('placement_review') or {}
            proof = review.get('observed_input') or {}
            if (review.get('status') != 'yes' or review.get('release_feedback_id') != release['release_feedback_id']
                    or review.get('observation_id') != observation_id or review.get('request_hash') != proof.get('request_hash')):
                raise ValueError('unpack_requires_current_table_evidence')
            return {'table_release_feedback_id': release['release_feedback_id'], 'observed_input': copy.deepcopy(proof)}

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

    def _prepared_unpack_input(self, context):
        preparation = context.get('vla_pose_execution') or {}
        before = preparation.get('before_unpack') or {}
        binding = self._unpack_input(context, before.get('observation_id'))
        recorded = preparation.get('input_evidence') or {}
        target, generation = self.state['target_id'], self.state['generation']
        if (preparation.get('target_id') != target or preparation.get('generation') != generation
                or recorded != binding or not valid_unpack_input(binding, target, generation, before.get('observation_id'))):
            raise ValueError('unpack_requires_completed_vla_pose')
        return binding

    def _require_vla_preparation(self, session_id, feedback=None):
        config = vla_unpack_configuration()
        if feedback is None:
            feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
        if (feedback.get('generation') != self.state['generation'] or feedback.get('session_id') != session_id
                or feedback.get('arms_idle') is not True or feedback.get('active_commands') is None
                or feedback['active_commands'] or feedback.get('enable_state') != {'A': 0, 'B': 0}):
            raise ValueError('vla_preparation_disable_unconfirmed')
        for arm in ('A', 'B'):
            actual = feedback.get('arms', {}).get(arm, {}).get('joints_rad')
            if not joint_feedback_matches(actual, np.deg2rad(config['preparation_joints_deg'][arm])):
                raise ValueError('vla_preparation_pose_changed:' + arm)
        return {**{key: copy.deepcopy(feedback[key]) for key in
                   ('time', 'session_id', 'generation', 'arms_idle', 'active_commands', 'enable_state')},
                'joints_rad': {arm: list(feedback['arms'][arm]['joints_rad']) for arm in ('A', 'B')}}

    def unpack_approach(self, context):
        """Route only the sensing and map work needed before approaching the VLA start."""
        staged = context['latest_capture']
        binding = self._unpack_input(context, staged['observation_id'])
        released = 'table_release_feedback_id' in binding
        goals = vla_unpack_configuration()['preparation_joints_deg']
        feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
        at_start = near_observation_goal(feedback, {arm: np.deg2rad(goals[arm]) for arm in ('A', 'B')})
        choice = 'prepare'
        if not at_start:
            if released:
                choice = 'survey'
            elif not self.memory.collision.instance_scene_ready(context['observation']):
                choice = 'map'
        return choice, {'source': 'robot_feedback', 'feedback_time': feedback['time'], 'at_start': at_start,
                        'target_id': self.state['target_id'], 'observation_id': staged['observation_id'],
                        'input_mode': 'released' if released else 'observed'}

    async def _prepare_unpack(self, context, input_mode):
        staged = context['latest_capture']
        binding = self._unpack_input(context, staged['observation_id'])
        released = 'table_release_feedback_id' in binding
        if input_mode != ('released' if released else 'observed'):
            raise ValueError('unpack_input_mode_mismatch')
        if released:
            if (not self._delivery_view_ready(context)
                    or context['delivery_view'].get('next_capture_id') != staged['observation_id']
                    or self._scene_capture_rejection(context, staged)):
                raise DiagnosticError('unpack_reference_frame_incomplete', {'observation_id': staged['observation_id']})
        else:
            frame = binding['observed_input']['observation_id']
            if (context['observation'].get('return_motion') or context['observation'].get('observation_id') != frame
                    or staged.get('observation_id') != frame or staged.get('generation') != self.state['generation']):
                raise ValueError('unpack_requires_current_input_observation')
            self.require_grasp_view(context, staged)
        if set(staged['views']) != {'1', '2', '3'} or any(v.get('rgb') is None for v in staged['views'].values()):
            raise DiagnosticError('unpack_reference_frame_incomplete', {'observation_id': staged['observation_id']})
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
        if released:
            before['input_boxes'] = copy.deepcopy(self.task_progress.records[self.state['target_id']]['placement_review']['boxes'])
        else:
            entity = context['observation']['scene_entities'][self.state['target_id']]
            proposal = entity.get('current_identity_proposal') or {}
            if (proposal.get('observation_id') != before['observation_id']
                    or proposal.get('generation') != before['generation'] or not proposal.get('boxes')):
                raise ValueError('unpack_input_boxes_not_current')
            before['input_boxes'] = copy.deepcopy(proposal['boxes'])
        goals = vla_unpack_configuration()['preparation_joints_deg']
        targets = {arm: np.deg2rad(goals[arm]) for arm in ('A', 'B')}
        feedback = self.simulation.joint_feedback(self.state['generation'], refresh=True)
        at_start = near_observation_goal(feedback, targets)
        if at_start:
            plans, moves = {}, {'already_at_vla_start': True, 'feedback_time': feedback['time']}
        else:
            plans, moves = await self._move_to_vla_start(context, targets, released=released)
        moves['measured_start'] = self._require_vla_preparation(before['session_id'], feedback if at_start else None)
        for key in ('pending_transfer', 'post_place_capture', 'post_place_verification_input', 'delivery_view'):
            context.pop(key, None)
        context['vla_pose_execution'] = {'execution': moves, 'target_id': self.state['target_id'],
            'input_evidence': binding, 'generation': self.state['generation'],
            'goal_joints_deg': goals, 'before_unpack': before}
        self.memory.collision.invalidate()
        self.state['facts'].update(observation_pose_ready=False, grasp_view_ready=False, observation_map_ready=False,
            observed=False, views_ready=False, scene_ready=False, scene_available=False)
        return {'success': True, 'plan': plans, 'execution': moves,
                'goal_joints_deg': goals, 'input_evidence': binding}

    async def _move_to_vla_start(self, context, targets, *, released):
        from .return_pose import prepare_empty_hand_motion_scene

        scene = self.memory.collision.scene
        if released:
            prepare_empty_hand_motion_scene(context,
                collision=self.memory.collision.collision_snapshot(context['observation']))
            scene['return_after_place'] = True
        elif not self.memory.collision.instance_scene_ready(context['observation']):
            raise ValueError('unpack_requires_current_input_map')
        proof = self._unpack_input(context, context['latest_capture']['observation_id'])['observed_input']
        if scene.get('observation_id') != proof['observation_id'] or scene.get('request_hash') != proof['request_hash']:
            raise ValueError('unpack_requires_current_input_map')
        await self.verify_scene(context)
        observation = self.measured_state(context, motion_only=True)
        plan = await self.call_algorithm(self.algorithms.plan_dual_observation_motion,
            observation, scene, targets, planning_settings=context['planning_settings'])
        if any(not joint_feedback_matches(plan['paths'][arm][-1], target) for arm, target in targets.items()):
            raise ValueError('vla_pose_trajectory_goal_mismatch')
        execution = await self.dispatch_observation_path(context, scene, plan, 'vla_pose_AB', goals=targets)
        return {'AB': plan}, {'AB': execution}

    async def _vla_unpack(self, context):
        binding = self._prepared_unpack_input(context)
        if context.get('processing_action'):
            raise ValueError('processing_action_already_dispatched')
        self._require_vla_preparation(context['vla_pose_execution']['before_unpack']['session_id'])
        self.check_generation()
        step = self.state.get('current_step')
        if step is not None:
            step.setdefault('effect_commands', []).append('vla_unpack')
        try:
            receipt = await asyncio.to_thread(self.simulation.run_motor, self.motion_epoch,
                self.unpack_effect.execute, None,
                generation=self.state['generation'], target_id=self.state['target_id'], owner_id=self.run_id)
        except Exception as error:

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
        self.memory.record_operation(ObjectOperation(entity_id=receipt['target_id'],
            event_key=receipt['process_id'] + ':stopped', kind='processing_stopped',
            evidence={key: receipt[key] for key in ('process_id', 'target_id', 'action_id', 'generation')}))
        self.state['facts'].update(vla_pose_ready=False, pink_on_table=False, scene_ready=False,
                                   scene_available=False, observation_map_ready=False)
        # Finish the policy handoff before the return router checks the measured pose.
        self._stopped_unpack(context)
        await asyncio.to_thread(self.simulation.release_vla)
        self.check_generation()
        self.emit('base_vla_completed', 'VLA 已停机，待回观测位后验收拆包', receipt)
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
