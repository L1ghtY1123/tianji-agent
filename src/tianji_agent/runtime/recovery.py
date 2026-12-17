"""Bounded algorithm recovery calls in the current graph, run and object ledger."""
from copy import deepcopy

from ..task_graph.outcomes import GraphSkillResult
from ..robot_skills.transfer_receipts import placement_review_matches, valid_release_receipt
from .placement import previous_pose_rejections
from .recovery_view import prepare_recovery_view
from .diagnostics import DiagnosticError, skill_error_result
from .observation_failures import observation_gap
from .execution_state import bind_failure_context, result_status


OBSERVATION_SKILLS = {
    'observe_scene', 'ground_task', 'select_target', 'check_remaining_inputs', 'identify_target',
    'identify_destination', 'global_map', 'perceive_placement_zone', 'choose_arm', 'generate_grasps',
    'filter_grasp_poses', 'plan_grasp', 'verify_task_completion', 'verify_placement',
}
TRAJECTORY_FAILURES = {
    'CUROBOV2FAST_TRAJOPT_FAILED', 'CUROBOV2FAST_PLANNING_FAILED', 'CUROBOV2FAST_NO_VALID_TRAJECTORY',
}
GRASP_PLANNING = TRAJECTORY_FAILURES | {
    'planning_no_valid_candidate', 'no_collision_free_source_ik', 'grasp_candidate_preconditions_rejected',
    'planning_start_changed', 'planning_stale_evaluation',
    'CUROBOV2FAST_GRASP_FAILED',
}
PLACE_PLANNING = TRAJECTORY_FAILURES | {
    'placement_region_semantics_unknown', 'placement_no_object_pose',
    'place_no_valid_candidate', 'placement_no_candidate', 'place_goal_workspace_rejected',
    'place_tcp_axis_limit', 'planning_joint_limit_exceeded', 'CUROBOV2FAST_PLACE_FAILED',
}
PLACEMENT_CHECKS = {'verify_placement', 'prepare_unpack'}


class RecoveryFailed(Exception):
    def __init__(self, outcome):
        super().__init__(outcome.evidence.get('reason'))
        self.outcome = outcome


def failure_kind(name, result):
    if result.status not in {'unknown', 'failure'} or result.evidence.get('failure_source') == 'tianji_base':
        return None
    code = str(result.evidence.get('error_code') or result.evidence.get('reason') or '').partition(':')[0]
    if code == 'gripper_grasp_empty' and name == 'verify_grasp':
        return 'empty_grasp'
    if name == 'filter_grasp_poses' and code in {
            'no_grasp_within_tcp_axis_limits', 'no_tianji_contact_candidate', 'no_clear_open_grasp_endpoint'}:
        return 'planning'
    if name == 'plan_grasp' and code in GRASP_PLANNING:
        return 'planning'
    if name == 'plan_place' and code in PLACE_PLANNING:
        return 'place_planning'
    if (name, code) in {('verify_placement', 'placement_contradicted'),
                         ('prepare_unpack', 'unpack_input_not_on_table')}:
        return 'placement'
    if (name, code) in {('verify_placement', 'placement_unobservable'),
                         ('prepare_unpack', 'unpack_input_unobservable'),
                         ('verify_unpack', 'unpack_visual_unconfirmed')}:
        return 'observation'
    if name in OBSERVATION_SKILLS and observation_gap(result.evidence):
        return 'observation'
    return None


class TransferRecovery:
    def __init__(self, controller, context):
        self.controller = controller
        self.context = context
        self.stack = []
        self.spent = set()
        self.regrasped = set()
        self.destination_args = {}
        self.arm_args = {}
        self.view_after_time = None

    async def raw(self, name, args):
        node = self.controller.state['active_policy_node']
        trigger = {'source': 'graph', 'subgraph_id': node['subgraph_id'], 'node_id': node['node_id']}
        if self.stack:
            fault = self.stack[-1]
            trigger.update(source='recovery', kind=fault['kind'], fault_invocation_id=fault['fault_invocation_id'])
        result = await self.controller._invoke_policy_skill(name, args, self.context, trigger=trigger)
        if result.status == 'success':
            target = self.controller.state.get('target_id')
            if name == 'observe_scene' and self.context.get('recovery_observation', {}).get('target_id'):
                expected = self.context['recovery_observation']['target_id']
                proof = self.context.get('recovery_identity') or {}
                capture = self.context['latest_capture']
                if (proof.get('target_id') != expected or proof.get('confirmed') is not True
                        or proof.get('observation_id') != capture['observation_id']
                        or proof.get('generation') != capture['generation']):
                    return GraphSkillResult(status='unknown', evidence={'skill': name, 'target_id': expected,
                        'reason': 'recovery_target_not_identified', 'error_code': 'recovery_target_not_identified',
                        'observation_id': capture['observation_id'], 'details': proof})
            if name == 'identify_destination':
                self.destination_args[target] = deepcopy(args)
            elif name == 'choose_arm':
                self.arm_args[target] = deepcopy(args)
        return result

    async def invoke(self, name, args):
        self.spent.clear()
        return await self.call(name, args)

    async def needed(self, name, args=None):
        result = await self.call(name, args or {})
        if result.status != 'success':
            raise RecoveryFailed(result)
        return result

    async def call(self, name, args):
        return await self.handle(name, args, await self.raw(name, args))

    async def handle(self, name, args, result):
        kind = failure_kind(name, result)
        # A failed motion map supplies no safe return path. A task-identity survey cannot repair it.
        if name == 'observe_scene' and args.get('analysis_scope') == 'return_motion':
            return result
        c = self.controller
        if not kind or c.state.get('partial_execution_failure'):
            return result
        target = args.get('target_id') or c.state.get('target_id') or self.context.get('recovery_pickup_id')
        key = (kind, name) if kind == 'planning' else (kind,)
        after_release = name in PLACEMENT_CHECKS
        if kind == 'observation' and after_release:
            key = (kind, (self.context.get('release_receipt') or {}).get('release_feedback_id'))
        if key in self.spent:
            return result
        retry_pickup = kind in {'empty_grasp', 'place_planning', 'placement'}
        if retry_pickup and not self.can_reacquire(target, after_release=after_release):
            return result
        self.spent.add(key)
        step = c.state.get('current_step') or {}
        frame = {'kind': kind, 'skill': name, 'target_id': target, 'reason': result.evidence.get('reason'),
                 'fault_invocation_id': step.get('invocation_id'),
                 'parent_fault_invocation_id': self.stack[-1]['fault_invocation_id'] if self.stack else None,
                 'parent': self.stack[-1]['kind'] if self.stack else None, 'depth': len(self.stack) + 1}
        if after_release:
            review = c.task_progress.records.get(target, {}).get('placement_review') or {}
            frame.update({key: review[key] for key in ('observation_id', 'destination_id', 'release_feedback_id')
                          if key in review})
        if kind == 'observation':
            frame['observation_gap'] = observation_gap(result.evidence)
        if kind == 'place_planning':
            rejected = previous_pose_rejections(self.context, result.evidence)
            if rejected:
                frame['previous_rejections'] = rejected
        self.stack.append(frame)
        c.emit('recovery_enter', '进入失败恢复', frame)
        try:
            c.check_generation()
            await c.close_transfer_motion()
            if kind in {'empty_grasp', 'placement'}:
                await self.clear_pickup(target, detach=True)
            holding = self.context.get('holding') or c.holding_state
            if kind == 'place_planning' and not (holding and holding.get('verified') and holding.get('attached')):
                raise RecoveryFailed(result)
            prepared = await prepare_recovery_view(c, self.context, target_id=target, reason=frame['reason'],
                                                   holding=holding, require_pose=kind == 'observation')
            if (prepared.get('status') != 'success' or prepared.get('gripper_open_verified') is not True
                    or prepared.get('target_id') != target or prepared.get('after_time') is None):
                raise DiagnosticError('recovery_view_unconfirmed', {'target_id': target})
            self.view_after_time = prepared['after_time']
            title = {'current': '当前位置重新观测', 'arm_clearance': '阻挡臂已让位，重新测量抓取场景'}.get(
                prepared.get('viewpoint'), '到达观测位并核实夹爪已张开')
            c.emit('recovery_view_ready', title, prepared)
            if prepared['released_held']:
                await self.clear_pickup(target, detach=False)
            if retry_pickup:
                recovered = await self.reacquire(name, args, target)
            elif kind == 'planning':
                recovered = await self.plan_again(name, target)
            else:
                recovered = await self.observe_again(name, args, target, result)
        except RecoveryFailed as failure:
            recovered = failure.outcome
        except Exception as error:
            payload = bind_failure_context(skill_error_result(error, c.state, args), skill=name, arguments=args, state=c.state)
            recovered = GraphSkillResult(status=result_status(payload), evidence={k: v for k, v in payload.items()
                if k in {'skill', 'reason', 'error_code', 'failure_source', 'target_id', 'details'}})
        finally:
            self.stack.pop()
        if recovered.status in {'success', 'empty'} and not recovered.confirmed_for(name):
            recovered = GraphSkillResult(status='unknown', evidence={'skill': name,
                'reason': 'recovery_completion_unconfirmed', 'details': recovered.evidence})
        c.emit('recovery_return', '恢复返回调用点',
               {**frame, 'status': recovered.status, 'return_to': self.stack[-1]['kind'] if self.stack else 'graph',
                'outcome_reason': recovered.evidence.get('reason'), 'completion': recovered.evidence.get('completion')})
        return recovered

    async def survey(self, target, reason, *, census=False, scope='scene', capture_mode='fresh'):
        old = self.context.get('recovery_observation')
        self.context['recovery_observation'] = {'target_id': target, 'reason': reason, 'census': census, 'after_time': self.view_after_time}
        try:
            return await self.needed('observe_scene', {'capture_mode': capture_mode, 'analysis_scope': scope})
        finally:
            if old is None:
                self.context.pop('recovery_observation', None)
            else:
                self.context['recovery_observation'] = old

    async def observe_again(self, name, args, target, failure):
        c, ctx = self.controller, self.context
        if name == 'verify_unpack':
            # The policy already ran. Only the visual verdict may be repeated.
            return await self.raw(name, args)
        if name in PLACEMENT_CHECKS:
            # A fresh view can establish a contradiction. A second unknown exhausts this release's budget.
            return await self.call(name, args)
        if name == 'verify_task_completion':
            returned = ctx.get('delivery_view')
            if returned and c.task_spec.scope == 'all':
                returned.pop('source_presence', None)
                returned.pop('next_capture_id', None)
                returned['feedback_time'] = max(returned['feedback_time'], self.view_after_time)
                census = await self.call('check_remaining_inputs', {})
                if census.status not in {'success', 'empty'}:
                    return census
            else:
                await self.survey(None, failure.evidence['reason'])
            return await self.raw(name, args)
        retry_next_view = name == 'observe_scene' and args.get('analysis_scope') == 'next_input'
        if (name in {'check_remaining_inputs', 'select_target'} or retry_next_view) and ctx.get('delivery_view'):
            returned = ctx['delivery_view']
            returned.pop('source_presence', None)
            returned.pop('next_capture_id', None)
            returned['feedback_time'] = max(returned['feedback_time'],self.view_after_time)
            if name == 'check_remaining_inputs':
                return await self.raw(name, args)
            # The census skill owns its fresh exposure; the survey consumes that same triplet.
            census = await self.call('check_remaining_inputs', {})
            if census.status == 'empty':
                # A changed census cannot satisfy the outstanding request for a measured next input.
                return GraphSkillResult(status='unknown', evidence={'skill': name,
                    'reason': 'source_inventory_changed', 'error_code': 'source_inventory_changed',
                    'details': {'original_failure': failure.evidence, 'new_census': census.payload()}})
            if census.status != 'success':
                return census
            overview = await self.needed('observe_scene', {'capture_mode': 'reuse_current', 'analysis_scope': 'next_input'})
            if retry_next_view:
                return overview
            await self.needed('global_map', {'exclusion_state': 'observation'})
            return await self.call(name, args)
        if name == 'ground_task':
            ctx['recovery_observation'] = {'reason': failure.evidence['reason'], 'census': True, 'after_time': self.view_after_time}
            try:
                return await self.raw(name, args)
            finally:
                ctx.pop('recovery_observation', None)
        original = ctx.get('recovery_observation', {})
        needs_identity = name not in {'observe_scene', 'select_target'} and args.get('exclusion_state') != 'observation'
        bound = original.get('target_id') or (target if needs_identity else None)
        result = await self.survey(bound, failure.evidence['reason'], census=name == 'select_target')
        if name == 'observe_scene':
            # After selection the transfer entry normally reuses its already mapped frame.
            # A fresh recovery exposure replaces it; identify_target consumes that same global map.
            if c.task_progress.completed_input_ids() and ctx.get('delivery_view'):
                frame = ctx['observation']['observation_id']
                if c.spatial_memory.refresh_required or c.spatial_memory.scene.get('global_observation_id') != frame:
                    await self.needed('global_map', {'exclusion_state': 'observation'})
            return result
        task = c.active_object_task or c.task_spec
        if name == 'select_target' or (name == 'identify_target' and (
                c.task_progress.completed_input_ids() or (task and 'vla_unpack' in task.processing and not task.work_area_ref))):
            await self.needed('global_map', {'exclusion_state': 'observation'})
        if name in {'perceive_placement_zone', 'choose_arm', 'generate_grasps', 'filter_grasp_poses', 'plan_grasp'}:
            return await self.grasp_inputs(target, until=name, surveyed=True, failed_args=args)
        return await self.call(name, args)

    async def plan_again(self, name, target):
        return await self.grasp_inputs(target, until=name)

    async def grasp_inputs(self, target, *, until, surveyed=False, failed_args=None, capture_mode='fresh'):
        c, ctx = self.controller, self.context
        destination = self.destination_args.get(target)
        if not target or not destination or target != c.task_progress.current_id:
            raise DiagnosticError('recovery_binding_unavailable', {'target_id': target})
        relocated = ctx.get('recovery_pickup_id')
        identity = ctx.get('recovery_identity') if surveyed and relocated else None
        current_grasp_view = c.state['facts'].get('grasp_view_ready')
        rejected = self.stack[-1].get('previous_rejections')
        c.reset_transfer(ctx)
        c.state['target_id'] = target
        # Rebuild the destination from its original arguments after identifying the source.
        if surveyed and current_grasp_view:
            c.require_grasp_view(ctx)
            c.state['facts']['grasp_view_ready'] = True
        if relocated:
            ctx['recovery_pickup_id'] = relocated
            if identity:
                ctx['recovery_identity'] = identity
        # The previous item's view was already consumed. Its permanent delivery receipt stays in the ledger.
        for key in ('pending_transfer', 'delivery_view', 'post_place_capture', 'post_place_verification_input'):
            ctx.pop(key, None)
        c.state['facts']['transfer_pending'] = False
        if not surveyed:
            await self.survey(target, self.stack[-1]['reason'], capture_mode=capture_mode)
        for name, args in (
            ('identify_target', {'target_id': target}), ('identify_destination', destination),
            ('global_map', {'exclusion_state': 'selected'}), ('perceive_placement_zone', {}),
            ('choose_arm', self.arm_args.get(target, {})), ('generate_grasps', {}),
            ('filter_grasp_poses', {}), ('plan_grasp', {}),
        ):
            if name == 'perceive_placement_zone' and rejected:
                ctx['previous_rejections'] = rejected
            result = await self.needed(name, failed_args if name == until and failed_args is not None else args)
            if name == until:
                return result
        raise ValueError('unknown_grasp_preparation_checkpoint')

    async def pickup_and_verify(self, target):
        await self.needed('execute_grasp')
        verified = await self.needed('verify_grasp')
        held = self.context.get('holding') or {}
        if not held.get('verified') or not held.get('attached') or held.get('instance_id') != target:
            raise DiagnosticError('recovery_attachment_unconfirmed', {'target_id': target})
        return verified

    def can_reacquire(self, target, *, after_release):
        c, ctx = self.controller, self.context
        record = c.task_progress.records.get(target, {})
        if (not record or target != c.task_progress.current_id or target in c.task_progress.completed_ids
                or record.get('status') in {'completed', 'consumed'} or target in self.regrasped
                or target not in self.destination_args):
            return False
        if not after_release:
            return not ctx.get('release_opening_feedback')
        if ctx.get('holding') or c.holding_state:
            return False
        receipt = ctx.get('release_receipt') or {}
        review = record.get('placement_review') or {}
        return (valid_release_receipt(receipt, target, c.state['destination_id'], record.get('release_feedback_id'))
                and placement_review_matches(review, receipt, status='no')
                and all(c.state.get(k) == receipt[k] for k in ('target_id', 'arm', 'generation'))
                and (ctx.get('release_binding') or {}).get('binding_id') == receipt['binding_id']
                and (ctx.get('release_opening_feedback') or {}).get('event_id') == receipt['observation_id']
                and (ctx.get('latest_capture') or {}).get('observation_id') == review['observation_id'])

    async def clear_pickup(self,target,*,detach):
        c,ctx=self.controller,self.context
        holding = ctx.get('holding') or c.holding_state or {}
        if detach and holding.get('attached'):
            detached = await c.call_algorithm(c.algorithms.detach_carrying)
            if detached.get('attached') is not False or detached.get('ok') is not True:
                raise DiagnosticError('recovery_detach_unconfirmed', {'target_id': target})
        c.spatial_memory.invalidate([target])
        c.holding_state = None
        ctx.pop('holding', None)
        for key in ('plan', 'place_plan', 'grasp_execution', 'release_execution_evidence', 'place_plan_binding'):
            ctx.pop(key, None)
        c.state['facts'].update(grasp_verified=False, grasp_held=False, attached=False, lifted=False, grasp_completed=False,
                                scene_ready=False, scene_available=False, grasp_plan_ready=False, place_plan_ready=False)

    async def reacquire(self, name, args, target):
        c, ctx = self.controller, self.context
        destination = c.state['destination_id']
        self.regrasped.add(target)
        c.task_progress.records[target].pop('execution_arm', None)
        # Reset the old attempt before the survey so its same-ID proof survives through source checks.
        ctx['recovery_pickup_id'] = target
        await self.grasp_inputs(target, until='plan_grasp')
        if c.state['destination_id'] != destination:
            raise DiagnosticError('recovery_binding_unavailable', {'target_id': target, 'destination_id': destination})
        verified = await self.pickup_and_verify(target)
        if name == 'plan_place':
            return await self.call(name, args)
        if name == 'verify_grasp':
            return verified
        # The transfer subgraph has returned. Produce a new opening before retrying its consumer.
        await self.needed('plan_place')
        await self.needed('execute_place')
        await self.needed('verify_release', {'release_mode': self.destination_args[target]['release_mode']})
        return await self.call(name, args)
