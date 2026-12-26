"""Bounded algorithm recovery calls in the current graph, run and object ledger."""
from copy import deepcopy

from ..task_graph.graph import RECOVERY_TRIGGERS
from ..task_graph.outcomes import GraphSkillResult
from ..robot_skills.transfer_receipts import task1_endpoint
from ..robot.transfer_receipts import placement_review_matches, valid_release_receipt
from ..planning.place import OBJECT_POLICY
from .recovery_view import prepare_recovery_view
from ..robot.errors import DiagnosticError
from .diagnostics import skill_error_result
from .observation_failures import observation_gap
from .execution_state import bind_failure_context, result_status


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
            'no_grasp_within_tcp_axis_limits', 'no_tianji_contact_candidate',
            'planning_stale_evaluation'}:
        return 'planning'
    if name == 'plan_grasp' and code in GRASP_PLANNING:
        return 'planning'
    if name == 'plan_place' and code in PLACE_PLANNING:
        return 'place_planning'
    if name == 'verify_placement' and code == 'placement_contradicted':
        return 'placement'
    if name in RECOVERY_TRIGGERS['observation'] and observation_gap(result.evidence):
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
        if result.status in {'success', 'empty'} and not result.confirmed_for(self.controller.registry.contracts[name]):
            return GraphSkillResult(status='unknown', evidence={'skill': name,
                'reason': 'recovery_completion_unconfirmed' if self.stack else 'node_effect_unconfirmed',
                'details': result.evidence})
        if result.status == 'success':
            target = self.controller.state.get('target_id')
            if (name == 'observe_scene' and args.get('analysis_scope') != 'return_motion'
                    and self.context.get('recovery_observation', {}).get('target_id')):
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
        if ((name == 'observe_scene' and args.get('analysis_scope') == 'return_motion')
                or (name == 'update_scene' and (self.context.get('observation') or {}).get('return_motion') is not None)):
            # Do not recursively repeat the survey that is already preparing a safe return.
            return result
        kind = failure_kind(name, result)
        if not kind:
            return result
        c, ctx = self.controller, self.context
        node = c.state['active_policy_node']
        root_node = node['root_node_id']
        step = c.state.get('current_step') or {}
        target = args.get('target_id') or c.state.get('target_id') or ctx.get('recovery_pickup_id')
        after_release = name == 'verify_placement'
        key = (kind, name) if kind == 'planning' else (kind,)
        if kind == 'observation' and after_release:
            key = (kind, ctx['release_receipt']['release_feedback_id'])
        elif kind == 'observation' and name == 'verify_unpack':
            key = (kind, ctx['processing_action']['process_id'])
        # A nested recovery still belongs to the same authorized root call and attempt.
        checks = {
            'authorized': any(r.kind == kind and root_node in r.sources for r in c.policy_graph.recovery_routes),
            'fault_bound': bool(step.get('invocation_id')),
            'execution_known': not c.state.get('partial_execution_failure'),
            'process_clear': not c.state['facts'].get('unpack_pending') or name == 'verify_unpack',
            'budget_available': key not in self.spent,
        }
        if kind == 'place_planning':
            holding = ctx.get('holding') or {}
            checks['ordinary_placement'] = (ctx.get('placement_zone') or {}).get('policy') == OBJECT_POLICY
            scene = c.memory.collision.motion_binding
            checks['holding_scene_current'] = bool(not c.memory.collision.refresh_required and scene.get('scene_token')
                and scene.get('generation') == c.state['generation'] and scene.get('target_id') == target
                and holding.get('scene_token') == scene['scene_token'])
            checks['verified_attachment'] = bool(holding.get('verified') and holding.get('attached')
                                                 and holding.get('instance_id') == target)
        elif kind != 'empty_grasp':
            checks['empty_hands'] = not (ctx.get('holding') or c.holding_state)
        if kind in {'empty_grasp', 'placement'}:
            checks['same_item_retry_available'] = bool(self.can_reacquire(target, after_release=after_release))
        resample = False
        if kind == 'planning':
            checks['transfer_bound'] = bool(target and target == c.task_progress.current_id
                                            and target in self.destination_args)
            pool = ctx.get('generated_grasps') or {}
            limit = c.grasp_sampling_limit(ctx)
            code = result.evidence.get('error_code') or result.evidence.get('reason')
            if limit > 1 and code not in {'planning_start_changed', 'planning_stale_evaluation'}:
                # An incomplete planner response never proves exhaustion. Only the planning skill
                # publishes this outcome after checking every candidate against the frozen input.
                search = (result.evidence.get('details') or {}).get('grasp_search') or {}
                rounds = search.get('rounds') or []
                checks['pool_exhausted'] = name == 'filter_grasp_poses' or bool(
                    rounds and rounds[-1].get('outcome') in {'determinate_planner_failure', 'no_eligible_source_ik'})
                checks['budget_available'] = checks['budget_available'] and pool['sampling_round'] < limit
                resample = True
        contract = c.registry.contracts[name]
        expected = [effect for effect in contract.expected_effects if effect not in contract.verify_by]
        frame = {'kind': kind, 'root_node_id': root_node, 'skill': name, 'target_id': target,
                 'reason': result.evidence.get('reason') or result.evidence.get('error_code'),
                 'preconditions': checks, 'expected_effects': expected,
                 'fault_invocation_id': step.get('invocation_id'),
                 'parent_fault_invocation_id': self.stack[-1]['fault_invocation_id'] if self.stack else None,
                 'parent': self.stack[-1]['kind'] if self.stack else None, 'depth': len(self.stack) + 1}
        if not all(checks.values()):
            c.emit('recovery_blocked', '恢复前提未满足', {**frame, 'unmet': [k for k, v in checks.items() if not v]})
            if not checks['budget_available'] and kind == 'observation' and name in {'verify_placement', 'verify_unpack'}:
                return GraphSkillResult(status='failure', evidence={'skill': name,
                    'reason': 'observation_recovery_exhausted', 'details': result.evidence})
            return result
        self.spent.add(key)
        if after_release:
            review = c.task_progress.records.get(target, {}).get('placement_review') or {}
            frame.update({key: review[key] for key in ('observation_id', 'destination_id', 'release_feedback_id')
                          if key in review})
        if kind == 'observation':
            frame['observation_gap'] = observation_gap(result.evidence)
            if name == 'update_scene':
                frame['observation_purpose'] = ctx.get('observation_purpose')
        self.stack.append(frame)
        c.emit('recovery_enter', '进入失败恢复', frame)
        try:
            c.check_generation()
            if kind == 'place_planning':
                # Preserve the verified grasp, collision map and motion scope. Never retry the retry.
                self.context['placement_retry'] = result.evidence
                try:
                    recovered = await self.raw(name, args)
                finally:
                    self.context.pop('placement_retry', None)
            elif kind == 'observation' and name in {'verify_unpack', 'verify_placement'}:
                await c.close_transfer_motion()
                prepared = await prepare_recovery_view(self, target_id=target, reason=frame['reason'], require_pose=True)
                c.emit('recovery_view_ready', '在观测位重新采集三图，仅重验本次动作', prepared)
                recovered = await self.call(name, args)
            else:
                recovered = await self.recover_empty_hand(kind, name, args, target, result, frame['reason'], resample)
        except RecoveryFailed as failure:
            recovered = failure.outcome
        except Exception as error:
            payload = bind_failure_context(skill_error_result(error, c.state, args), skill=name, arguments=args, state=c.state)
            recovered = GraphSkillResult(status=result_status(payload), evidence={k: v for k, v in payload.items()
                if k in {'skill', 'reason', 'error_code', 'failure_source', 'target_id', 'details'}})
        finally:
            self.stack.pop()
        if recovered.status in {'success', 'empty'} and not recovered.confirmed_for(contract):
            recovered = GraphSkillResult(status='unknown', evidence={'skill': name,
                'reason': 'recovery_completion_unconfirmed', 'details': recovered.evidence})
        c.emit('recovery_return', '恢复返回调用点',
               {**frame, 'status': recovered.status, 'return_to': self.stack[-1]['kind'] if self.stack else 'graph',
                'outcome_reason': recovered.evidence.get('reason'), 'completion': recovered.evidence.get('completion')})
        return recovered

    async def recover_empty_hand(self, kind, name, args, target, result, reason, resample):
        c = self.controller
        await c.close_transfer_motion()
        retry_pickup = kind in {'empty_grasp', 'placement'}
        if retry_pickup:
            await self.clear_pickup(target)
        prepared = await prepare_recovery_view(self, target_id=target, reason=reason,
                                               require_pose=kind == 'observation' or
                                               (c.state.get('active_policy_node') or {}).get('template_id') == 'task1')
        if (prepared.get('status') != 'success' or prepared.get('gripper_open_verified') is not True
                or prepared.get('target_id') != target or prepared.get('after_time') is None):
            raise DiagnosticError('recovery_view_unconfirmed', {'target_id': target})
        self.view_after_time = prepared['after_time']
        if resample and prepared.get('viewpoint') == 'current' and self.can_reuse_grasp_inputs(target):
            c.emit('recovery_view_ready', '复用抓前测量和碰撞图，重新采样抓姿',
                   {**prepared, 'observation_id': self.context['observation']['observation_id']})
            await self.needed('generate_grasps')
            filtered = await self.needed('filter_grasp_poses')
            return filtered if name == 'filter_grasp_poses' else await self.needed('plan_grasp')
        title = {'current': '当前位置重新观测', 'arm_clearance': '阻挡臂已让位，重新测量抓取场景'}.get(
            prepared.get('viewpoint'), '到达观测位并核实夹爪已张开')
        c.emit('recovery_view_ready', title, prepared)
        if retry_pickup:
            return await self.reacquire(name, args, target)
        if kind == 'planning':
            return await self.grasp_inputs(target, until=name)
        return await self.observe_again(name, args, target, result)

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
                if returned:
                    returned['next_capture_id'] = ctx['latest_capture']['observation_id']
            return await self.raw(name, args)
        retry_next_view = name == 'observe_scene' and args.get('analysis_scope') == 'next_input'
        retry_next_update = (name == 'update_scene' and not args.get('bind_target')
                             and self.stack[-1].get('observation_purpose') == 'next_input')
        if (name in {'check_remaining_inputs', 'select_target'} or retry_next_view or retry_next_update) and ctx.get('delivery_view'):
            returned = ctx['delivery_view']
            returned.pop('source_presence', None)
            returned.pop('next_capture_id', None)
            returned['feedback_time'] = max(returned['feedback_time'], self.view_after_time)
            if name == 'check_remaining_inputs' or retry_next_view or retry_next_update:
                if retry_next_update:
                    # Repeat the failed publication with the same next-item census and handoff.
                    await self.needed('observe_scene', {'capture_mode': 'reuse_current', 'analysis_scope': 'next_input'})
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
            await self.needed('observe_scene', {'capture_mode': 'reuse_current', 'analysis_scope': 'next_input'})
            await self.needed('update_scene')
            return await self.call(name, args)
        if name == 'ground_task':
            ctx['recovery_observation'] = {'reason': failure.evidence['reason'], 'census': True, 'after_time': self.view_after_time}
            try:
                return await self.raw(name, args)
            finally:
                ctx.pop('recovery_observation', None)
        original = ctx.get('recovery_observation', {})
        needs_identity = name not in {'observe_scene', 'select_target', 'update_scene'} or args.get('bind_target')
        bound = original.get('target_id') or (target if needs_identity else None)
        result = await self.survey(bound, failure.evidence['reason'], census=name == 'select_target')
        if name == 'observe_scene':
            # After selection the transfer entry normally reuses its already mapped frame.
            # A fresh recovery exposure replaces it; identify_target uses that same measured scene.
            if (c.task_progress.completed_input_ids() and ctx.get('delivery_view')
                    and not c.memory.collision.instance_scene_ready(ctx['observation'])):
                await self.needed('update_scene')
            return result
        task = c.active_object_task or c.task_spec
        if name == 'select_target' or (name == 'identify_target' and (
                c.task_progress.completed_input_ids() or (task and 'vla_unpack' in task.processing and not task.work_area_ref))):
            await self.needed('update_scene')
        # A new survey invalidates the previous source and destination evidence.
        if (name in {'identify_destination', 'perceive_placement_zone', 'choose_arm', 'generate_grasps',
                     'filter_grasp_poses', 'plan_grasp'}
                or name == 'update_scene' and args.get('bind_target')):
            return await self.grasp_inputs(target, until=name, surveyed=True, failed_args=args)
        return await self.call(name, args)

    def can_reuse_grasp_inputs(self, target):
        c, ctx = self.controller, self.context
        capture = ctx['latest_capture']
        scene = c.memory.collision.motion_binding
        zone = ctx['placement_zone']
        return (c.memory.collision.instance_scene_ready(ctx['observation'], target_id=target)
                and scene.get('generation') == capture['generation'] == zone['generation']
                and scene.get('scene_token') == zone['scene_token']
                and bool((ctx.get('_observation_analysis') or {}).get('key'))
                and scene.get('observation_id') == capture['observation_id'] == ctx['observation']['observation_id']
                and ctx.get('_grasp_generation_input') == c.grasp_generation_input(ctx)
                and c._scene_capture_rejection(ctx, capture) is None)

    async def grasp_inputs(self, target, *, until, surveyed=False, failed_args=None, capture_mode='fresh'):
        c, ctx = self.controller, self.context
        destination = failed_args if until == 'identify_destination' else self.destination_args.get(target)
        if not target or target != c.task_progress.current_id or (not destination and until != 'update_scene'):
            raise DiagnosticError('recovery_binding_unavailable', {'target_id': target})
        relocated = ctx.get('recovery_pickup_id')
        identity = ctx.get('recovery_identity') if surveyed and relocated else None
        current_grasp_view = c.state['facts'].get('grasp_view_ready')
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
            ('update_scene', {'bind_target': True}), ('perceive_placement_zone', {}),
            ('choose_arm', self.arm_args.get(target, {})), ('generate_grasps', {}),
            ('filter_grasp_poses', {}), ('plan_grasp', {}),
        ):
            if name == 'identify_destination' and destination is None:
                continue  # A selected map may precede the graph's first destination binding.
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
            proof = ctx.get('grasp_verification') or {}
            step = c.state.get('current_step') or {}
            return (not ctx.get('release_opening_feedback') and step.get('invocation_id')
                    and proof.get('invocation_id') == step['invocation_id']
                    and proof.get('grasp_state') == 'empty' and proof.get('reason') == 'gripper_grasp_empty'
                    and proof.get('action_epoch') == c.observation_epoch and proof.get('target_id') == target
                    and proof.get('arm') == c.state.get('arm') and proof.get('generation') == c.state['generation']
                    and proof.get('visual_evidence', {}).get('grasp_execution') == ctx.get('grasp_execution')
                    and ctx.get('grasp_execution') and all(held and held.get('instance_id') == target
                        and held.get('owner_id') == c.run_id and held.get('verification') == proof
                        and held.get('state') == 'empty' and not held.get('attached') and not held.get('verified')
                        for held in (ctx.get('holding'), c.holding_state)))
        receipt = ctx.get('release_receipt') or {}
        if ctx.get('holding') or c.holding_state or task1_endpoint(receipt):
            return False
        review = record.get('placement_review') or {}
        return (valid_release_receipt(receipt, target, c.state['destination_id'], record.get('release_feedback_id'))
                and placement_review_matches(review, receipt, status='no')
                and all(c.state.get(k) == receipt[k] for k in ('target_id', 'arm', 'generation'))
                and (ctx.get('release_binding') or {}).get('binding_id') == receipt['binding_id']
                and (ctx.get('release_opening_feedback') or {}).get('event_id') == receipt['observation_id']
                and (ctx.get('latest_capture') or {}).get('observation_id') == review['observation_id'])

    async def clear_pickup(self, target):
        c, ctx = self.controller, self.context
        holding = ctx.get('holding') or c.holding_state or {}
        if holding.get('verified') or holding.get('attached'):
            raise DiagnosticError('observation_motion_requires_empty_hands', {'target_id': target})
        c.memory.collision.invalidate([target])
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
        if name == 'verify_grasp':
            return verified
        # The corrected release receives its own current-pose review and observation budget.
        await self.needed('plan_place')
        await self.needed('execute_place')
        await self.needed('verify_release', {'release_mode': self.destination_args[target]['release_mode']})
        return await self.call(name, args)
