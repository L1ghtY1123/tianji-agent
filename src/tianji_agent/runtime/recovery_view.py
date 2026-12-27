"""Prepare a measured, collision-checked observation pose before semantic recovery."""

import asyncio
import numpy as np

from ..robot.gripper import position_state
from ..planning.observation_motion import (
    near_observation_goal,
    observation_grippers_open,
    observation_poses,
    observation_view,
)
from ..perception.geometry.cameras import validate_capture
from ..robot.errors import DiagnosticError


def opening_measurement(result, arm, generation, session):
    receipt = result.get('receipt') or {}
    stamp = result.get('gripper_measured_time_s')
    if (
        result.get('source') != 'tianji_base'
        or result.get('arm') != arm
        or result.get('generation') != generation
        or result.get('closed_command') is not False
        or receipt.get('expected_session_id') != session
        or receipt.get('generation') != generation
        or receipt.get('arms') != [arm]
        or receipt.get('state') != 'arrived'
        or receipt.get('dispatched') is not True
        or receipt.get('dispatch_uncertain') is not False
        or receipt.get('physical_completion_confirmed') is not True
        or receipt.get('target_reached') is not True
        or position_state(result.get('gripper_position_counts')) != 'fully_open'
        or type(stamp) not in (int, float)
        or not np.isfinite(stamp)
    ):
        raise DiagnosticError('recovery_open_unconfirmed', {'arm': arm, 'reason': 'opening_receipt'})
    return max(stamp, receipt['completed_mono_us'] / 1e6)


def confirm_open_sample(state, arm, after_time):
    jaw = state['arms'][arm]
    counts = jaw.get('gripper_position_counts')
    stamp = jaw.get('gripper_measured_time_s')
    if (
        position_state(counts) != 'fully_open'
        or type(stamp) not in (int, float)
        or not np.isfinite(stamp)
        or stamp <= after_time
    ):
        raise DiagnosticError(
            'recovery_open_unconfirmed',
            {'arm': arm, 'position_counts': counts, 'measured_time_s': stamp, 'after_time': after_time},
        )
    return counts


async def observe_recovery_scene(c, ctx):
    """A fault needing movement owns a new triplet and one instance survey."""
    from .motion_measurement import observe_motion_scene

    scope = ctx['recovery_view']
    previous = ctx['latest_capture']
    capture = await c.capture_observation(ctx, after_time=scope['after_time'])
    validate_capture(capture)
    if (capture['session_id'] != previous['session_id'] or capture['generation'] != previous['generation']
            or any(capture.get(k) != previous.get(k) for k in ('bridge_instance_id', 'geometry_revision'))
            or capture['time'] <= scope['after_time'] or capture['observation_id'] == previous['observation_id']):
        raise DiagnosticError('recovery_scene_frame_not_current', {})
    proof = await observe_motion_scene(c, ctx, capture)
    scope['observation_id'] = capture['observation_id']
    return proof


async def _return_feedback(c, ctx, *, after_time=None):
    generation = c.state['generation']
    s = await asyncio.to_thread(
        c.simulation.recovery_gripper_feedback, ['A', 'B'], generation, after_time=after_time
    )
    c.check_generation()
    if (s.get('generation') != generation or s.get('active_commands')
            or s['session_id'] != ctx['latest_capture']['session_id']
            or any(np.shape(s['arms'].get(a, {}).get('joints_rad')) != (7,)
                   or not np.isfinite(s['arms'][a]['joints_rad']).all()
                   or position_state(s['arms'][a].get('gripper_position_counts')) is None
                   for a in ('A', 'B'))):
        raise DiagnosticError('recovery_requires_idle_current_feedback', {})
    return s


async def clear_obstructing_arm(c, ctx):
    from ..robot.errors import joint_feedback_matches

    scope = ctx['recovery_view']
    obstruction = scope['obstruction']
    active, peer = obstruction['stationary_arm'], obstruction['blocking_arm']
    goals = observation_poses(ctx['planning_settings'])
    goals[active] = obstruction['stationary_joints_rad']
    await c.verify_scene(ctx)
    measured = c.measured_state(ctx, motion_only=True)
    if (not observation_grippers_open(measured)
            or not joint_feedback_matches(measured['arms'][active]['joints_rad'], goals[active])):
        raise DiagnosticError('arm_clearance_start_changed', obstruction)
    scene = c.memory.collision.scene
    plan = await c.call_algorithm(c.algorithms.plan_dual_observation_motion, measured, scene, goals,
                                  planning_settings=ctx['planning_settings'], moving_arm=peer)
    receipt = await c.dispatch_observation_path(ctx, scene, plan, 'clear_obstructing_arm',
        moving_arms=(peer,), goals=goals)
    feedback = await _return_feedback(c, ctx, after_time=scope['after_time'])
    view = observation_view(feedback, c.observation_epoch, goals=goals,
                            movement={'moving_arms': [peer], 'movements': receipt})
    if (not observation_grippers_open(feedback) or feedback.get('enable_state') != {'A': 0, 'B': 0}
            or not joint_feedback_matches(feedback['arms'][active]['joints_rad'], goals[active])):
        raise DiagnosticError('arm_clearance_unconfirmed', obstruction)
    ctx.pop('observation_view', None)
    c.memory.collision.invalidate()
    scope['clearance'] = {'status': 'success', 'moved': True, 'viewpoint': 'arm_clearance',
                          'arms': [peer], 'target_id': scope['target_id'], 'after_time': view['feedback_time'],
                          'gripper_open_verified': True, 'stationary_arm_verified': True,
                          'execution_id': view['execution_id']}
    return scope['clearance']


def _has_unpublished_measurement(c, ctx):
    """Prefer an already measured, still-current triplet to an extra recovery survey."""
    facts = c.state['facts']
    if not (c.memory.collision.refresh_required and facts.get('observed') and facts.get('grasp_view_ready')):
        return False
    scene, capture = ctx['observation'], ctx['latest_capture']
    pending = c.memory.collision.invalidated_ids.difference(c.memory.geometry.retired, c.memory.geometry.lost)
    return (scene['observation_id'] == capture['observation_id']
            and any(obj['id'] in pending for obj in scene['objects'])
            and c._scene_capture_rejection(ctx, capture) is None)


async def prepare_recovery_view(recovery, *, target_id, reason, require_pose):
    """Choose a view. Only registered skills may capture, update a map or move the robot."""
    c, ctx = recovery.controller, recovery.context
    if ctx.get('holding') or c.holding_state is not None:
        raise DiagnosticError('observation_motion_requires_empty_hands', {'target_id': target_id})
    goals = observation_poses(ctx['planning_settings'])
    state = await _return_feedback(c, ctx)
    ready = c._observation_view_ready(ctx, state)
    c.state['facts']['observation_pose_ready'] = ready
    obstruction = None
    if not require_pose and observation_grippers_open(state):
        search = ctx.get('sampling_evidence') or {}
        active = c.state.get('arm')
        peer = 'B' if active == 'A' else 'A'
        if (reason == 'planning_no_valid_candidate' and (c.state.get('active_policy_node') or {}).get('template_id') != 'task1'
                and active in ('A', 'B') and active == search.get('arm') and search.get('target_id') == target_id
                and search.get('scene_token') == c.memory.collision.motion_binding.get('scene_token')
                and not c.memory.collision.refresh_required and not near_observation_goal(state, {peer: goals[peer]})):
            from ..robot.collision import grasp_obstruction

            obstruction = await c.call_algorithm(grasp_obstruction, c.simulation.geometry.query, state['arms'], active,
                ctx['grasps']['candidates'], goals[peer], ctx['planning_settings']['trajectory_collision_clearance_m'])
    if ready or (not require_pose and not obstruction and observation_grippers_open(state)):
        return {'status': 'success', 'moved': False, 'viewpoint': 'current',
                'gripper_open_verified': True, 'after_time': state['time'], 'target_id': target_id}
    action_view = (ctx.get('pending_transfer') or c.state['facts'].get('unpack_pending')
                    or (ctx.get('delivery_view') or {}).get('processed_input_id'))
    measured = not action_view and require_pose and _has_unpublished_measurement(c, ctx)
    if not action_view and not measured:
        ctx['recovery_view'] = {'target_id': target_id, 'reason': reason, 'after_time': state['time'],
                                'generation': state['generation'], 'obstruction': obstruction,
                                'fault_invocation_id': recovery.stack[-1]['fault_invocation_id']}
    try:
        if c.state['facts'].get('unpack_pending') or (ctx.get('pending_transfer')
                and not c.state['facts'].get('place_verification_completed')):
            await recovery.needed('capture_return_rgbd')
        elif not measured:
            await recovery.needed('observe_scene', {'analysis_scope': 'return_motion',
                'capture_mode': 'reuse_current' if action_view else 'fresh'})
        await recovery.needed('update_scene')
        if obstruction and ctx.get('recovery_view'):
            c.emit('grasp_obstruction', '抓取末端与另一臂干涉，仅规划阻挡臂让位',
                   {**obstruction, 'scene_token': search['scene_token'], 'target_id': target_id})
            await recovery.needed('clear_obstructing_arm')
            return ctx['recovery_view']['clearance']
    finally:
        ctx.pop('recovery_view', None)
    await recovery.needed('move_to_observe', {'viewpoint': 'configured'})
    view = ctx['observation_view']
    return {'status': 'success', 'target_id': target_id, 'gripper_open_verified': view['gripper_open_verified'],
            'after_time': view['feedback_time'], 'arms': ['A', 'B']}


async def finish_observation_return(c, ctx, goals, movement):
    """Check the arm receipt before opening, then publish only the fully open view."""
    generation = c.state['generation']
    state = await _return_feedback(c, ctx)
    observation_view(state, c.observation_epoch, goals=goals, movement=movement)
    previous_arm = c.state.get('arm')
    try:
        for side in ('A', 'B'):
            if position_state(state['arms'][side].get('gripper_position_counts')) == 'fully_open':
                continue
            c.state['arm'] = side
            await c.verify_scene(ctx)
            measured = c.measured_state(ctx, motion_only=True)
            if not near_observation_goal(measured, goals):
                raise DiagnosticError('recovery_observation_pose_not_reached', {})
            joint = measured['arms'][side]
            await c.validate_motion(
                ctx,
                'open_grasp',
                {'positions_rad': [joint['joints_rad']], 'dt': 0.02},
                None,
                measured_observation=measured,
                gripper_end_position_rad=joint['gripper_limits_rad'][0],
            )
            async with c.simulation.motion_scope([side], 'grasp', generation, c.motion_epoch) as motion:
                opening = await c.execution_stage(
                    ctx, 'recovery_open_gripper', c.open_gripper, ctx, motion_id=motion
                )
            opened_at = opening_measurement(opening, side, generation, state['session_id'])
            state = await _return_feedback(c, ctx, after_time=opened_at)
            counts = confirm_open_sample(state, side, opened_at)
            c.emit(
                'recovery_gripper_feedback',
                '已核对开爪后的实测编码器读数',
                {
                    'arm': side,
                    'position_counts': counts,
                    'measured_time_s': state['arms'][side]['gripper_measured_time_s'],
                    'opening_receipt_time': opened_at,
                    'source': 'tianji_base',
                },
            )
    finally:
        c.state['arm'] = previous_arm
    counts = {a: state['arms'][a]['gripper_position_counts'] for a in ('A', 'B')}
    if not observation_grippers_open(state):
        raise DiagnosticError('recovery_open_unconfirmed', {'position_counts': counts})
    view = observation_view(state, c.observation_epoch, goals=goals, movement=movement)
    view.update(gripper_open_verified=True, gripper_position_counts=counts)
    ctx['observation_view'] = view
    return view
