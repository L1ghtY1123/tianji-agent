"""Prepare a measured, collision-checked observation pose before semantic recovery."""

import asyncio
import numpy as np

from ..perception.geometry.cameras import deproject_view
from ..perception.workspace import TABLE_MEASUREMENT_UNCERTAINTY_M
from ..robot.gripper import position_state
from ..planning.observation_motion import (
    near_observation_goal,
    observation_grippers_open,
    observation_poses,
    observation_view,
)
from ..perception.pipeline import _validate_capture
from ..perception.geometry.measured_regions import region_contains_xy
from .diagnostics import DiagnosticError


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


async def depth_frame(c, ctx, stamp, *, head_depth_only=False):
    capture = await asyncio.to_thread(c.simulation.fresh_scene_after, c.state['generation'], stamp)
    c.check_generation()
    previous = ctx['latest_capture']
    _validate_capture(capture, head_depth_only=head_depth_only)
    if (
        capture['session_id'] != previous['session_id']
        or capture['generation'] != previous['generation']
        or any(previous.get(key) is not None and capture.get(key) != previous[key]
               for key in ('bridge_instance_id', 'geometry_revision'))
        or capture['time'] <= stamp
        or capture['observation_id'] == previous['observation_id']
    ):
        raise DiagnosticError('recovery_depth_frame_not_current', {})
    return capture


def released_surface_visible(c, target, frame, lifecycle):
    """A verified release invalidates the old pose. Current depth must cover the receiving area."""
    from ..robot_skills.transfer_receipts import valid_delivery_receipt

    if not target or target not in lifecycle.get('changed_by_operation_ids', ()):
        return False
    record = c.task_progress.records.get(target, {}) if c.task_progress else {}
    destination = record.get('destination_id')
    receipt = c.task_progress.delivery_for(record) if record else {}
    if (record.get('transport_status') != 'confirmed' or record.get('current_region') != destination
            or receipt.get('source') != 'bound_surface_release'
            or not valid_delivery_receipt(receipt, target, destination, record.get('release_feedback_id'))):
        return False
    opening = receipt['opening_feedback']
    region, endpoint = receipt['placement_region'], receipt['release_endpoint']
    if (not str(opening.get('event_id') or '').startswith(c.run_id + ':')
            or opening.get('generation') != frame['generation'] or opening.get('session_id') != frame['session_id']
            or frame['time'] <= opening['release_feedback_time']):
        return False
    head = frame['views'].get('3') or {}
    if (head.get('frame_id') != frame['observation_id'] or head.get('robot_generation') != frame['generation']
            or head.get('robot_mask') is None):
        return False
    polygon = np.asarray(region.get('polygon_world_xy_m'), dtype=float)
    if polygon.shape != (4, 2) or not np.isfinite(polygon).all() or np.any(np.ptp(polygon, axis=0) <= 0):
        return False
    points = deproject_view(head, ~np.asarray(head['robot_mask'], dtype=bool))
    lo, hi = polygon.min(axis=0), polygon.max(axis=0)
    near = points[np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)]
    floor = region.get('floor_z_m')
    height = endpoint.get('object_height_m')
    if any(type(v) not in (int, float) or not np.isfinite(v) for v in (floor, height)) or height <= 0:
        return False
    top = floor + height
    epsilon = TABLE_MEASUREMENT_UNCERTAINTY_M
    near = near[(near[:, 2] >= floor - epsilon) & (near[:, 2] <= top + epsilon)]
    near = near[region_contains_xy(near[:, :2], polygon)]
    cells = np.histogram2d(near[:, 0], near[:, 1], bins=[np.linspace(a, b, 4) for a, b in zip(lo, hi)])[0]
    return bool(len(near) >= 30 and np.all(cells > 0))


async def publish_empty_return_map(c, ctx, target, reason, raw):
    """Publish the supplied depth exposure while retaining the parent's other measured layers."""
    from .return_geometry import local_depth_observation

    old = ctx.get('observation') or {}

    previous = c.spatial_memory.scene
    measured = local_depth_observation(c, ctx, raw)
    lifecycle = c.spatial_memory.lifecycle()
    lost = set(lifecycle.get('lost_entity_ids', ()))
    if target and reason in ('gripper_grasp_empty', 'vla_staged'):
        lost.add(target)
    elif released_surface_visible(c, target, raw, lifecycle):
        lost.add(target)
    retired = set(lifecycle.get('retired_entity_ids', ()))
    lost.difference_update(retired)
    stale = set((previous or {}).get('coverage', {}).get('stale_entity_ids', ())) - lost - retired
    if stale:
        raise DiagnosticError('recovery_collision_coverage_unconfirmed', {'stale_entity_ids': sorted(stale)})
    c.spatial_memory.require_entities(
        lifecycle.get('required_entity_ids', ()), retired, lost
    )
    ctx['observation'] = measured
    try:
        scene = await c.publish_map(ctx, scope='local', exclusion_state='observation')
        work = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        old_ids = (
            set(previous.get('object_layers', {}).get('entities', {}))
            - lost
            - retired
        )
        new_ids = set(scene.get('object_layers', {}).get('entities', {}))
        if (
            not work.get('integrated')
            or work.get('camera_ids') != ['3']
            or scene['observation_id'] != raw['observation_id']
            or scene.get('coverage', {}).get('objects_complete') is not True
            or not old_ids.issubset(new_ids)
            or c.spatial_memory.refresh_required
        ):
            raise DiagnosticError(
                'recovery_collision_coverage_unconfirmed', {
                    'observation_id': raw['observation_id'], 'required_layers_not_retained': sorted(old_ids - new_ids),
                    'stale_entity_ids': scene.get('coverage', {}).get('stale_entity_ids', []),
                    'missing_entity_ids': scene.get('coverage', {}).get('missing_entity_ids', []),
                    'integrated': work.get('integrated'), 'camera_ids': work.get('camera_ids'),
                    'unpublished_entity_ids': c.spatial_memory.lifecycle()['invalidated_entity_ids'],
                }
            )
        c.emit(
            'recovery_motion_map',
            '当前头部深度已更新运动避障图',
            {
                'observation_id': raw['observation_id'],
                'scene_token': scene['scene_token'],
                'semantic_analysis': False,
            },
        )
        return scene
    except BaseException:
        ctx['observation'] = old
        c.spatial_memory.invalidate([])
        raise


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


async def refresh_recovery_map(c, ctx):
    scope = ctx['recovery_view']
    raw = await depth_frame(c, ctx, scope['after_time'], head_depth_only=True)
    raw['capture_authority'] = ctx['capture_authority']
    ctx['capture_epochs'][raw['observation_id']] = c.observation_epoch
    ctx['latest_capture'] = raw
    c.record_observation(raw, 'recovery_motion')
    c.state['facts'].update(observed=False, grasp_view_ready=False, scene_ready=False, observation_map_ready=False)
    return await publish_empty_return_map(c, ctx, scope['target_id'], scope['reason'], raw)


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
    scene = c.spatial_memory.scene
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
    c.spatial_memory.invalidate([])
    c.state['facts'].update(observation_pose_ready=False, scene_available=False, grasp_view_ready=False)
    scope['clearance'] = {'status': 'success', 'moved': True, 'viewpoint': 'arm_clearance',
                          'arms': [peer], 'target_id': scope['target_id'], 'after_time': view['feedback_time'],
                          'gripper_open_verified': True, 'stationary_arm_verified': True,
                          'execution_id': view['execution_id']}
    return scope['clearance']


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
        if (reason == 'planning_no_valid_candidate' and (c.state.get('active_policy_node') or {}).get('template_id') != 'demo'
                and active in ('A', 'B') and active == search.get('arm') and search.get('target_id') == target_id
                and search.get('scene_token') == c.spatial_memory.motion_binding.get('scene_token')
                and not c.spatial_memory.refresh_required and not near_observation_goal(state, {peer: goals[peer]})):
            from ..robot.collision import grasp_obstruction

            obstruction = await c.call_algorithm(grasp_obstruction, state['arms'], active,
                ctx['grasps']['candidates'], goals[peer], ctx['planning_settings']['trajectory_collision_clearance_m'])
    if ready or (not require_pose and not obstruction and observation_grippers_open(state)):
        return {'status': 'success', 'moved': False, 'viewpoint': 'current',
                'gripper_open_verified': True, 'after_time': state['time'], 'target_id': target_id}
    if (ctx.get('pending_transfer') or c.state['facts'].get('unpack_pending')
            or (ctx.get('delivery_view') or {}).get('processed_input_id')):
        # Use the same action-specific exposure and evidence as the normal return subgraph.
        await recovery.needed('observe_scene', {'analysis_scope': 'return_motion', 'capture_mode': 'reuse_current'})
        await recovery.needed('local_map', {'exclusion_state': 'observation', 'reason': 'Update return clearance'})
    else:
        ctx['recovery_view'] = {'target_id': target_id, 'reason': reason, 'after_time': state['time'],
                                'generation': state['generation'], 'obstruction': obstruction,
                                'fault_invocation_id': recovery.stack[-1]['fault_invocation_id']}
        try:
            await recovery.needed('refresh_recovery_map')
            if obstruction:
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
