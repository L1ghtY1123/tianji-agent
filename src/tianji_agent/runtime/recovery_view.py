"""Prepare a measured, collision-checked observation pose before semantic recovery."""

import asyncio
import numpy as np

from ..perception.geometry.cameras import deproject_view
from ..planning.carrying import held_collision_binding, held_geometry_points
from ..perception.geometry.surfaces import table_height_at
from ..perception.workspace import TABLE_MEASUREMENT_UNCERTAINTY_M
from ..robot.frames import rigid_matrix
from ..robot.gripper import position_state
from ..planning.observation_motion import (
    near_observation_goal,
    observation_grippers_open,
    observation_poses,
    observation_view,
    OBSERVATION_RETURN_TOLERANCE_DEG,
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


def registered_surfaces(observation):
    from ..perception.geometry.support_geometry import current_bin_interior

    yield from (observation.get('demo_tables') or {}).get('tables', {}).items()
    for obj in observation.get('objects', ()):
        if obj.get('kind') != 'bin' or not obj.get('cad'):
            continue
        try:
            floor = current_bin_interior(observation, obj)
        except ValueError:
            continue
        if floor is None:
            continue
        transform, polygon, _ = floor
        vertices = (
            np.column_stack((polygon, np.zeros(len(polygon)))) @ transform[:3, :3].T + transform[:3, 3]
        )
        normal = transform[:3, 2]
        yield (
            obj['id'],
            {
                'measurement_generation': observation['generation'],
                'normal': normal,
                'plane_offset_m': float(-normal @ transform[:3, 3]),
                'surface_polygon_world_xy_m': vertices[:, :2],
            },
        )


def receiving_surface(capture, holding, tables, clearance, *, checked=None):
    """Check the bound footprint against the currently visible support depth at the opening pose."""
    if holding['generation'] != capture['generation']:
        return None
    views = capture['views']
    if not views or any(
        view.get('frame_id') != capture['observation_id']
        or view.get('robot_generation') != capture['generation']
        or view.get('robot_mask') is None
        for view in views.values()
    ):
        return None
    tcp = rigid_matrix(capture['arms'][holding['arm']]['tcp'])
    geometry = held_geometry_points(holding)
    world = geometry @ tcp[:3, :3].T + tcp[:3, 3]
    if not len(world) or not np.isfinite(world).all():
        return None
    minimum, maximum = world.min(axis=0), world.max(axis=0)
    # All cells in the conservative bounding rectangle need visible support.
    edges = [np.linspace(minimum[i], maximum[i], 4) for i in (0, 1)]
    corners = np.array([[x, y] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1])])
    points = np.concatenate(
        [deproject_view(view, ~np.asarray(view['robot_mask'], dtype=bool)) for view in views.values()]
    )
    if checked is None:
        checked = {}
    checked.update(
        footprint_xy_m=corners.tolist(),
        object_bottom_z_m=float(minimum[2]),
        clearance_limit_m=clearance,
        camera_ids=list(views),
        surfaces=[],
    )
    points = points[np.all((points[:, :2] >= minimum[:2]) & (points[:, :2] <= maximum[:2]), axis=1)]
    epsilon = TABLE_MEASUREMENT_UNCERTAINTY_M
    for ident, table in tables.items():
        check = {'id': ident, 'covers_footprint': False}
        checked['surfaces'].append(check)
        polygon = table.get('surface_polygon_world_xy_m')
        if (
            table.get('measurement_generation') != capture['generation']
            or polygon is None
            or not region_contains_xy(corners, polygon).all()
        ):
            continue
        heights = table_height_at(table, corners)
        gap = minimum[2] - heights
        check.update(
            covers_footprint=True, minimum_gap_m=float(np.min(gap)), maximum_gap_m=float(np.max(gap))
        )
        if np.min(gap) < -epsilon or np.max(gap) > clearance + epsilon:
            continue
        level = points[np.abs(points[:, 2] - table_height_at(table, points[:, :2])) <= epsilon]
        occupied = int(np.count_nonzero(np.histogram2d(level[:, 0], level[:, 1], bins=edges)[0]))
        check.update(depth_inliers=len(level), covered_cells=occupied, required_cells=9)
        if len(level) < 30 or occupied != 9:
            continue
        return {
            'support_id': ident,
            'observation_id': capture['observation_id'],
            'generation': capture['generation'],
            'minimum_gap_m': float(np.min(gap)),
            'maximum_gap_m': float(np.max(gap)),
            'depth_inliers': len(level),
        }
    return None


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


async def empty_return_map(c, ctx, target, reason, feedback):
    raw = await depth_frame(c, ctx, feedback['time'], head_depth_only=True)
    await publish_empty_return_map(c, ctx, target, reason, raw)
    return raw


async def publish_empty_return_map(c, ctx, target, reason, raw):
    """Publish the supplied depth exposure while retaining the parent's other measured layers."""
    from .return_geometry import local_depth_observation

    old = ctx.get('observation') or {}

    previous = c.spatial_memory.scene
    measured = local_depth_observation(c, ctx, raw)
    # Only a real release supplies the bounded volume for wrist-based clearing.
    if reason == 'unpack_visual_unconfirmed' and (ctx.get('processing_action') or {}).get('table_release_feedback_id'):
        from .return_geometry import unpack_return_depth

        measured = unpack_return_depth(measured, raw, ctx['processing_action'],
            ctx['place_verification']['visual_evidence'], ctx['release_endpoint_evidence'])
    lifecycle = c.spatial_memory.lifecycle()
    lost = set(lifecycle.get('lost_entity_ids', ()))
    if target and reason in ('gripper_grasp_empty',
                             'placement_contradicted', 'unpack_input_not_on_table',
                             'vla_staged', 'unpack_visual_unconfirmed', 'unpack_input_unobservable', 'placement_unobservable'):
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
            '当前头部深度已建立回位避障图',
            {
                'observation_id': raw['observation_id'],
                'scene_token': scene['scene_token'],
                'semantic_analysis': False,
                **({'unpack_depth_check': work['unpack_depth_check']} if 'unpack_depth_check' in work else {}),
            },
        )
        return scene
    except BaseException:
        ctx['observation'] = old
        c.spatial_memory.invalidate([])
        raise


def _matches_verified_hold(holding, jaw_state):
    if jaw_state == 'partially_closed':
        return True
    presence = ((holding or {}).get('verification') or {}).get('holding_presence') or {}
    return (jaw_state == 'fully_closed' and presence.get('rule') == 'executing_wrist_decision'
            and presence.get('status') == 'yes')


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


async def prepare_recovery_view(c, ctx, *, target_id, reason, holding, require_pose):
    generation = c.state['generation']
    goals = observation_poses(ctx['planning_settings'])

    state = await _return_feedback(c, ctx)
    arm = (holding or {}).get('arm')
    unpack_review = reason == 'unpack_visual_unconfirmed'
    hands = {a: position_state(state['arms'][a].get('gripper_position_counts')) for a in ('A', 'B')}
    # A new grasp needs a fresh survey. Relocate only for missing evidence or clearance.
    obstruction = None
    if not require_pose and not holding and observation_grippers_open(state):
        search = ctx.get('sampling_evidence') or {}
        active = c.state.get('arm')
        peer = 'B' if active == 'A' else 'A'
        if (reason == 'planning_no_valid_candidate' and not c.task_progress.pink_demo
                and active in ('A', 'B') and active == search.get('arm') and search.get('target_id') == target_id
                and search.get('scene_token') == c.spatial_memory.motion_binding.get('scene_token')
                and not c.spatial_memory.refresh_required and not near_observation_goal(state, {peer: goals[peer]})):
            from ..robot.collision import grasp_obstruction

            obstruction = await c.call_algorithm(grasp_obstruction, state['arms'], active,
                ctx['grasps']['candidates'], goals[peer], ctx['planning_settings']['trajectory_collision_clearance_m'])
        if not obstruction:
            return {'status': 'success', 'moved': False, 'released_held': False, 'viewpoint': 'current',
                    'gripper_open_verified': True, 'after_time': state['time'], 'target_id': target_id}
        goals[active] = obstruction['stationary_joints_rad']
        c.emit('grasp_obstruction', '抓取末端与另一臂干涉，仅规划阻挡臂让位',
               {**obstruction, 'scene_token': search['scene_token'], 'target_id': target_id})
    moving = tuple(a for a in ('A', 'B') if not near_observation_goal(state, {a: goals[a]}))
    command_arms = ('A', 'B') if holding and moving else moving
    if holding and not (
        arm in hands
        and holding.get('verified')
        and all(hands[a] != 'partially_closed' for a in hands if a != arm)
        and holding.get('instance_id') == target_id
        and holding.get('generation') == generation
        and _matches_verified_hold(holding, hands[arm])
    ):
        raise DiagnosticError('recovery_holding_unconfirmed', {'target_id': target_id, 'jaw_states': hands})
    moved = bool(moving)
    binding = None
    if holding:
        await c.prepare_attachment(ctx)
        await c.verify_scene(ctx)
        binding = held_collision_binding(holding, c.spatial_memory.scene, arm, target_id)
    elif unpack_review or moved or any(jaw != 'fully_open' for jaw in hands.values()):
        await empty_return_map(c, ctx, target_id, reason, state)
    movement = {'already_at_observation_pose': True, 'moving_arms': [], 'movements': {}}
    if moved:
        scene = c.spatial_memory.scene
        measured = c.measured_state(ctx, motion_only=True)
        settings = ctx['planning_settings']
        args = {'terminal_return': True, 'carrying_binding': binding} if binding else {}
        single = {'moving_arm': command_arms[0]} if len(command_arms) == 1 else {}
        if unpack_review:
            # Use the measured start and the same full collision checker as for dispatched paths.
            stationary = {a: [measured['arms'][a]['joints_rad']] * 2 for a in ('A', 'B')}
            c.emit('unpack_return_start_check', '核对双臂回位起点与当前碰撞图',
                   {'scene_token': scene['scene_token'], 'target_id': target_id})
            await c.call_algorithm(c.algorithms.validate_dual_observation, measured, scene, stationary,
                                   planning_settings=settings)
        plan = await c.call_algorithm(
            c.algorithms.plan_dual_observation_motion,
            measured,
            scene,
            goals,
            planning_settings=settings,
            **args,
            **single,
        )
        receipt = await c.dispatch_observation_path(
            ctx,
            scene,
            plan,
            'recovery_observation_pose',
            arrival_tolerance_deg=OBSERVATION_RETURN_TOLERANCE_DEG,
            moving_arms=command_arms, goals=goals,
            **args,
        )
        movement = {
            'moving_arms': list(command_arms),
            'movements': receipt,
            'already_at_observation_pose': False,
        }
    if obstruction:
        from ..robot.errors import joint_feedback_matches

        feedback = await _return_feedback(c, ctx, after_time=state['time'])
        view = observation_view(feedback, c.observation_epoch, goals=goals, movement=movement)
        if (not observation_grippers_open(feedback)
                or not joint_feedback_matches(feedback['arms'][active]['joints_rad'], goals[active])):
            raise DiagnosticError('arm_clearance_unconfirmed', obstruction)
        ctx.pop('observation_view', None)
        return {'status': 'success', 'moved': True, 'viewpoint': 'arm_clearance', 'released_held': False,
                'arms': [peer], 'target_id': target_id, 'after_time': view['feedback_time'],
                'gripper_open_verified': True, 'execution_id': view['execution_id']}
    view, evidence = await finish_observation_return(
        c, ctx, goals, movement, target_id=target_id, holding=holding, binding=binding)
    c.emit('recovery_at_observation_pose', '双臂已到观测位，双爪实测全开', {
        'moved': moved, 'target_id': target_id, 'carrying': False, 'feedback_time': view['feedback_time']})
    release = ctx.get('post_place_capture') or {}
    if unpack_review:
        # The next pickup is this item's product. Only its final delivery opens the source census.
        ctx.pop('delivery_view', None)
    elif (ctx.get('pending_transfer') or {}).get('verified') and release.get('observation_id'):
        ctx['delivery_view'] = {**view, 'release_id': release['observation_id']}
    return {
        'status': 'success',
        'moved': moved,
        'released_held': bool(binding),
        'support': evidence,
        'gripper_open_verified': view['gripper_open_verified'],
        'after_time': view['feedback_time'],
        'arms': ['A', 'B'],
        'target_id': target_id,
    }


async def finish_observation_return(c, ctx, goals, movement, *, target_id, holding=None, binding=None):
    """Check the arm receipt before opening, then publish only the fully open view."""
    generation = c.state['generation']
    arm = binding['arm'] if binding else None
    state = await _return_feedback(c, ctx)
    observation_view(state, c.observation_epoch, goals=goals, movement=movement)
    evidence = None
    if binding:
        current = await depth_frame(c, ctx, state['time'])
        jaw = current['arms'][arm]
        if not _matches_verified_hold(holding, position_state(jaw.get('gripper_position_counts'))):
            raise DiagnosticError(
                'recovery_holding_unconfirmed',
                {
                    'arm': arm,
                    'target_id': target_id,
                    'position_counts': jaw.get('gripper_position_counts'),
                    'observation_id': current['observation_id'],
                },
            )
        support_checks = {}
        evidence = receiving_surface(
            current,
            holding,
            dict(registered_surfaces(ctx.get('observation') or {})),
            ctx['planning_settings']['place_bottom_clearance_m'],
            checked=support_checks,
        )
        if evidence is None:
            raise DiagnosticError(
                'recovery_receiving_surface_unconfirmed',
                {
                    'holding_retained': True,
                    'target_id': target_id,
                    'observation_id': current['observation_id'],
                    'at_observation_pose': True,
                    'support_checks': support_checks,
                },
            )
    if binding and not _matches_verified_hold(holding, position_state(state['arms'][arm].get('gripper_position_counts'))):
        raise DiagnosticError('recovery_holding_unconfirmed', {'arm': arm, 'target_id': target_id})
    previous_arm = c.state.get('arm')
    try:
        # Release a verified payload under its own binding before opening the other gripper.
        sides = ('B', 'A') if arm == 'B' else ('A', 'B')
        for side in sides:
            if position_state(state['arms'][side].get('gripper_position_counts')) == 'fully_open':
                continue
            c.state['arm'] = side
            await c.verify_scene(ctx)
            measured = c.measured_state(ctx, motion_only=True)
            if not near_observation_goal(measured, goals):
                raise DiagnosticError('recovery_observation_pose_not_reached', {})
            joint = measured['arms'][side]
            carried = binding if side == arm else None
            phase = 'open' if carried else 'open_grasp'
            await c.validate_motion(
                ctx,
                phase,
                {'positions_rad': [joint['joints_rad']], 'dt': 0.02},
                carried,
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
            if carried:
                from ..memory.contracts import ObjectOperation

                c.record_object_operation(
                    ctx,
                    ObjectOperation(
                        entity_id=target_id,
                        event_key=c.run_id + ':recovery_open:' + opening['receipt']['execution_id'],
                        kind='recovery_release_opened',
                        observation_id=evidence['observation_id'],
                        current_region=None,
                        confirmed_observation_id=None,
                        observed_support=None,
                        transport_status='position_unconfirmed',
                        evidence={
                            'arm': side,
                            'session_id': state['session_id'],
                            'support_before_opening': evidence,
                            'execution_id': opening['receipt']['execution_id'],
                            'position_counts': counts,
                            'measured_time_s': state['arms'][side]['gripper_measured_time_s'],
                        },
                    ),
                )
                detached = await c.call_algorithm(c.algorithms.detach_carrying)
                if not detached.get('ok') or detached.get('attached') is not False:
                    raise DiagnosticError(
                        'recovery_detach_unconfirmed', {'target_id': target_id, 'opening_confirmed': True}
                    )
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
    return view, evidence
