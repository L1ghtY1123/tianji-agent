"""Return to measured task-start joints; no task ordering or visual judgments."""
import numpy as np

from ..demo_transfer_verification import valid_container_entry


def release_allows_observation_motion(context, *, collision):
    transfer = context.get('pending_transfer')
    if transfer is None:
        return True
    if transfer.get('verified') is not True:
        return False
    receipt = context.get('container_entry_receipt') or {}
    if receipt.get('source') == 'bound_container_release':
        target = transfer.get('target_id')
        scene = collision.scene
        layers = scene.get('object_layers', {})
        bounds = scene.get('collision_layer_bounds', {}).get('layers', {})
        workspace = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        release_frame = context.get('post_place_capture') or {}
        current_release_frame = (release_frame.get('release_sample_id') == receipt['observation_id']
                                 and release_frame.get('generation') == receipt['generation'])
        evidence_frame = release_frame['observation_id'] if current_release_frame else receipt['observation_id']
        destination = transfer.get('destination_id')
        parent = receipt.get('opening_feedback', {}).get('scene_token')
        return bool(valid_container_entry(receipt, target, destination, receipt.get('release_feedback_id'))
            and parent and layers.get('previous_scene_token') == parent
            and not collision.refresh_required and scene.get('coverage', {}).get('objects_complete') is True
            and scene.get('observation_id') == collision.observation.get('observation_id') == evidence_frame
            and scene.get('generation') == receipt['generation'] and scene.get('exclusion_state') == 'observation'
            and scene.get('unlisted_depth_policy') == 'head_depth_anonymous_tsdf_esdf'
            and workspace.get('integrated') is True and workspace.get('camera_ids') == ['3']
            and workspace.get('observation_id') == evidence_frame and bounds.get('workspace_environment', {}).get('enabled')
            and layers.get('entities', {}).get(destination, {}).get('status') in {'observed', 'retained'}
            and target not in layers.get('entities', {}) and target not in layers.get('required_entity_ids', ())
            and target not in scene.get('declared_geometry_ids', ())
            and 'semantic_instance::' + target not in bounds)
    return True


def observation_motion_scene_ready(context, *, collision):
    """Expose the existing motion-map checks as a planning prerequisite."""
    scene = collision.scene
    if not scene or collision.refresh_required:
        return False
    transfer = context.get('pending_transfer')
    if not release_allows_observation_motion(context, collision=collision):
        return False
    if transfer is not None or context.get('processing_action'):
        return True
    return (scene.get('exclusion_state') == 'observation'
            and scene.get('observation_id') is not None
            and scene.get('observation_id') == context.get('observation', {}).get('observation_id'))


def prepare_empty_hand_motion_scene(context, *, collision):
    if collision.refresh_required:
        raise ValueError('observation_motion_requires_current_map')
    transfer = context.get('pending_transfer')
    if not release_allows_observation_motion(context, collision=collision):
        raise ValueError('observation_release_evidence_insufficient')
    if (transfer is not None and transfer.get('verified') is True
            or transfer is None and context.get('processing_action')):
        context['use_retained_scene_for_return'] = True
    else:
        context.pop('use_retained_scene_for_return', None)


def initial_joint_reference(snapshot):
    from ..collision_objects import measured_arm_joints

    joints = {arm: measured_arm_joints(snapshot.get('arms', {}).get(arm, {}).get('joints_rad'),
                                       arm=arm, sample='task_start') for arm in ('A', 'B')}
    return {'generation': snapshot['generation'], 'feedback_time': snapshot.get('time'),
            'joints_rad': {arm: value.tolist() for arm, value in joints.items()},
            'source': 'task_start_joint_feedback'}


def initial_pose_verdict(reference, snapshot):
    errors = {}
    for arm in ('A', 'B'):
        goal = np.asarray(reference['joints_rad'][arm], dtype=float)
        actual = np.asarray(snapshot.get('arms', {}).get(arm, {}).get('joints_rad', []), dtype=float)
        errors[arm] = (float(np.rad2deg(np.max(np.abs(actual - goal))))
            if goal.shape == actual.shape == (7,) and np.isfinite([goal, actual]).all() else None)
    return {'success': snapshot.get('generation') == reference['generation']
                and all(error is not None and error <= 1. for error in errors.values()),
            'maximum_joint_error_deg': errors, 'tolerance_deg': 1.,
            'expected_generation': reference['generation'], 'actual_generation': snapshot.get('generation'),
            'source': 'actual_dual_arm_joint_feedback'}


async def return_to_initial_pose(runner, context):
    if context.get('holding') or getattr(runner, 'holding_state', None) is not None:
        raise ValueError('initial_pose_return_requires_empty_hands')
    if not release_allows_observation_motion(context, collision=runner.spatial_memory.collision_snapshot()):
        raise ValueError('observation_release_evidence_insufficient')
    reference = context['initial_joint_reference']
    snapshot = runner.simulation.joint_feedback(runner.state['generation'])
    if snapshot.get('generation') != reference['generation']:
        raise ValueError('initial_pose_reference_stale')
    proof = initial_pose_verdict(reference, snapshot)
    if proof['success']:
        return {'success': True, 'already_at_initial_pose': True, 'pose_verification': proof}
    # Share the checked dual-arm joint planner, never replay an earlier path.
    prepare_empty_hand_motion_scene(context, collision=runner.spatial_memory.collision_snapshot())
    result = await runner.move_to_observe(context, joint_goals=reference['joints_rad'])
    proof = initial_pose_verdict(reference, runner.simulation.joint_feedback(runner.state['generation']))
    if not proof['success']:
        raise ValueError('initial_pose_unconfirmed')
    return {**result, 'success': True, 'already_at_initial_pose': False, 'pose_verification': proof}
