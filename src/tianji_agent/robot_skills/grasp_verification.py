"""Separate post-Lift gripper presence from the identity of the held subject."""

import math


def inherit_grasp_identity(holding, execution, capture, *, target_id, arm, owner_id, motion_epoch, action_epoch):
    """Validate execution continuity; this is not a post-grasp visual identity verdict."""
    expected = {'arm': arm, 'owner_id': owner_id, 'generation': capture['generation']}
    if (not target_id or not owner_id or arm not in {'A', 'B'}
            or not capture.get('observation_id') or capture.get('observation_id') == holding.get('observation_id')
            or type(motion_epoch) is not int or motion_epoch < 0
            or type(action_epoch) is not int or action_epoch < 0
            or holding.get('instance_id') != target_id
            or execution.get('target_id') != target_id
            or any(holding.get(key) != value or execution.get(key) != value
                   for key, value in expected.items())
            or execution.get('completed') is not True
            or execution.get('motion_epoch') != motion_epoch
            or execution.get('action_epoch') != action_epoch
            or any(not holding.get(key) or execution.get(key) != holding[key]
                   for key in ('observation_id', 'scene_token'))):
        raise ValueError('grasp_identity_execution_chain_broken')
    completed = execution.get('completed_feedback_time_s')
    current = capture.get('time')
    if (type(completed) not in (int, float) or not math.isfinite(completed)
            or type(current) not in (int, float) or not math.isfinite(current) or current < completed):
        raise ValueError('grasp_identity_capture_precedes_execution')
    return {'source': 'continuous_grasp_execution', 'outcome': 'execution_assumed', 'target_id': target_id, **expected,
            'source_observation_id': holding['observation_id'],
            'reference_observation_id': holding['observation_id'],
            'holding_observation_id': capture['observation_id'],
            'scene_token': holding['scene_token'], 'motion_epoch': motion_epoch, 'action_epoch': action_epoch,
            'completed_feedback_time_s': completed, 'visual_identity_verified': False,
            'assumption': 'The confirmed pregrasp target was acquired by its bound uninterrupted grasp sequence.'}
