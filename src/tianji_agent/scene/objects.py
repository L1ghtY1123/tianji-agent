"""Measured-joint and geometry checks on the Agent side of the collision service."""
import numpy as np

from ..robot.errors import joint_drift_within_limit


def measured_arm_joints(values, *, arm, sample):
    if values is None:
        raise ValueError(f'observation_joint_feedback_missing:{sample}:{arm}:joints_1_to_7')
    try:
        measured = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'observation_joint_feedback_invalid:{sample}:{arm}') from error
    if measured.ndim == 1 and len(measured) < 7:
        raise ValueError(f'observation_joint_feedback_missing:{sample}:{arm}:joints_{len(measured) + 1}_to_7')
    if measured.shape != (7,):
        raise ValueError(f'observation_joint_feedback_invalid:{sample}:{arm}:expected_7:shape_{measured.shape}')
    invalid = np.flatnonzero(~np.isfinite(measured))
    if invalid.size:
        raise ValueError(f'observation_joint_feedback_missing:{sample}:{arm}:joint_{invalid[0] + 1}')
    return measured


def capture_joint_errors_deg(joints, targets, *, sample, degrees=False):
    errors = {}
    for arm in ('A', 'B'):
        measured = measured_arm_joints(joints.get(arm), arm=arm, sample=sample)
        measured_deg = measured if degrees else np.rad2deg(measured)
        delta = np.abs(measured_deg - np.rad2deg(targets[arm]))
        index = int(np.argmax(delta))
        errors[arm] = float(delta[index])
        if not joint_drift_within_limit(errors[arm]):
            raise ValueError(f'global_mapping_capture_joints_changed:{sample}:'
                             f'{arm}:joint_{index + 1}:error_{errors[arm]:.3f}_deg')
    return errors


def mapping_strategy(requested_scope=None, strategy_source=None, scope_reason=None):
    if requested_scope is None and strategy_source is None and scope_reason is None:
        raise ValueError('collision_mapping_scope_required')
    if (requested_scope != 'global' or strategy_source != 'measured_observation_pose'
            or not isinstance(scope_reason, str) or not scope_reason.strip()):
        raise ValueError('invalid_collision_mapping_scope')
    return {'requested_scope': requested_scope, 'strategy_source': strategy_source, 'scope_reason': scope_reason}
