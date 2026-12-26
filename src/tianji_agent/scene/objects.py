"""Measured-joint and geometry checks on the Agent side of the collision service."""
import numpy as np
from scipy.spatial.transform import Rotation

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


def matches_geometry(layer, reference):
    """Check the published primitive itself, including retained obstacle poses."""
    if any(layer.get(k) != reference[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')):
        return False
    pose = np.asarray(layer.get('pose_wxyz'), dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1., rtol=0, atol=1e-6)):
        return False
    axes = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    cad = reference.get('cad')
    if cad:
        if (layer.get('kind') != 'mesh' or layer.get('geometry_source') != 'registered_cad'
                or any(layer.get(k) != cad[k] for k in ('asset_id', 'source_sha256', 'mesh_sha256'))):
            return False
        expected = cad['T_world_object']
    else:
        dims = np.asarray(layer.get('dims_m'), dtype=float)
        if layer.get('kind') != 'cuboid' or dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
            return False
        if 'table' in reference:
            # The service aligns the fitted footprint to the measured plane.
            table = reference['table']
            normal = np.asarray(table['normal'])
            center = pose[:3] + axes[:, 2] * dims[2] / 2
            model = table['model']
            edges = np.diag(model['dims'][:2])
            tangents = np.column_stack((edges, -(edges @ normal[:2]) / normal[2]))
            extent = np.abs(tangents @ axes[:, :2]).sum(axis=0)
            return (np.allclose(axes[:, 2], normal, rtol=0, atol=1e-6)
                    and np.allclose(center[:2], model['pose'][:2], rtol=0, atol=1e-6)
                    and abs(center @ normal + table['plane_offset_m']) <= 1e-6
                    and np.allclose(dims, [*extent, model['dims'][2]], rtol=0, atol=1e-6))
        box = reference['obb']
        if (layer.get('geometry_source') != box['source'] or layer.get('camera_ids') != box['camera_ids']
                or not np.allclose(dims, box['dimensions_m'], rtol=0, atol=1e-6)):
            return False
        expected = box['T_world_obb']
    return np.allclose(np.column_stack((axes, pose[:3])), np.asarray(expected)[:3], rtol=0, atol=1e-6)
