"""Known simulation geometry, object-local surface cache and explicit tool frames."""

import hashlib
import math
from copy import deepcopy

import numpy as np


def points_digest(points):
    return hashlib.sha256(np.asarray(points, dtype='<f8').tobytes()).hexdigest()


TIANJI_MOUNT_TO_FRONT_M = .185
ROBOTIQ_MOUNT_TO_CONTACT_M = .195

# Also fingerprints the installed offline reachability maps. Candidate conversion has its own revision.
TOOL_PROFILE = {
    "revision": "marvin-front-tcp-185mm-graspgen-tcp-v2",
    "A": {"orientation_deg": 180, "tcp_ee_z_m": TIANJI_MOUNT_TO_FRONT_M},
    "B": {"orientation_deg": 0, "tcp_ee_z_m": TIANJI_MOUNT_TO_FRONT_M},
    "graspgen_model_tcp_offset_m": ROBOTIQ_MOUNT_TO_CONTACT_M,
    "graspgen_pose_frame": "gripper_tcp",
    "gripper_config_id": "robotiq_2f_140",
}

TCP_FRAMES = {'A': 'gripper_front_A', 'B': 'gripper_front_B'}
TCP_POSITION_TOLERANCE_M = .010


def tcp_position_within_tolerance(error_m, tolerance_m=TCP_POSITION_TOLERANCE_M):
    return 0 <= error_m <= tolerance_m or math.isclose(error_m, tolerance_m, rel_tol=1e-12)


def tcp_position_evidence(actual_tcp, target_tcp):
    actual = rigid_matrix(actual_tcp)[:3, 3]
    target = rigid_matrix(target_tcp)[:3, 3]
    error = float(np.linalg.norm(actual - target))
    return {'position_error_m': error, 'position_threshold_m': TCP_POSITION_TOLERANCE_M,
            'position_within_tolerance': tcp_position_within_tolerance(error)}


def front_tool_robot_config(robot, arms):
    """Public cuRoboV2-Fast fixed-tool configuration; physical URDF links stay unchanged."""
    result = deepcopy(robot)
    kin = result['robot_cfg']['kinematics']
    for arm in arms:
        name = TCP_FRAMES[arm]
        kin.setdefault('extra_links', {})[name] = {
            'fixed_transform': [*front_tcp_offset(arm).tolist(), 1., 0., 0., 0.],
            'joint_name': name + '_joint', 'joint_type': 'FIXED', 'link_name': name,
            'parent_link_name': 'TCP_Link_' + ('L' if arm == 'A' else 'R')}
    kin['tool_frames'] = [TCP_FRAMES[arm] for arm in arms]
    return result


def front_tcp_offset(arm):
    """Calibrated finger-front center in the SDK's TCP_Link mount frame (metres)."""
    if arm not in ('A', 'B'):
        raise ValueError('arm must be A or B')
    return np.array([0., 0., TOOL_PROFILE[arm]['tcp_ee_z_m']])


def front_tcp_pose(mount_pose, arm):
    result = rigid_matrix(mount_pose).copy()
    result[:3, 3] += result[:3, :3] @ front_tcp_offset(arm)
    return result


def mount_tcp_pose(front_pose, arm):
    """Explicit adapter for URDF-local gripper/camera geometry only."""
    result = rigid_matrix(front_pose).copy()
    result[:3, 3] -= result[:3, :3] @ front_tcp_offset(arm)
    return result


def rigid_matrix(value, *, batch=False):
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != (3 if batch else 2) or matrix.shape[-2:] != (4, 4):
        raise ValueError("expected a finite rigid 4x4 transform")
    rotation = matrix[..., :3, :3]
    if (not np.isfinite(matrix).all()
            or not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError("expected a finite rigid 4x4 transform")
    return matrix


def jaw_roll_variants(front):
    """Keep the fingertip centre and approach axis fixed while swapping the two fingers."""
    yield 0, front
    flipped = front.copy()
    flipped[:3, :2] *= -1
    yield 180, flipped


def primitive_sdf(points, kind, size):
    """Exact signed distance, metres; negative inside known primitive geometry."""
    points = np.asarray(points, dtype=float)
    half = np.asarray(size, dtype=float) / 2
    if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("size must have three positive finite extents")
    if kind in {"cube", "box"}:
        delta = np.abs(points) - half
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(np.max(delta, axis=-1), 0)
    if kind == "sphere":
        if not np.allclose(half, half[0]):
            raise ValueError("sphere extents must match")
        return np.linalg.norm(points, axis=-1) - half[0]
    if kind == "cylinder":
        if not np.isclose(half[0], half[1]):
            raise ValueError("cylinder X/Y extents must match")
        delta = np.stack([np.linalg.norm(points[..., :2], axis=-1) - half[0],
                          np.abs(points[..., 2]) - half[2]], axis=-1)
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(np.max(delta, axis=-1), 0)
    raise ValueError(f"unsupported geometry kind: {kind}")


def graspgen_tcp_binding(model):
    """Calibrated arm-independent Robotiq contact to Tianji finger-front transform."""
    if (model.get('pose_frame') != TOOL_PROFILE['graspgen_pose_frame']
            or model.get('gripper_model') != TOOL_PROFILE['gripper_config_id']
            or model.get('model_base_to_tcp_m') != TOOL_PROFILE['graspgen_model_tcp_offset_m']):
        raise ValueError('graspgen_frame_mismatch')
    aligned_mount = np.eye(4)
    aligned_mount[2, 3] = -ROBOTIQ_MOUNT_TO_CONTACT_M
    model_tcp = np.eye(4)
    model_tcp[2, 3] = TOOL_PROFILE['graspgen_model_tcp_offset_m']
    mount_front = np.eye(4)
    mount_front[2, 3] = TIANJI_MOUNT_TO_FRONT_M
    return {'revision': 'graspgen-common-front-v3', 'tcp_frame': 'gripper_front',
        'model_gripper': model['gripper_model'], 'model_pose_frame': model['pose_frame'],
        'T_model_base_model_tcp': model_tcp.tolist(),
        'T_model_tcp_aligned_robot_mount': aligned_mount.tolist(),
        'T_model_tcp_robot_front_at_zero_advance': (aligned_mount @ mount_front).tolist(),
        'T_robot_mount_robot_front': mount_front.tolist(),
        'execution_gripper': 'tianji_rag100_050', 'closing_axis': 'x', 'approach_axis': 'z',
        'semantics': 'Recover the model mount from its contact TCP. Align the Tianji mount origin '
            'and local +Z, advance this mount along +Z, then convert to the Tianji front TCP.'}
