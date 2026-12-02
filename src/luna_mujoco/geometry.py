"""Known simulation geometry, object-local surface cache and explicit tool frames."""

import hashlib
from copy import deepcopy

import numpy as np


def points_digest(points):
    return hashlib.sha256(np.asarray(points, dtype='<f8').tobytes()).hexdigest()


TOOL_PROFILE = {
    "revision": "marvin-front-tcp-185mm-graspgen-tcp-v2",
    "A": {"orientation_deg": 180, "tcp_ee_z_m": .185},
    "B": {"orientation_deg": 0, "tcp_ee_z_m": .185},
    "graspgen_model_tcp_offset_m": .195,
    "graspgen_pose_frame": "gripper_tcp",
    "gripper_config_id": "robotiq_2f_140",
}

TCP_FRAMES = {'A': 'gripper_front_A', 'B': 'gripper_front_B'}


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


def rigid_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)):
        raise ValueError("expected a finite rigid 4x4 transform")
    return matrix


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


def grasp_targets(world_grasps, arm):
    """GraspGen TCP to calibrated finger-front orientation, with arm-local jaw symmetry."""
    if arm not in {"A", "B"}:
        raise ValueError("arm must be A or B")
    result = np.asarray([rigid_matrix(pose) for pose in world_grasps], dtype=float)
    alignment = np.eye(4)
    if TOOL_PROFILE[arm]["orientation_deg"] == 180:
        alignment[:3, :3] = np.diag([-1., -1., 1.])
    return result @ alignment


def graspgen_tcp_binding(model, arm):
    """Declare the service/contact/robot frame chain without another depth offset."""
    if (model.get('pose_frame') != TOOL_PROFILE['graspgen_pose_frame']
            or model.get('gripper_model') != TOOL_PROFILE['gripper_config_id']
            or model.get('model_base_to_tcp_m') != TOOL_PROFILE['graspgen_model_tcp_offset_m']):
        raise ValueError('graspgen_frame_mismatch')
    alignment = grasp_targets([np.eye(4)], arm)[0]
    model_tcp = np.eye(4)
    model_tcp[2, 3] = TOOL_PROFILE['graspgen_model_tcp_offset_m']
    mount_front = np.eye(4)
    mount_front[:3, 3] = front_tcp_offset(arm)
    return {'revision': 'graspgen-contact-to-arm-front-v1', 'arm': arm,
        'robot_side': 'left' if arm == 'A' else 'right', 'tcp_frame': TCP_FRAMES[arm],
        'mount_frame': 'TCP_Link_L' if arm == 'A' else 'TCP_Link_R',
        'model_gripper': model['gripper_model'], 'model_pose_frame': model['pose_frame'],
        'T_model_base_model_tcp': model_tcp.tolist(),
        'T_model_tcp_robot_front': alignment.tolist(), 'T_robot_mount_robot_front': mount_front.tolist(),
        'execution_gripper': 'tianji_rag100_050', 'closing_axis': 'x', 'approach_axis': 'z',
        'semantics': 'Service applies model base +Z 195mm once. Coincide model contact TCP with '
            'the selected arm front TCP; its URDF mount is 185mm behind it. '
            'Different jaw geometry still requires actual-robot contact and collision checks.'}
