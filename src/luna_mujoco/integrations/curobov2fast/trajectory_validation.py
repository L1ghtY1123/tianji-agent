"""Final trajectory proof for measured two-gripper geometry through public cuRoboV2-Fast."""

import hashlib
import json
from dataclasses import asdict


from .curobov2fast_robot_config import create_dual_arm_robot_config
from .grasp_lift import gripper_robot_config
from .gripper_collision_envelope import create_gripper_closing_envelope


def trajectory_binding(request):
    return hashlib.sha256(
        json.dumps(asdict(request), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require_measured_result(result, request):
    if (
        result.gripper_joint_positions_rad != request.gripper_joint_positions_rad
        or result.gripper_configuration_source != "measured_feedback"
        or result.binding_sha256 != trajectory_binding(request)
    ):
        raise ValueError(
            "final trajectory proof does not bind the measured two-gripper configuration"
        )
    return result


def trajectory_robot_configs(original, request, urdf_path, asset_root_path):
    robot = create_dual_arm_robot_config(
        original, urdf_path=urdf_path, asset_root_path=asset_root_path
    )
    exact = gripper_robot_config(robot, request.gripper_joint_positions_rad, urdf_path)
    # The selected gripper may close at grasp. Its time-union envelope is queried
    # against the world only, never used as cross-time self-collision geometry.
    envelope = None
    if request.grasp_phase is not None:
        envelope = create_gripper_closing_envelope(exact, request.arm, urdf_path)
    return exact, envelope


