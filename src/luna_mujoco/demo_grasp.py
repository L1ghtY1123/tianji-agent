"""Nominal release/approach screening from measured support and own robot geometry."""
import math
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry import front_tcp_offset, rigid_matrix
from .kinematics import link_poses, zero_configuration
from .planning_settings import PlanningSettings

MEASUREMENT_RESERVE_M = .005
GEOMETRY_PADDING_M = .000001


# Open Link3 inner surfaces in the RAG100-050 front TCP frame, metres.
# The left/right meshes are slightly asymmetric. Both arms use this pair.
RAG_PAD_X = (-.050105, .049481)
RAG_PAD_HALF_Y = .008
RAG_PAD_Z = (-.0466, -.0041)


def rag_contact_geometry(pose, points, uncertainty_m):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    band = ((np.abs(local[:, 1]) <= RAG_PAD_HALF_Y + uncertainty_m)
            & (local[:, 2] >= RAG_PAD_Z[0] - uncertainty_m)
            & (local[:, 2] <= RAG_PAD_Z[1] + uncertainty_m))
    faces = local[band, 0]
    opening = {'gripper': 'tianji_rag100_050', 'open_pad_inner_x_m': list(RAG_PAD_X),
               'maximum_opening_m': RAG_PAD_X[1] - RAG_PAD_X[0]}
    if not len(local):
        raise ValueError('rag_contact_requires_current_target_surface')
    measured = {**opening, 'pad_band_points': len(faces), 'measurement_uncertainty_m': uncertainty_m,
                'projected_span_m': float(np.ptp(local[:, 0]))}
    if not len(faces):
        return {**measured, 'accepted': False, 'reason': 'rag_contact_slice_unobserved',
                'width_source': None, 'opening_margin_m': None, 'pad_span_m': None}
    lo, hi = float(faces.min()), float(faces.max())
    margin = min(lo - RAG_PAD_X[0], RAG_PAD_X[1] - hi)
    return {**measured, 'accepted': margin >= 0, 'reason': 'pad_span_fit' if margin >= 0 else 'rag_opening_exceeded',
            'width_source': 'pad_band', 'opening_margin_m': margin, 'pad_span_m': hi - lo}


def tcp_axis_angles(pose, inward_y):
    """Signed front-TCP directions in Link_Base, after the executing arm conversion."""
    forward = float(pose[0, 2])
    down = -float(pose[2, 2])
    # Closest ray of the sagittal arc from straight forward to straight down.
    nearest = math.hypot(forward, down) if forward >= 0 and down >= 0 else max(forward, down)
    x_alignment = inward_y * float(pose[1, 0])
    outward = -inward_y * float(pose[1, 2])
    return {
        'x_from_inward_deg': math.degrees(math.acos(np.clip(x_alignment, -1., 1.))),
        'z_from_forward_down_sector_deg': math.degrees(math.acos(np.clip(nearest, -1., 1.))),
        'z_outward_deg': math.degrees(math.asin(np.clip(outward, -1., 1.))),
    }


def prepare_grasp_candidates(candidates, *, arm, planning_settings=None,
                             target_surface=None, uncertainty_m=None):
    """Screen the signed arm-front axes, then apply insertion and check the physical opening."""
    settings = PlanningSettings.model_validate(planning_settings or {})
    if arm not in ('A', 'B'):
        raise ValueError('grasp_preparation_requires_executing_arm')
    inward_y = -1 if arm == 'A' else 1
    limits = {
        'x_from_inward_deg': settings.grasp_tcp_x_inward_limit_deg,
        'z_from_forward_down_sector_deg': settings.grasp_tcp_z_sector_limit_deg,
        'z_outward_deg': settings.grasp_tcp_z_outward_limit_deg,
    }
    prepared_candidates, rejected = [], []
    for candidate in candidates:
        # Reprocessing always starts at the unadjusted arm-front TCP.
        pose = rigid_matrix(candidate.get("T_world_tcp_before_insertion",
                                          candidate["T_world_tcp"])).copy()
        angles = tcp_axis_angles(pose, inward_y)
        # Pose rotations arrive as float32. Include candidates on the configured boundary.
        exceeded = [axis for axis, value in angles.items() if value > limits[axis] + 1.e-5]
        if exceeded:
            rejected.append({'index': candidate['index'], 'reason': 'grasp_tcp_axis_limit',
                             'exceeded': exceeded, 'tcp_axis_angles_deg': angles})
            continue
        prepared = deepcopy(candidate)
        prepared['tcp_axis_angles_deg'] = angles
        prepared["T_world_tcp_before_insertion"] = pose.tolist()
        offline = candidate.get('source') == 'cad_offline_library'
        insertion_m = settings.cad_grasp_insertion_m if offline else settings.rag_grasp_insertion_m
        insertion = insertion_m * pose[:3, 2]
        pose[:3, 3] += insertion
        prepared.update(insertion_applied=bool(insertion_m), insertion_m=insertion_m,
                        insertion_offset_world_m=insertion.tolist(), T_world_tcp=pose.tolist())
        if not offline:
            if target_surface is None or not uncertainty_m or uncertainty_m <= 0:
                raise ValueError('rag_contact_requires_current_target_surface')
            contact = rag_contact_geometry(pose, target_surface, uncertainty_m)
            prepared.update(execution_gripper='tianji_rag100_050', rag_contact=contact)
            if not contact['accepted']:
                rejected.append({'index': candidate['index'], **contact})
                continue
        prepared_candidates.append(prepared)
    return prepared_candidates, {
        "insertion_m": (settings.cad_grasp_insertion_m if candidates and candidates[0].get("source") == "cad_offline_library"
                        else settings.rag_grasp_insertion_m), "rejected_candidates": rejected,
        "cad_insertion_m": settings.cad_grasp_insertion_m,
        "candidate_order": "generator_order",
        "tcp_axes": {"arm": arm, "reference_frame": "Link_Base", "inward_y_sign": inward_y,
                     "limits_deg": limits},
        "contact_profile": "tianji-rag100-050-pad-fit",
        "execution_gripper": "tianji_rag100_050", "open_pad_inner_x_m": list(RAG_PAD_X),
        "maximum_opening_m": RAG_PAD_X[1] - RAG_PAD_X[0],
        "operation_order": ["arm_front_tcp_conversion", "signed_tcp_axis_screen", "local_z_insertion",
                            "rag_opening_fit_for_measured_cloud", "official_plan_grasp_goalset"],
        "input_count": len(candidates), "prepared_count": len(prepared_candidates)}


@lru_cache(maxsize=2)
def arm_wrist_reach(arm):
    """Bound the two arm segments analytically; it does not assert IK success."""
    if arm not in ("A", "B"):
        raise ValueError("demo_grasps_require_selected_arm")
    side = "L" if arm == "A" else "R"
    root = Path(__file__).resolve().parents[2]
    joints = {joint.get("name"): joint for joint in
              ET.parse(root / "assets/marvin_urdf/marvin_with_grippers.urdf").getroot().findall("joint")}
    forearm = sum(np.linalg.norm(np.fromstring(
        joints[f"Joint{index}_{side}"].find("origin").get("xyz"), sep=" "))
        for index in range(5, 8))
    names = [f"Link{i}_{side}" for i in (1, 2, 3, 4, 7)] + [f"TCP_Link_{side}", "Link_Base"]
    poses = link_poses(zero_configuration(), names)
    shoulder, upper_start, twist, elbow, wrist = [f"Link{i}_{side}" for i in (1, 2, 3, 4, 7)]
    tool = f"TCP_Link_{side}"
    rotation = poses[twist][:3, :3]
    upper_vector = rotation.T @ (poses[twist][:3, 3] - poses[upper_start][:3, 3])
    elbow_offset = rotation.T @ (poses[elbow][:3, 3] - poses[twist][:3, 3])
    axis = np.fromstring(joints[f"Joint3_{side}"].find("axis").get("xyz"), sep=" ")
    axis /= np.linalg.norm(axis)
    # Rotation about Joint3 preserves axial components. The transverse vectors
    # align at their maximum sum, including the authored tiny axis deviations.
    axial = upper_vector @ axis + elbow_offset @ axis
    transverse = (np.linalg.norm(upper_vector - (upper_vector @ axis) * axis)
                  + np.linalg.norm(elbow_offset - (elbow_offset @ axis) * axis))
    upper_maximum = float(np.hypot(axial, transverse))
    shoulder_offset = float(np.linalg.norm(poses[upper_start][:3, 3] - poses[shoulder][:3, 3]))
    maximum = shoulder_offset + upper_maximum + forearm + GEOMETRY_PADDING_M
    wrist_offset = poses[tool][:3, :3].T @ (poses[wrist][:3, 3] - poses[tool][:3, 3]) - front_tcp_offset(arm)
    return {"robot_base_world_m": poses["Link_Base"][:3, 3].tolist(),
            "shoulder_world_m": poses[shoulder][:3, 3].tolist(),
            "tcp_to_wrist_tool_m": wrist_offset.tolist(),
            "maximum_shoulder_wrist_distance_m": float(maximum),
            "upper_arm_maximum_m": upper_maximum, "forearm_chain_length_m": float(forearm),
            "shoulder_offset_m": shoulder_offset, "geometry_padding_m": GEOMETRY_PADDING_M,
            "geometry_source": "authored_urdf_two_segment_axis_bound_and_own_robot_fk"}
