"""RAG100 pad geometry in gripper_front coordinates, shared by authoring and planning."""
import xml.etree.ElementTree as ET
from copy import deepcopy

import numpy as np

MEASUREMENT_RESERVE_M = .005


# Open Link3 inner surfaces in the RAG100-050 front TCP frame, metres.
# The left/right meshes are slightly asymmetric. Both arms use this pair.
RAG_PAD_X = (-.050105, .049481)
RAG_PAD_HALF_Y = .008
RAG_PAD_Z = (-.0466, -.0041)


# Horizontal and axial offsets from the driver pivot to Link3, from the
# RAG100 URDF (Joint2 + Joint3), in the same right/left order as RAG_PAD_X.
RAG_PAD_PIVOTS_M = np.array([[.054434, .0437389], [.054571, .0441124]])
PAD_SAMPLE_M = .001
MIN_CAD_ENGAGEMENT_M = 2 * RAG_PAD_HALF_Y
MIN_CAD_INSERTION_M = .015


def _cad_section_sides(mesh, object_from_tcp, y, z):
    """Distances to the outer CAD walls on both sides of the jaw centre plane."""
    axis = object_from_tcp[:3, 0]
    rows = np.repeat(z, len(y))
    origins = np.column_stack((np.full(len(rows), RAG_PAD_X[0] - mesh.scale), np.tile(y, len(z)), rows))
    origins = origins @ object_from_tcp[:3, :3].T + object_from_tcp[:3, 3]
    hits, rays, _ = mesh.ray.intersects_location(origins, np.tile(axis, (len(rows), 1)))
    sides = np.full((len(rows), 2), -np.inf)
    if len(hits):
        x = (hits - object_from_tcp[:3, 3]) @ axis
        np.maximum.at(sides, rays, np.column_stack((-x, x)))
    return sides


def cad_pad_contact(mesh, object_from_tcp, tip_limit_m):
    """Measure insertion at first contact and bound the forward sweep across the full pad."""
    z = np.arange(RAG_PAD_Z[0] + PAD_SAMPLE_M / 2, tip_limit_m, PAD_SAMPLE_M)
    y = np.linspace(-RAG_PAD_HALF_Y, RAG_PAD_HALF_Y, round(2 * RAG_PAD_HALF_Y / PAD_SAMPLE_M) + 1)
    sides = _cad_section_sides(mesh, object_from_tcp, y, z)
    spans = np.all(sides > 0, axis=1)
    covered = spans.reshape(-1, len(y)).all(axis=1)
    rows = np.repeat(z, len(y))
    metrics = {'insertion_m': 0., 'minimum_insertion_m': MIN_CAD_INSERTION_M,
               'insertion_reference': 'closed_pad_first_contact', 'tip_max_z_m': float(tip_limit_m),
               'minimum_engagement_m': MIN_CAD_ENGAGEMENT_M, 'engagement_m': 0., 'accepted': False}
    travel = np.abs(RAG_PAD_X) - np.where(spans[:, None], sides, 0.)
    if np.any(spans & (rows <= RAG_PAD_Z[1]) & (travel.min(axis=1) < 0)):
        return {**metrics, 'reason': 'cad_pad_engagement_insufficient'}

    # Solve the parallel linkage for the first wall hit by either pad.
    # Both fingers share the same driver angle, even on an off-centre grasp.
    horizontal, axial = RAG_PAD_PIVOTS_M.T
    axial_at_hit = np.sqrt(np.maximum(0., axial**2 + travel * (2 * horizontal - travel)))
    relative = rows[:, None] - (axial_at_hit - axial)
    hits_pad = spans[:, None] & (travel >= 0) & (relative >= RAG_PAD_Z[0]) & (relative <= RAG_PAD_Z[1])
    fits = hits_pad.all(axis=1)
    if not fits.any():
        return {**metrics, 'reason': 'cad_pad_engagement_insufficient'}
    angle = np.arctan2(axial_at_hit, horizontal - travel) - np.arctan2(axial, horizontal)
    q = float(angle[hits_pad].min())
    advance = horizontal * np.sin(q) + axial * (np.cos(q) - 1.)
    # Depth runs from the near edge of the continuous local CAD section
    # to the less advanced closed pad front. TCP Z=0 is not a finger tip.
    front = float(RAG_PAD_Z[1] + advance.min())
    before = z < front
    gaps = np.flatnonzero(before & ~covered)
    first = int(gaps[-1] + 1) if len(gaps) else 0
    insertion = float(front - z[first]) if first < len(z) and before[first] else 0.
    # Include both true axial endpoints in addition to the uniform section grid.
    endpoints = _cad_section_sides(mesh, object_from_tcp, y, [front, tip_limit_m])
    metrics.update(insertion_m=insertion, contact_angle_rad=q, closed_front_z_m=front,
                   tip_checked_width_m=2 * RAG_PAD_HALF_Y, tip_sample_step_m=PAD_SAMPLE_M,
                   tip_inside=bool(covered[~before].all() and np.all(endpoints > 0)))
    if not metrics['tip_inside']:
        return {**metrics, 'reason': 'cad_fingertip_overrun'}
    if insertion <= MIN_CAD_INSERTION_M:
        return {**metrics, 'reason': 'cad_insertion_insufficient'}

    # Keep the existing bilateral contact-area test independent of insertion.
    contact = fits & np.all(travel <= travel[fits].min(axis=0) + MEASUREMENT_RESERVE_M, axis=1)
    # Keep the two-of-three central contact strips at Y = -4, 0, +4 mm.
    strips = np.array([1, 2, 3]) * (len(y) - 1) // 4
    supported = contact.reshape(-1, len(y))[:, strips].sum(axis=1) >= 2
    breaks = np.flatnonzero(~np.r_[False, supported, False])
    depth = float((np.diff(breaks).max() - 1) * PAD_SAMPLE_M)
    accepted = depth >= MIN_CAD_ENGAGEMENT_M
    return {**metrics, 'engagement_m': depth, 'accepted': accepted,
            'reason': 'cad_pad_engagement' if accepted else 'cad_pad_engagement_insufficient'}


def gripping_pad_links(arm):
    if arm not in {'A', 'B'}:
        raise ValueError('grasp contact requires one selected arm')
    prefix = 'gripL' if arm == 'A' else 'gripR'
    return {prefix + '_Link3_L', prefix + '_Link3_R'}


def grasp_contact_links(arm):
    contacts = gripping_pad_links(arm)
    prefix = 'gripL' if arm == 'A' else 'gripR'
    return contacts | {prefix + '_Link4_L', prefix + '_Link4_R'}


def canonical_gripper_feedback(feedback):
    """Ignore numerical noise at the authored open stop, not real closure."""
    if feedback is None:
        return None
    if not isinstance(feedback, dict) or set(feedback) != {"A", "B"}:
        raise ValueError("gripper feedback must contain A and B driver radians")
    return {arm: 0. if abs(float(value)) <= 1e-9 else float(value)
            for arm, value in feedback.items()}


def configure_gripper_feedback(robot_config, feedback, urdf_path):
    """Lock authored drivers at measured radians; SDK resolves their mimics."""
    result = deepcopy(robot_config)
    # Conservative spheres overlap for these opposing meshes, whose actual
    # collision STLs remain separated over the authored driver range.
    kin = result["robot_cfg"]["kinematics"]
    # Ten nanometres cover the <=1e-9 rad open-stop normalization for this
    # authored gripper chain, including mimic joints, on both hands. Raw
    # feedback remains unchanged; all other measured closure values stay exact.
    for link, spheres in kin.get("collision_spheres", {}).items():
        if link.startswith(("gripL_", "gripR_")):
            for sphere in spheres:
                sphere['radius'] += 1e-8
    feedback = canonical_gripper_feedback(feedback)
    ignored = kin.setdefault("self_collision_ignore", {})
    for prefix in ("gripL_", "gripR_"):
        for part in ("Link3", "Link4"):
            for side, other in (("L", "R"), ("R", "L")):
                first, second = prefix + part + "_" + side, prefix + part + "_" + other
                if first in kin["collision_link_names"] and second in kin["collision_link_names"]:
                    values = ignored.setdefault(first, [])
                    if second not in values:
                        values.append(second)
    if feedback is None:
        return result
    if not isinstance(feedback, dict) or set(feedback) != {"A", "B"}:
        raise ValueError("gripper feedback must contain A and B driver radians")
    joints = {joint.get("name"): joint for joint in ET.parse(urdf_path).getroot().findall("joint")}
    for arm, prefix in (("A", "gripL_"), ("B", "gripR_")):
        driver = prefix + "finger_joint"
        value = float(feedback[arm])
        limit = joints[driver].find("limit")
        lower, upper = float(limit.get('lower')), float(limit.get('upper'))
        # MuJoCo's soft limit can overshoot by a few 1e-5 radians at an empty close.
        # Preserve raw feedback upstream; only normalize the authored model lock.
        if not np.isfinite(value) or not lower - 1e-4 <= value <= upper + 1e-4:
            raise ValueError(f"gripper driver feedback exceeds authored limits: arm={arm}, joint={driver}, "
                             f"actual_rad={value:.12g}, minimum_rad={lower:.12g}, maximum_rad={upper:.12g}, "
                             "limit_noise_tolerance_rad=0.0001")
        result["robot_cfg"]["kinematics"]["lock_joints"][driver] = float(np.clip(value, lower, upper))
    return result
