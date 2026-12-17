"""Measured TCP-frame carrying geometry and scoped collision configuration."""

import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache

import numpy as np

from ..robot.frames import rigid_matrix


def selected_grasp_pose(holding, *, attached=False):
    """Return the exact grasp used to express the measured geometry in gripper_front."""
    reference = holding.get('grasp_support_reference') or {}
    selected = (holding.get('measurement_provenance') or {}).get('selected_grasp')
    receipt = holding.get('attachment_evidence') or {}
    if (not isinstance(selected, dict) or reference.get('grasp_pose_source') != 'selected_planned_gripper_front'
            or reference.get('arm') != holding.get('arm') or type(reference.get('candidate_index')) is not int
            or not reference.get('tool_profile_revision') or selected != {key: reference.get(key)
                for key in ('arm', 'candidate_index', 'tool_profile_revision', 'T_world_tcp_at_grasp')}
            or (attached and (receipt.get('attached') is not True or receipt.get('selected_grasp') != selected))):
        raise ValueError('attachment_grasp_reference_mismatch')
    return rigid_matrix(selected['T_world_tcp_at_grasp'])


def held_collision_binding(holding, scene, arm, target_id):
    """Project the held-session evidence into the collision service contract."""
    if holding.get('frame') != 'gripper_front':
        raise ValueError('holding_tcp_frame_mismatch: fresh gripper_front measurement required')
    if holding.get('grasp_support_reference') and holding.get('attached'):
        selected_grasp_pose(holding, attached=True)
    binding = {"arm": arm, "owner_id": holding["owner_id"], "instance_id": target_id,
               "observation_id": scene["observation_id"], "generation": scene["generation"],
               "scene_token": scene["scene_token"], "frame": "gripper_front", "state": "held",
               "points_tool_m": deepcopy(holding["points_tool_m"]),
               "uncertainty_m": holding.get("uncertainty_m", .005),
               "measurement_provenance": deepcopy(holding.get("measurement_provenance"))}
    for name in ("minimum_partition_size_m", "voxel_size_m", "margin_m", "sphere_budget"):
        if name in holding:
            binding[name] = holding[name]
    if holding.get('cad_tool') is not None:
        binding['cad_tool'] = deepcopy(holding['cad_tool'])
    else:
        _validate_held_box(np.asarray(binding['points_tool_m'], float), binding['measurement_provenance'],
                           target_id, holding['generation'])
    return binding


def require_measured_carrying_provenance(provenance):
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError('carrying measurement provenance must be an object')
    if provenance and (provenance.get('source') == 'registered_rgbd_surface_with_explicit_height_completion'
                       or provenance.get('synthetic_point_count', 0)
                       or provenance.get('geometry_completion')):
        raise ValueError('synthetic_scene_geometry_unsupported:reobserve_required')


def _validate_held_box(points, provenance, identifier, generation):
    """The service expects eight corners in binary XYZ order in the grasp frame."""
    from ..perception.geometry.object_obb import valid_obb_cameras

    if (not isinstance(provenance, dict) or provenance.get('instance_id') != identifier
            or not valid_obb_cameras(provenance.get('source'), provenance)
            or not provenance.get('reference_observation_id') or provenance.get('reference_generation') != generation
            or points.shape != (8, 3) or not np.isfinite(points).all() or provenance.get('point_count') != 8):
        raise ValueError('invalid_obb_attachment_binding')
    edges = points[[4, 2, 1]] - points[0]
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 0):
        raise ValueError('invalid_obb_attachment_extent')
    axes = edges / lengths[:, None]
    bits = np.indices((2, 2, 2)).reshape(3, 8).T
    if (not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(points[0] + bits @ edges, points, atol=1e-6, rtol=0)):
        raise ValueError('invalid_obb_attachment_corners')


def held_geometry_points(holding):
    """Return the bound measured support geometry in the tool frame."""
    if holding.get('cad_tool') is not None:
        return cad_geometry_points(holding)
    points = np.asarray(holding['points_tool_m'], float)
    _validate_held_box(points, holding.get('measurement_provenance'), holding['instance_id'], holding['generation'])
    return points


@lru_cache(maxsize=8)
def _registered_cad_geometry(asset_id, mesh_key, source_sha256, mesh_sha256):
    """Keep the verified content fixed for a held session, independent of later files."""
    import trimesh

    from ..cad.catalog import CadCatalog

    catalog = CadCatalog.from_file()
    record = catalog.record(asset_id)
    if record['mesh_key'] != mesh_key or record['source_sha256'] != source_sha256:
        raise ValueError('cad_model_binding_changed')
    geometry = catalog.geometry(mesh_key)
    if geometry['asset_id'] != record['asset_id'] or geometry['mesh_sha256'] != mesh_sha256:
        raise ValueError('cad_mesh_binding_changed')
    mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=True)
    # Support vertices are for placement dimensions only. The SDK receives the original mesh.
    geometry['placement_support_vertices_m'] = np.asarray(mesh.convex_hull.vertices).copy()
    return geometry


def _cad_residual(validation, point_count):
    if not isinstance(validation, dict) or validation.get('accepted') is not True:
        raise ValueError('cad_pose_validation_required')
    surface = validation.get('surface', {})
    if validation.get('method') == 'foundationpose_direct':
        if (validation.get('status') != 'accepted_by_policy'
                or validation.get('post_registration_geometry_check') is not False
                or surface.get('full_point_count') != point_count or not surface.get('full_point_sha256')):
            raise ValueError('cad_direct_pose_binding_invalid')
        return 0.  # No measured residual for direct registration.
    residual = surface.get('full_max_residual_m')
    if (surface.get('full_point_count') != point_count or not surface.get('full_point_sha256')
            or type(residual) not in (int, float) or not np.isfinite(residual) or not 0 <= residual <= .1):
        raise ValueError('cad_full_measured_residual_required')
    return float(residual)


def _validate_cad_tool(cad, *, instance_id, generation, points, provenance):
    from ..robot.frames import points_digest

    if (not isinstance(cad, dict) or cad.get('frame') != 'gripper_front'
            or cad.get('instance_id') != instance_id or cad.get('generation') != generation
            or not isinstance(provenance, dict)
            or cad.get('reference_observation_id') != provenance.get('reference_observation_id')
            or not cad.get('reference_observation_id')
            or cad.get('points_sha256') != points_digest(points)):
        raise ValueError('cad_holding_measurement_binding_changed')
    _cad_residual(cad.get('pose_validation'), len(points))
    rigid_matrix(cad['T_tool_object'])
    return _registered_cad_geometry(cad['asset_id'], cad['mesh_key'], cad['source_sha256'], cad['mesh_sha256'])


def cad_binding_in_tool(target, observation, tcp, points_tool):
    """Bind a currently validated CAD pose without replacing measured evidence."""
    from ..robot.frames import points_digest

    cad = target['cad']
    if (not isinstance(cad, dict) or cad.get('instance_id') != target['id']
            or cad.get('observation_id') != observation['observation_id']
            or cad.get('generation') != observation['generation']):
        raise ValueError('cad_registration_stale')
    points = np.asarray(target['points_world_m'], float)
    validation = deepcopy(cad.get('pose_validation') or {})
    if validation.get('surface', {}).get('full_point_sha256') != points_digest(points):
        raise ValueError('cad_residual_measurement_binding_changed')
    geometry = _registered_cad_geometry(
        cad['asset_id'], cad['mesh_key'], cad['source_sha256'], cad['mesh_sha256'])
    pose = rigid_matrix(cad['T_world_object'])
    expected = rigid_matrix(cad['T_world_source']) @ geometry['T_source_canonical_m']
    if not np.allclose(expected, pose, atol=1e-6, rtol=0):
        raise ValueError('cad_pose_frame_mismatch')
    if validation.get('method') == 'foundationpose_with_measured_bin_floor':
        import trimesh

        mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=False)
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        validation['surface']['full_max_residual_m'] = max(float(mesh.nearest.on_surface(chunk)[1].max())
            for chunk in np.array_split(local, max(1, (len(local) + 255) // 256)))
    _cad_residual(validation, len(points))
    return {key: cad[key] for key in ('asset_id', 'mesh_key', 'source_sha256', 'mesh_sha256')} | {
        'frame': 'gripper_front', 'instance_id': target['id'], 'generation': observation['generation'],
        'reference_observation_id': observation['observation_id'],
        'placement_geometry_source': 'cad_convex_hull_support_vertices',
        'T_tool_object': (np.linalg.inv(rigid_matrix(tcp)) @ pose).tolist(),
        'points_sha256': points_digest(points_tool), 'pose_validation': validation}


def cad_geometry_points(holding):
    """CAD support vertices with the full model's exact convex footprint/extrema."""
    cad = holding['cad_tool']
    geometry = _validate_cad_tool(cad, instance_id=holding['instance_id'],
        generation=holding['generation'], points=holding['points_tool_m'],
        provenance=holding.get('measurement_provenance'))
    transform = rigid_matrix(cad['T_tool_object'])
    return geometry['placement_support_vertices_m'] @ transform[:3, :3].T + transform[:3, 3]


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
