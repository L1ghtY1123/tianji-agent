"""Measured TCP-frame carrying geometry and scoped collision configuration."""

import hashlib
import json
import xml.etree.ElementTree as ET
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property, lru_cache
from threading import Lock

import numpy as np

from .collision_objects import OBB_SOURCES, valid_obb_cameras
from .geometry import TCP_FRAMES, front_tcp_offset, rigid_matrix

# Keep the existing transport bound compatible with accepted payloads. New
# held bindings use registered CAD or the measured oriented box corners. Sphere budgeting never trims source geometry.
MAX_CARRYING_POINTS = 2 * 3 * 640 * 480
DEFAULT_CARRYING_SPHERES = 24
MAX_CARRYING_SPHERES = 31
_GEOMETRY_CACHE_LIMIT = 32
_geometry_cache = OrderedDict()
_geometry_cache_lock = Lock()


def held_collision_binding(holding, scene, arm, target_id):
    """Project the held-session evidence into the collision service contract."""
    if holding.get('frame') != 'gripper_front':
        raise ValueError('holding_tcp_frame_mismatch: fresh gripper_front measurement required')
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
    return binding


@dataclass(frozen=True)
class CarryingBinding:
    arm: str
    owner_id: str
    observation_id: str
    generation: int
    scene_token: str
    instance_id: str
    frame: str
    state: str
    points_tool_m: tuple
    uncertainty_m: float
    coverage: float | None = None
    measurement_provenance: dict | None = None
    voxel_size_m: float = .01
    margin_m: float = .001
    sphere_budget: int = DEFAULT_CARRYING_SPHERES
    cad_tool: dict | None = None

    @cached_property
    def _geometry_key(self):
        # Validated bindings own immutable tuples. Hash the cloud once per
        # binding, not once for every placement yaw or collision check.
        points = np.asarray(self.points_tool_m, dtype="<f8")
        digest = hashlib.sha256(points.tobytes()).digest()
        measured_count = (self.measurement_provenance or {}).get("measured_point_count", len(points))
        cad_key = json.dumps(self.cad_tool, sort_keys=True, allow_nan=False)
        source = (self.measurement_provenance or {}).get('source')
        return digest, self.voxel_size_m, self.margin_m, self.uncertainty_m, measured_count, source, cad_key

    @classmethod
    def from_mapping(cls, payload, *, scene, arm):
        if not isinstance(payload, dict):
            raise TypeError("carrying_binding must contain measured holding evidence")
        # Old stored bindings use voxel_size_m for a spatial-split stop size.
        # It is not a voxel grid; accept the accurately named public parameter.
        if "minimum_partition_size_m" in payload:
            payload = dict(payload)
            partition = payload.pop("minimum_partition_size_m")
            if "voxel_size_m" in payload and payload["voxel_size_m"] != partition:
                raise ValueError("conflicting attachment partition sizes")
            payload["voxel_size_m"] = partition
        required = set(cls.__dataclass_fields__) - {"coverage", "measurement_provenance", "voxel_size_m", "margin_m", "sphere_budget", "cad_tool"}
        if not required.issubset(payload) or set(payload) - set(cls.__dataclass_fields__):
            raise ValueError("carrying_binding fields are invalid")
        if arm not in ("A", "B") or payload["arm"] != arm:
            raise ValueError("carrying arm does not match request")
        for name in ("owner_id", "observation_id", "scene_token", "instance_id"):
            if not isinstance(payload[name], str) or not payload[name]:
                raise ValueError(f"carrying {name} must be nonempty")
        if type(payload["generation"]) is not int or payload["generation"] < 0:
            raise ValueError("carrying generation is invalid")
        for field in ("scene_token", "observation_id", "generation"):
            if payload[field] != scene.get(field):
                raise ValueError(f"carrying {field} is stale")
        if payload["instance_id"] != scene.get("target_id"):
            raise ValueError("carrying selected instance changed")
        if payload["frame"] != "gripper_front" or payload["state"] not in ("held", "preflight"):
            raise ValueError("carrying must be held or preflight in the gripper_front TCP frame")
        points = np.asarray(payload["points_tool_m"], dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= MAX_CARRYING_POINTS
                or not np.isfinite(points).all()):
            raise ValueError("carrying requires finite measured tool points")
        uncertainty = float(payload["uncertainty_m"])
        coverage = None if payload.get("coverage") is None else float(payload["coverage"])
        if not np.isfinite(uncertainty) or not 0 <= uncertainty <= .1 or (coverage is not None and (not np.isfinite(coverage) or not 0 < coverage <= 1)):
            raise ValueError("carrying uncertainty or coverage is invalid")
        if np.max(np.ptp(points, axis=0)) <= 0 or np.max(np.abs(points)) > 1:
            raise ValueError("carrying measured envelope is empty or out of bounds")
        if payload.get('cad_tool') is not None:
            _validate_cad_tool(payload['cad_tool'], instance_id=payload['instance_id'],
                generation=payload['generation'], points=points, provenance=payload.get('measurement_provenance'))
            payload = payload | {'cad_tool': deepcopy(payload['cad_tool'])}
        provenance = payload.get("measurement_provenance")
        expected_source = 'registered_rgbd_visible_surface'
        if not payload.get('cad_tool'):
            expected_source = (provenance or {}).get('source')
            if expected_source in OBB_SOURCES:
                obb_edges(points, provenance, payload['instance_id'], payload['generation'])
            else:
                require_tsdf_carrying_provenance(provenance, len(points), payload['instance_id'])
        if provenance is not None:
            require_measured_carrying_provenance(provenance)
            if (not isinstance(provenance, dict)
                    or provenance.get("source") != expected_source
                    or provenance.get("point_count") != len(points)):
                raise ValueError("carrying measurement provenance must match geometry points")
        voxel_size = float(payload.get("voxel_size_m", .01))
        margin = float(payload.get("margin_m", .001))
        budget = payload.get("sphere_budget", DEFAULT_CARRYING_SPHERES)
        if (not np.isfinite([voxel_size, margin]).all() or not .001 <= voxel_size <= .05
                or not 0 <= margin <= .03 or type(budget) is not int or not 1 <= budget <= MAX_CARRYING_SPHERES):
            raise ValueError("attachment partition size, margin or sphere budget is invalid")
        return cls(**(payload | {"points_tool_m": tuple(map(tuple, points.tolist())),
                                 "uncertainty_m": uncertainty, "coverage": coverage,
                                 "voxel_size_m": voxel_size, "margin_m": margin, "sphere_budget": budget}))


def require_measured_carrying_provenance(provenance):
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError('carrying measurement provenance must be an object')
    if provenance and (provenance.get('source') == 'registered_rgbd_surface_with_explicit_height_completion'
                       or provenance.get('synthetic_point_count', 0)
                       or provenance.get('geometry_completion')):
        raise ValueError('synthetic_scene_geometry_unsupported:reobserve_required')


def require_tsdf_carrying_provenance(provenance, point_count, instance_id):
    if (not isinstance(provenance, dict) or provenance.get('source') != 'curobov2fast_tsdf_surface_voxels'
            or provenance.get('instance_id') != instance_id
            or not provenance.get('reference_observation_id')
            or type(provenance.get('reference_generation')) is not int
            or provenance.get('point_count') != point_count
            or provenance.get('surface_voxel_count', 0) * 8 != point_count):
        raise ValueError('attachment_requires_bound_tsdf_surface_voxels')
    size = float(provenance.get('tsdf_voxel_size_m', 0))
    if not np.isfinite(size) or size <= 0:
        raise ValueError('attachment_requires_tsdf_voxel_size')


def obb_edges(points, provenance, identifier, generation):
    """Validate all eight ordered tool-frame corners of the bound rigid box."""
    if (points.shape != (8, 3) or not np.isfinite(points).all()
            or provenance.get('instance_id') != identifier or not provenance.get('reference_observation_id')
            or provenance.get('reference_generation') != generation or provenance.get('point_count') != 8
            or not valid_obb_cameras(provenance.get('source'), provenance)):
        raise ValueError('invalid_obb_attachment_binding')
    edges = points[[4, 2, 1]] - points[0]
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 0):
        raise ValueError('invalid_obb_attachment_extent')
    axes = edges / lengths[:, None]
    # box_corners() enumerates binary XYZ in this order in both frames.
    bits = np.indices((2, 2, 2)).reshape(3, 8).T
    if (not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0)
            or not np.allclose(points[0] + bits @ edges, points, atol=1e-6, rtol=0)):
        raise ValueError('invalid_obb_attachment_corners')
    return edges


def _obb_cover(binding, points, budget):
    edges = obb_edges(points, binding.measurement_provenance, binding.instance_id, binding.generation)
    lengths = np.linalg.norm(edges, axis=1)
    divisions = np.ones(3, dtype=int)
    while True:
        choices = [axis for axis in range(3) if divisions.prod() // divisions[axis] * (divisions[axis] + 1) <= budget]
        if not choices:
            break
        axis = max(choices, key=lambda i: lengths[i] / divisions[i])
        divisions[axis] += 1
    fractions = (np.indices(tuple(divisions)).reshape(3, -1).T + .5) / divisions
    centers = points[0] + fractions @ edges
    # Each ball circumscribes a whole sub-box. The box already includes depth uncertainty.
    radius = float(np.linalg.norm(lengths / divisions) / 2 + binding.margin_m)
    spheres = [[*center.tolist(), radius] for center in centers]
    return {'spheres': spheres, 'sphere_count': len(spheres), 'sphere_budget': budget,
            'geometry_source': binding.measurement_provenance['source'], 'geometry_coverage': 'entire_oriented_box',
            'fit_method': 'subbox_circumspheres', 'subdivisions': divisions.tolist(),
            'margin_m': binding.margin_m, 'measurement_uncertainty_m': binding.uncertainty_m}


def held_geometry_points(holding):
    """Return the bound measured support geometry in the tool frame."""
    if holding.get('cad_tool') is not None:
        return cad_geometry_points(holding)
    points = np.asarray(holding['points_tool_m'], float)
    provenance = holding.get('measurement_provenance') or {}
    if provenance.get('source') in OBB_SOURCES:
        obb_edges(points, provenance, holding['instance_id'], holding['generation'])
    else:
        require_tsdf_carrying_provenance(provenance, len(points), holding['instance_id'])
    return points


@lru_cache(maxsize=8)
def _registered_cad_geometry(asset_id, mesh_key, source_sha256, mesh_sha256):
    """Keep the verified content fixed for a held session, independent of later files."""
    import trimesh

    from .cad_perception import CadCatalog

    catalog = CadCatalog.from_file()
    record = catalog.record(asset_id)
    if record['mesh_key'] != mesh_key or record['source_sha256'] != source_sha256:
        raise ValueError('cad_model_binding_changed')
    geometry = catalog.geometry(mesh_key)
    if geometry['asset_id'] != record['asset_id'] or geometry['mesh_sha256'] != mesh_sha256:
        raise ValueError('cad_mesh_binding_changed')
    mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=True)
    watertight = bool(mesh.is_watertight)
    # An open visual asset has no proven interior. Its convex hull is a declared
    # conservative collision volume; the authored CAD asset itself stays intact.
    volume_mesh = mesh if watertight else mesh.convex_hull
    if not volume_mesh.is_watertight or abs(float(volume_mesh.volume)) <= 1e-12:
        raise ValueError('cad_closed_collision_volume_required')
    # Hull support vertices retain every linear extremum and convex footprint;
    # placement never needs the STL's duplicate interior/surface vertices.
    hull = mesh.convex_hull if watertight else volume_mesh
    geometry['placement_support_vertices_m'] = np.asarray(hull.vertices).copy()
    return geometry, np.asarray(volume_mesh.vertices), np.asarray(volume_mesh.faces), watertight


def _cad_residual(validation, point_count):
    if not isinstance(validation, dict) or validation.get('accepted') is not True:
        raise ValueError('cad_pose_validation_required')
    surface = validation.get('surface', {})
    if validation.get('method') == 'foundationpose_direct':
        if (validation.get('status') != 'accepted_by_policy'
                or validation.get('post_registration_geometry_check') is not False
                or surface.get('full_point_count') != point_count or not surface.get('full_point_sha256')):
            raise ValueError('cad_direct_pose_binding_invalid')
        return 0.  # No measured residual; ordinary attachment uncertainty/margin still apply.
    residual = surface.get('full_max_residual_m')
    if (surface.get('full_point_count') != point_count or not surface.get('full_point_sha256')
            or type(residual) not in (int, float) or not np.isfinite(residual) or not 0 <= residual <= .1):
        raise ValueError('cad_full_measured_residual_required')
    return float(residual)


def _validate_cad_tool(cad, *, instance_id, generation, points, provenance):
    from .geometry import points_digest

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
    from .geometry import points_digest

    cad = target['cad']
    if (not isinstance(cad, dict) or cad.get('instance_id') != target['id']
            or cad.get('observation_id') != observation['observation_id']
            or cad.get('generation') != observation['generation']):
        raise ValueError('cad_registration_stale')
    points = np.asarray(target['points_world_m'], float)
    validation = deepcopy(cad.get('pose_validation') or {})
    if validation.get('surface', {}).get('full_point_sha256') != points_digest(points):
        raise ValueError('cad_residual_measurement_binding_changed')
    geometry, _, _, _ = _registered_cad_geometry(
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
    geometry, _, _, _ = _validate_cad_tool(cad, instance_id=holding['instance_id'],
        generation=holding['generation'], points=holding['points_tool_m'],
        provenance=holding.get('measurement_provenance'))
    transform = rigid_matrix(cad['T_tool_object'])
    return geometry['placement_support_vertices_m'] @ transform[:3, :3].T + transform[:3, 3]


def _cad_covering_geometry(binding, maximum_spheres):
    cad = binding.cad_tool
    _, vertices, faces, watertight = _registered_cad_geometry(
        cad['asset_id'], cad['mesh_key'], cad['source_sha256'], cad['mesh_sha256'])
    transform = rigid_matrix(cad['T_tool_object'])
    residual = _cad_residual(cad['pose_validation'], len(binding.points_tool_m))
    padding = max(binding.uncertainty_m, residual) + binding.margin_m
    fit = {'fit_method': 'cad_triangle_anchor_tetrahedra_cover'}
    if not watertight:
        from .cad_attachment import convex_volume_spheres

        # The existing declared hull volume still encloses every CAD component.
        # Local cells avoid making every sphere span back to one global anchor.
        spheres, fit = convex_volume_spheres(vertices, maximum_spheres=maximum_spheres,
            minimum_size_m=binding.voxel_size_m, padding_m=padding, transform=transform)
    else:
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        anchor = vertices.mean(axis=0)
        centroids = vertices[faces].mean(axis=1)
        groups = [np.arange(len(faces))]
        while len(groups) < maximum_spheres:
            widths = [float(np.ptp(centroids[indices], axis=0).max()) for indices in groups]
            index = int(np.argmax(widths))
            if widths[index] <= binding.voxel_size_m:
                break
            indices = groups[index]
            centers = centroids[indices]
            axis = int(np.argmax(np.ptp(centers, axis=0)))
            middle = (centers[:, axis].min() + centers[:, axis].max()) / 2
            left = centers[:, axis] < middle
            groups[index:index + 1] = [indices[left], indices[~left]]
        spheres = []
        for indices in groups:
            # Convex balls cover each complete anchor-to-face tetrahedron.
            points = np.vstack([vertices[np.unique(faces[indices])], anchor])
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            radius = float(np.linalg.norm(points - center, axis=1).max()) + padding
            spheres.append([*center.tolist(), max(.002, radius)])
    # The residual is measured in world space. A near-rigid float32 TCP inverse
    # may scale it slightly; verify actual measured coverage instead of assuming.
    direct = cad['pose_validation'].get('method') == 'foundationpose_direct'
    measured = np.empty((0, 3)) if direct else np.asarray(binding.points_tool_m)
    balls = np.asarray(spheres)
    for start in range(0, len(measured), 4096):
        points = measured[start:start + 4096]
        gaps = np.linalg.norm(points[:, None] - balls[None, :, :3], axis=-1) - balls[None, :, 3]
        if np.any(gaps.min(axis=1) > -binding.margin_m + 1e-8):
            raise ValueError('cad_attachment_does_not_cover_observed_points')
    return {'spheres': spheres, 'sphere_count': len(spheres), 'sphere_budget': maximum_spheres,
        'geometry_source': 'registered_cad', 'asset_id': cad['asset_id'],
        'mesh_sha256': cad['mesh_sha256'], 'source_mesh_watertight': watertight,
        **fit,
        'covers_model_volume': True, 'fills_concavities': True,
        'minimum_partition_size_m': binding.voxel_size_m, 'margin_m': binding.margin_m,
        'measurement_uncertainty_m': binding.uncertainty_m,
        'verified_surface_residual_max_m': None if direct else residual,
        'measured_surface_coverage_checked': not direct, 'geometry_padding_m': padding}


def carrying_spheres(binding, *, maximum_spheres=MAX_CARRYING_SPHERES):
    return carrying_geometry(binding, maximum_spheres=maximum_spheres)["spheres"]


def carrying_geometry(binding, *, maximum_spheres=MAX_CARRYING_SPHERES):
    """Cache the sphere cover of the bound object geometry."""
    require_measured_carrying_provenance(binding.measurement_provenance)
    if type(maximum_spheres) is not int or maximum_spheres < 1:
        raise ValueError("maximum_spheres must be a positive integer")
    maximum_spheres = min(maximum_spheres, binding.sphere_budget, MAX_CARRYING_SPHERES)
    key = binding._geometry_key, maximum_spheres
    with _geometry_cache_lock:
        geometry = _geometry_cache.get(key)
        if geometry is None:
            geometry = _fit_carrying_geometry(binding, maximum_spheres)
            _geometry_cache[key] = geometry
            if len(_geometry_cache) > _GEOMETRY_CACHE_LIMIT:
                _geometry_cache.popitem(last=False)
        _geometry_cache.move_to_end(key)
        return deepcopy(geometry)


def _fit_carrying_geometry(binding, maximum_spheres):
    """At most 30 principal-direction splits, retaining every padded point."""
    if binding.cad_tool is not None:
        return _cad_covering_geometry(binding, maximum_spheres)
    points = np.asarray(binding.points_tool_m, dtype=float)
    if (binding.measurement_provenance or {}).get('source') in OBB_SOURCES:
        return _obb_cover(binding, points, maximum_spheres)
    require_tsdf_carrying_provenance(binding.measurement_provenance, len(points), binding.instance_id)
    cells = points.reshape(-1, 8, 3)
    centers = cells.mean(axis=1)
    groups = [np.arange(len(cells))]
    while len(groups) < maximum_spheres:
        widths = [float(np.ptp(cells[indices].reshape(-1, 3), axis=0).max())
                  if len(indices) > 1 else 0. for indices in groups]
        index = int(np.argmax(widths))
        if widths[index] <= binding.voxel_size_m:
            break
        indices = groups[index]
        local = centers[indices] - centers[indices].mean(axis=0)
        direction = np.linalg.svd(local, full_matrices=False)[2][0]
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        order = np.argsort(np.round(local @ direction, 12), kind='stable')
        middle = len(indices) // 2
        groups[index:index + 1] = [indices[order[:middle]], indices[order[middle:]]]
    spheres = []
    source_counts = []
    for indices in groups:
        # Keep each voxel indivisible. One convex ball covers all its corners,
        # which also covers the whole cell between those corners.
        observed = cells[indices].reshape(-1, 3)
        center = (observed.min(axis=0) + observed.max(axis=0)) * .5
        radius = float(np.linalg.norm(observed - center, axis=1).max())
        mean = observed.mean(axis=0)
        mean_radius = float(np.linalg.norm(observed - mean, axis=1).max())
        if mean_radius < radius:
            center, radius = mean, mean_radius
        radius = max(.002, radius + binding.uncertainty_m + binding.margin_m)
        spheres.append([*center.tolist(), radius])
        source_counts.append({'tsdf_surface_voxels': len(indices), 'voxel_corners': len(observed)})
    return {'spheres': spheres, 'sphere_count': len(spheres), 'sphere_budget': maximum_spheres,
            'geometry_source': 'curobov2fast_tsdf_surface_voxels',
            'geometry_coverage': 'observed_tsdf_surface_voxels_with_uncertainty',
            'minimum_partition_size_m': binding.voxel_size_m,
            'fit_method': 'tsdf_voxel_group_cover',
            'partition_direction_source': 'voxel_centers_principal_component',
            'source_counts_by_sphere': source_counts,
            'margin_m': binding.margin_m, 'measurement_uncertainty_m': binding.uncertainty_m}


def carrying_touch_links(arm):
    """Reviewed owning hand assembly only; TCP also contains the camera bracket.

    These pairs allow grasp/release contact with the carried envelope. They do
    not remove any sphere, world check or ordinary robot self-collision pair.
    Explicit names prevent future cameras/accessories from inheriting contact.
    """
    if arm not in ("A", "B"):
        raise ValueError("carrying touch policy requires arm A or B")
    prefix = "gripL_" if arm == "A" else "gripR_"
    return (prefix + "Base", *(prefix + f"Link{part}_{side}"
                              for part in range(1, 5) for side in ("L", "R")))


def create_carrying_robot_config(robot_config, binding):
    """Derive the SDK's documented fixed extra-link configuration per request."""
    result = deepcopy(robot_config)
    kin = result["robot_cfg"]["kinematics"]
    link = f"jev_carried_object_{binding.arm}"
    tool = "TCP_Link_L" if binding.arm == "A" else "TCP_Link_R"
    kin.setdefault("extra_links", {})[link] = {
        "fixed_transform": [*front_tcp_offset(binding.arm).tolist(), 1, 0, 0, 0], "joint_name": f"jev_carry_joint_{binding.arm}",
        "joint_type": "FIXED", "link_name": link, "parent_link_name": tool,
    }
    # YAML aliases may share collision_link_names with mesh_link_names.
    kin["collision_link_names"] = [*kin["collision_link_names"], link]
    kin["collision_spheres"][link] = [{"center": row[:3], "radius": row[3]} for row in carrying_spheres(binding)]
    buffers = kin.setdefault("collision_sphere_buffer", {})
    if isinstance(buffers, dict):
        buffers[link] = 0.
    kin.setdefault("self_collision_buffer", {})[link] = 0.
    ignored = kin.setdefault("self_collision_ignore", {})
    # An attached envelope is part of its owning hand's contact assembly.
    # TCP/camera, upstream/peer arms and all world geometry remain checked.
    contacts = [name for name in carrying_touch_links(binding.arm) if name in kin["collision_link_names"]]
    ignored[link] = contacts
    for contact in contacts:
        ignored.setdefault(contact, []).append(link)
    return result, link


def validate_phase_request(payload):
    phase = payload.get("phase")
    mode = payload.get("gripper_geometry_mode", "actual")
    if mode not in ("actual", "fixed_open"):
        raise ValueError("unknown gripper_geometry_mode")
    if mode == "fixed_open" and (payload.get("carrying_binding") is not None or phase not in ("open_grasp", "approach_grasp", "grasp", "grasp_closure", "grasp_lift", "close")):
        raise ValueError("fixed_open requires a detached grasp phase")
    if phase not in ("observation", "open_grasp", "approach_grasp", "grasp", "grasp_closure", "grasp_lift", "lift", "approach", "place", "transport", "close", "open", "retreat"):
        raise ValueError("unknown carrying validation phase")
    policy = payload.get("support_contact_policy")
    if policy is not None and (phase != "lift" or policy != "observed_plane_normal_departure"):
        raise ValueError("support contact policy applies only to observed normal lift departure")
    carrying = payload.get("carrying_binding")
    if phase == "observation" and carrying is not None and payload.get('terminal_return') is not True:
        raise ValueError("observation requires detached geometry")
    if phase == "retreat" and carrying is not None:
        raise ValueError("retreat requires detached carrying geometry")
    if phase in ("open_grasp", "approach_grasp", "grasp", "grasp_closure", "grasp_lift") and carrying is not None:
        raise ValueError("grasp phases require detached geometry")
    if phase == 'grasp_lift' and mode != 'fixed_open':
        raise ValueError('grasp lift requires the detached grasp-planning gripper model')
    if phase in ("lift", "approach", "place", "transport", "open") and carrying is None:
        raise ValueError(f"{phase} requires a measured carrying binding")
    if phase == "transport" and carrying.get("state") != "held":
        raise ValueError("transport requires a held carrying binding")
    if phase in ("close", "open", "open_grasp"):
        feedback = payload.get("gripper_joint_positions_rad")
        if not isinstance(feedback, dict) or set(feedback) != {"A", "B"}:
            raise ValueError("gripper driver feedback is required")
        values = [*feedback.values(), payload.get("gripper_start_position_rad"), payload.get("gripper_end_position_rad")]
        try:
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                raise ValueError("gripper driver values must be finite")
        except (ValueError, TypeError) as error:
            raise ValueError("gripper driver values must be finite") from error
    if phase in ("grasp", "close"):
        target_contact_samples(np.eye(4)[None], payload.get("contact_goal_pose_world"))
    if phase == 'grasp_closure' and (len(payload.get('positions_rad', [])) != 1 or mode != 'fixed_open'):
        raise ValueError('closure preflight requires one stationary open-hand pose')
    if "current_joints_rad" in payload:
        current = np.asarray(payload["current_joints_rad"], dtype=float)
        positions = np.asarray(payload.get("positions_rad"), dtype=float)
        suffix = "L" if payload.get("arm") == "A" else "R"
        expected = [f"Joint{i}_{suffix}" for i in range(1, 8)]
        names = payload.get("joint_names")
        if (current.shape != (7,) or not np.isfinite(current).all() or positions.ndim != 2
                or positions.shape[1] != 7 or not len(positions) or not isinstance(names, (list, tuple))
                or len(names) != 7 or set(names) != set(expected)
                or not np.allclose(positions[0, [names.index(name) for name in expected]], current, atol=1e-5, rtol=0)):
            raise ValueError("current_joints_rad must match the first named actual command")
    return phase


def support_gap_m(binding, plane, tool_matrix):
    balls = np.asarray(carrying_spheres(binding))
    matrix = np.asarray(tool_matrix)
    world = balls[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
    table = plane["replacement_cuboid"]
    top = table["pose"][2] + table["dims"][2] / 2
    return float(np.min(world[:, 2] - balls[:, 3]) - top)


def support_prefix_distance(binding, plane, tool_matrix, clearance_m):
    gap = support_gap_m(binding, plane, tool_matrix)
    return 0. if gap > clearance_m else max(0., clearance_m + .003 - gap) / float(plane["normal_xyz"][2])


def support_departure_frame(arm, tool_matrix, normal):
    """Fixed virtual tool whose +Z is the observed world support normal."""
    from scipy.spatial.transform import Rotation
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal), 1.) or normal[2] <= 0:
        raise ValueError("support normal must be a finite upward unit vector")
    tangent = np.array([1., 0, 0])
    tangent -= (tangent @ normal) * normal
    if np.linalg.norm(tangent) < .1:
        tangent = np.array([0., 1., 0]) - normal[1] * normal
    tangent /= np.linalg.norm(tangent)
    world_rotation = np.column_stack((tangent, np.cross(normal, tangent), normal))
    fixed = np.eye(4)
    fixed[:3, :3] = np.asarray(tool_matrix)[:3, :3].T @ world_rotation
    quaternion = Rotation.from_matrix(fixed[:3, :3]).as_quat()
    return {"arm": arm, "link_name": f"jev_support_axis_{arm}",
        "parent_link_name": TCP_FRAMES[arm],
        "fixed_transform": [0., 0., 0., float(quaternion[3]), *quaternion[:3].tolist()],
        "T_tool_frame": fixed.tolist(), "normal_world": normal.tolist()}


def validate_support_goal_projection(start, goal, normal, distance):
    projection = float((np.asarray(goal) - np.asarray(start)) @ np.asarray(normal))
    if not np.isfinite(projection) or projection < distance - 1e-6:
        raise ValueError("lift goal upward support-normal projection does not clear the carried envelope")
    return projection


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




def target_contact_samples(tool_matrices, goal_matrix):
    goal = np.asarray(goal_matrix, dtype=float)
    if (goal.shape != (4, 4) or not np.isfinite(goal).all()
            or not np.allclose(goal[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(goal[:3, :3].T @ goal[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(goal[:3, :3]), 1., atol=1e-5)):
        raise ValueError("grasp contact requires a finite rigid contact_goal_pose_world 4x4 matrix")
    matrices = np.asarray(tool_matrices, dtype=float).reshape(-1, 4, 4)
    distance = np.linalg.norm(matrices[:, :3, 3] - goal[:3, 3], axis=1)
    rotation = matrices[:, :3, :3] @ goal[:3, :3].T
    angle = np.arccos(np.clip((np.trace(rotation, axis1=1, axis2=2) - 1) / 2, -1., 1.))
    return (distance <= .015) & (angle <= np.deg2rad(5))
















def _opening_robot_configs(robot, detached_robot, payload, urdf_path):
    """Check only closed attached and fully open detached endpoint geometry."""
    arm = payload["arm"]
    feedback = payload["gripper_joint_positions_rad"]
    start, end = float(payload["gripper_start_position_rad"]), float(payload["gripper_end_position_rad"])
    if abs(start - float(feedback[arm])) > 1e-9 or end > start + 1e-9:
        raise ValueError("opening driver command differs from measured feedback or closes the hand")
    end_robot = configure_gripper_feedback(detached_robot, {**feedback, arm: end}, urdf_path)
    driver = "gripL_finger_joint" if arm == "A" else "gripR_finger_joint"
    start = robot["robot_cfg"]["kinematics"]["lock_joints"][driver]
    end = end_robot["robot_cfg"]["kinematics"]["lock_joints"][driver]
    proof = {"driver_samples_rad": [start, end], "scope": "closed_attached_and_open_detached_endpoints",
             "continuous_sweep_checked": False, "first_invalid_driver_rad": None,
             "checked_driver_sample_count": 0}
    return [(start, robot, None), (end, end_robot, None)], proof
