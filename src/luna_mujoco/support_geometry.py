"""Measure one requested physical relation in a single registered RGBD observation."""
import numpy as np
from scipy.spatial import cKDTree

from .geometry import rigid_matrix
from .memory_reference import bound_identity_coverage_source
from .object_obb import current_object_obb
from .observation_geometry import SUPPORT_HEIGHT_TOLERANCE_M
from .placement import _region_hull, box_corners, region_contains_xy
from .robot_skills.placement_resolution import digest


def registered_cad_bounds(cad, subject_id, capture):
    """Expose current model geometry separately from the visible surface samples."""
    shape = cad.get('shape_bounds')
    if shape is None:
        return {}  # Older observations did not publish complete shape bounds.
    validation = cad.get('pose_validation', {})
    direct = (validation.get('status') == 'accepted_by_policy'
              and validation.get('method') == 'foundationpose_direct')
    lower = np.asarray(shape.get('minimum_world_m', []), dtype=float)
    upper = np.asarray(shape.get('maximum_world_m', []), dtype=float)
    tolerance = None if direct else validation.get('surface', {}).get('tolerance_m')
    if not direct and (type(tolerance) not in (int, float)
                       or not np.isfinite(tolerance) or not 0 < tolerance <= .05):
        raise ValueError('observed_support_cad_geometry_invalid')
    if (cad.get('instance_id') != subject_id
            or any(cad.get(key) != capture.get(key) for key in ('observation_id', 'generation'))
            or (not direct and validation.get('status') != 'validated') or validation.get('accepted') is not True
            or not cad.get('mesh_sha256') or shape.get('mesh_sha256') != cad['mesh_sha256']
            or not np.array_equal(shape.get('T_world_object'), cad.get('T_world_object'))
            or lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or np.any(upper <= lower)):
        raise ValueError('observed_support_cad_geometry_invalid')
    return {'mesh_sha256': cad['mesh_sha256'], 'bounds_world_m': [lower.tolist(), upper.tolist()]}


def current_bin_interior(observation, support):
    from .cad_paths import cad_resource_root
    from .cad_placement_region import catalog_bin_interior

    cad = support.get('cad') or {}
    if support.get('kind') != 'bin' or not cad:
        return None
    if not registered_cad_bounds(cad, support['id'], observation):
        raise ValueError('current_cad_bounds_missing')
    interior = catalog_bin_interior(cad_resource_root(), cad['asset_id'], cad['mesh_key'], cad['mesh_sha256'])
    if interior is None:
        return None
    object_from_floor, polygon, rim_height = interior
    world_from_floor = rigid_matrix(cad['T_world_object']) @ object_from_floor
    if world_from_floor[2, 2] <= 0:
        raise ValueError('container_floor_not_upward')
    return world_from_floor, polygon, rim_height


def bin_floor_coordinates(points, world_from_floor):
    """Return coordinates in the box and the world Z of its floor beneath each point."""
    local = (points - world_from_floor[:3, 3]) @ world_from_floor[:3, :3]
    heights = points[:, 2] - local[:, 2] / world_from_floor[2, 2]
    return local, heights


def _shape_vertices(observation, target):
    if target.get('cad'):
        return np.asarray(target['cad']['shape_bounds'].get('hull_vertices_world_m', []))
    box = current_object_obb(observation, target)
    return box_corners(box['T_world_obb'], box['dimensions_m'])


def _shape(observation, obj):
    if obj.get('cad'):
        model = registered_cad_bounds(obj['cad'], obj['id'], observation)
        if not model:
            raise ValueError('current_cad_bounds_missing')
        lower, upper = model['bounds_world_m']
        footprint = obj['cad']['shape_bounds']['footprint_world_xy_m']
        return footprint, lower[2], upper[2], 'registered_cad', 0.
    box = current_object_obb(observation, obj)
    margin = float(box['measurement_uncertainty_m'])
    corners = _shape_vertices(observation, obj)
    return corners[:, :2], float(corners[:, 2].min()), float(corners[:, 2].max()), 'measured_obb', margin


def _footprints(target, support, margin):
    a, b = _region_hull(target), _region_hull(support)
    axy, bxy = a.points[a.vertices], b.points[b.vertices]
    # The normals of both convex polygons cover every separating axis, including
    # an edge crossing with no corner of either polygon inside the other.
    for hull, other in ((a, bxy), (b, axy)):
        distances = other @ hull.equations[:, :2].T + hull.equations[:, 2]
        if np.any(distances.min(axis=0) > margin):
            return 'separate'
    return 'inside' if region_contains_xy(axy, bxy).all() else 'boundary'


def _measure(observation, target_id, support_id, relation):
    from .observed_landing import current_table_surface
    from .robot_skills.placement_zone import measured_object_region

    obs_id, generation = observation['observation_id'], observation['generation']
    if not obs_id or generation is None or target_id == support_id:
        raise ValueError('current_distinct_instances_required')
    coverage = observation.get('visual_identity', {}).get('identity_coverage', {})
    accepted = coverage.get('accepted_entity_ids', ())
    if (coverage.get('observation_id') != obs_id or not bound_identity_coverage_source(observation)
            or target_id not in accepted):
        raise ValueError('current_target_identity_missing')
    objects = {obj['id']: obj for obj in observation['objects']}
    target = objects[target_id]
    provenance = target.get('observation_provenance', {})
    if any(provenance.get(k) != observation[k] for k in ('observation_id', 'generation')):
        raise ValueError('target_measurement_stale')
    footprint, bottom, top, source, margin = _shape(observation, target)
    table = current_table_surface(observation, support_id)
    rim, samples, world_floor = None, None, None
    surface_capture = obs_id
    if relation == 'on' and table:
        from .demo_geometry import table_height_at
        vertices = _shape_vertices(observation, target)
        if vertices.size:
            heights = table_height_at(table, vertices[:, :2])
            closest = np.argmin(vertices[:, 2] - heights)
            bottom, surface = float(vertices[closest, 2]), float(heights[closest])
        elif not np.allclose(table.get('normal', [0, 0, 1])[:2], 0., atol=1.e-6):
            raise ValueError('current_cad_support_vertices_missing')
        else:
            surface = float(table_height_at(table, np.asarray(footprint).mean(axis=0)))
        polygon = table['surface_polygon_world_xy_m']
        surface_capture = table.get('measurement_observation_id', obs_id)
        basis = 'measured_table_plane'
    else:
        if support_id not in accepted:
            raise ValueError('current_support_identity_missing')
        support = objects[support_id]
        if any(support.get('observation_provenance', {}).get(k) != observation[k]
               for k in ('observation_id', 'generation')):
            raise ValueError('support_measurement_stale')
        if relation == 'in':
            interior = current_bin_interior(observation, support)
            vertices = _shape_vertices(observation, target) if interior is not None else np.empty(0)
            if interior is not None and vertices.size:
                frame, polygon, rim = interior
                local, floor_heights = bin_floor_coordinates(vertices, frame)
                footprint = local[:, :2]
                lowest = np.argmin(local[:, 2])
                bottom, top = float(local[lowest, 2]), float(local[:, 2].max())
                surface = 0.
                world_floor = float(floor_heights[lowest])
            else:
                ref = support.get('placement_reference') or {}
                if (support['kind'] != 'bin' or ref.get('source') != 'validated_cad_support_plane'
                        or ref.get('support_entity_id') != support_id or ref.get('observation_id') != obs_id
                        or ref.get('generation') != generation):
                    raise ValueError('current_box_interior_missing')
                model = registered_cad_bounds(support.get('cad') or {}, support_id, observation)
                rim = model['bounds_world_m'][1][2]
                surface = ref['floor_z_m']
                polygon = ref.get('measured_container_polygon_world_xy_m', ref['region_measurement']['polygon_world_xy_m'])
            basis = 'registered_cad_interior'
        elif relation == 'on':
            ref = measured_object_region(observation, support_id)['placement_reference']
            surface, polygon = ref['floor_z_m'], ref['region_polygon_world_xy_m']
            samples = np.asarray(ref['measured_support_xy_m'])
            basis = 'measured_object_top'
        else:
            raise ValueError('unsupported_physical_relation')
    if not np.isfinite([bottom, top, surface, margin]).all() or margin < 0:
        raise ValueError('invalid_relation_dimensions')
    if rim is not None and (not np.isfinite(rim) or rim <= surface):
        raise ValueError('invalid_box_height')
    xy = _footprints(footprint, polygon, margin)
    tolerance = SUPPORT_HEIGHT_TOLERANCE_M + margin
    gap = float(bottom - surface)
    facts = {'target_geometry': source, 'support_geometry': basis, 'footprint': xy,
             'bottom_minus_surface_m': gap, 'surface_height_m': float(surface),
             'height_tolerance_m': tolerance, 'support_plane_observation_id': surface_capture,
             'current_support_check_observation_id': obs_id}
    if world_floor is not None:
        facts.update(surface_height_m=world_floor, height_frame='registered_bin_floor_normal')
    if rim is not None:
        facts['rim_minus_bottom_m'] = float(rim - bottom)
    if xy == 'separate' or top < surface - tolerance:
        return {**facts, 'status': 'no', 'reason': 'outside_support_extent'}
    if relation == 'in':
        if xy == 'inside' and gap >= -tolerance and rim - bottom > tolerance:
            return {**facts, 'status': 'yes', 'reason': 'footprint_inside_and_bottom_within_box_height'}
        if source == 'registered_cad' and (bottom > rim + tolerance or gap < -tolerance):
            return {**facts, 'status': 'no', 'reason': 'outside_box_height'}
    else:
        if samples is not None:
            # A projection of a raised part of a CAD model can overlap the support.
            # Look for measured target surface at the height of the measured top.
            near = np.asarray(target.get('points_world_m', []), float)
            contact = False
            if near.ndim == 2 and near.shape[1] == 3 and len(samples):
                bottom_points = near[np.abs(near[:, 2] - surface) <= tolerance, :2]
                if len(bottom_points):
                    distances, _ = cKDTree(samples).query(bottom_points, k=1)
                    contact = bool(np.any(distances <= ref['support_sample_distance_m']))
        else:
            # A measured table is a continuous surface; allow measured overhang.
            points = np.asarray(target.get('points_world_m', []))
            contact = xy == 'inside' or (points.ndim == 2 and points.shape[1] == 3
                and region_contains_xy(points[np.abs(points[:, 2]-surface) <= tolerance, :2], polygon).any())
        if contact and abs(gap) <= tolerance:
            return {**facts, 'status': 'yes', 'reason': 'overlapping_surface_at_object_bottom'}
        if source == 'registered_cad' and abs(gap) > tolerance:
            return {**facts, 'status': 'no', 'reason': 'bottom_separated_from_surface'}
    return {**facts, 'status': 'unknown', 'reason': 'contact_or_boundary_unresolved'}


def measured_relation(observation, target_id, support_id, relation):
    proof = {'source': 'measured_rgbd_geometry', 'target_id': target_id, 'support_entity_id': support_id,
             'relation': relation, 'generation': observation.get('generation'),
             'observation_id': observation.get('observation_id')}
    try:
        proof.update(_measure(observation, target_id, support_id, relation))
    except (KeyError, OSError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        proof.update(status='unknown', reason=str(error))
    proof['measurement_digest'] = digest(proof)
    return proof
