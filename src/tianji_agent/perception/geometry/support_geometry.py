"""Measured support planes and object geometry for motion planning."""
import numpy as np

from ...robot.frames import rigid_matrix
from .object_obb import box_corners, current_object_obb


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


def current_table_surface(observation, support):
    table = observation.get('demo_tables', {}).get('tables', {}).get(support, {})
    if table.get('surface_height_camera_id') != '3':
        return {}
    obs_id = observation['observation_id']
    check = table.get('fixed_surface_check') or {}
    if check.get('observation_id') == obs_id and check.get('generation', table.get('measurement_generation')) == observation['generation']:
        return {**table, **check}
    if (table.get('measurement_generation') == observation['generation']
            and obs_id in (table.get('measurement_observation_id'), table.get('partial_observation_id'))):
        return table
    return {}


def current_bin_interior(observation, support):
    from ...cad.paths import cad_resource_root
    from ...cad.placement_region import catalog_bin_interior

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
