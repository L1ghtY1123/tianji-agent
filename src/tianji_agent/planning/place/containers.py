"""Container release geometry. Semantic mode is supplied by the graph binding."""
from copy import deepcopy

import numpy as np


def release_mode(request):
    mode = (request or {}).get('release_mode')
    if mode not in {'surface_setdown', 'container_release'}:
        raise ValueError('placement_release_mode_required')
    return mode


def bind_bin_placement(observation, destination):
    """Project the fixed CAD footprint for planning without changing the measured pose."""
    from ...perception.geometry.support_geometry import current_bin_interior

    interior = current_bin_interior(observation, destination)
    if interior is None:
        raise ValueError('placement_support_geometry_missing:' + destination['id'])
    world_from_floor, xy, rim_height = interior
    boundary = xy @ world_from_floor[:3, :2].T + world_from_floor[:3, 3]
    normal = world_from_floor[:3, 2]
    center = boundary.mean(axis=0)
    floor = float(center[2])
    destination['placement_reference'] = {
        'source': 'registered_cad_support_plane', 'support_entity_id': destination['id'],
        'region_id': 'region:' + destination['id'], 'observation_id': observation['observation_id'],
        'generation': observation['generation'], 'floor_z_m': floor, 'fixed_xy': False,
        'position_world_m': center.tolist(), 'region_polygon_world_xy_m': boundary[:, :2].tolist(),
        'plane': {'normal_world': normal.tolist(), 'point_world_m': center.tolist(),
                  'height_m': floor, 'offset_m': -float(normal @ center)},
        'region_measurement': {'method': 'registered_catalog_support_facet',
            'polygon_world_xyz_m': boundary.tolist(), 'opening_height_m': rim_height,
            'asset_id': destination['cad']['asset_id'], 'mesh_sha256': destination['cad']['mesh_sha256'],
            'observation_id': observation['observation_id'], 'generation': observation['generation']}}


def container_release_reference(destination, scene, observation):
    from ...robot_skills.container_geometry import container_occupied_bounds

    bounds = container_occupied_bounds(destination, scene, observation)
    return {'release_mode': 'container_release',
        'rim_z_m': float(bounds['maximum_world_m'][2]),
        'center_world_xy_m': ((np.asarray(bounds['minimum_world_m'][:2]) + bounds['maximum_world_m'][:2]) / 2).tolist(),
        'rim_provenance': deepcopy(bounds), 'scene_token': scene['scene_token']}
