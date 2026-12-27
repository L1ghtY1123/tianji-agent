"""Container release geometry. Semantic mode is supplied by the graph binding."""
import re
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
    # The measured mesh includes the outer rim. Its highest vertex accounts for bin tilt.
    rim_z = float(destination['cad']['shape_bounds']['maximum_world_m'][2])
    center = boundary.mean(axis=0)
    floor = float(center[2])
    destination['placement_reference'] = {
        'source': 'registered_cad_support_plane', 'support_entity_id': destination['id'],
        'region_id': 'region:' + destination['id'], 'observation_id': observation['observation_id'],
        'generation': observation['generation'], 'floor_z_m': floor, 'rim_z_m': rim_z, 'fixed_xy': False,
        'position_world_m': center.tolist(), 'region_polygon_world_xy_m': boundary[:, :2].tolist(),
        'plane': {'normal_world': normal.tolist(), 'point_world_m': center.tolist(),
                  'height_m': floor, 'offset_m': -float(normal @ center)},
        'region_measurement': {'method': 'registered_catalog_support_facet',
            'polygon_world_xyz_m': boundary.tolist(), 'opening_height_m': rim_height,
            'asset_id': destination['cad']['asset_id'], 'mesh_sha256': destination['cad']['mesh_sha256'],
            'observation_id': observation['observation_id'], 'generation': observation['generation']}}


def _valid_model_container_bounds(layer, scene, identifier, name):
    if (layer.get('kind'), layer.get('source'), layer.get('geometry_source')) not in {
            ('mesh', 'published_cad_mesh_bounds', 'registered_cad'),
            ('cuboid', 'published_cuboid_bounds', 'single_view_depth_obb')}:
        return False
    record = scene.get('object_layers', {}).get('entities', {}).get(identifier, {})
    if (layer.get('instance_id') != identifier or type(layer.get('generation')) is not int
            or layer['generation'] != scene['generation']
            or not isinstance(layer.get('observation_id'), str) or not layer['observation_id']
            or layer.get('observation_id') != record.get('last_observation_id', scene['observation_id'])
            or record.get('status', 'observed') not in {'observed', 'retained'}
            or record.get('last_generation', scene['generation']) != scene['generation']
            or name not in record.get('layer_names', [name])):
        return False
    if layer['geometry_source'] == 'registered_cad':
        return (isinstance(layer.get('asset_id'), str) and bool(layer['asset_id'])
                and all(isinstance(layer.get(key), str) and re.fullmatch('[0-9a-f]{64}', layer[key])
                        for key in ('source_sha256', 'mesh_sha256')))
    return True


def container_occupied_bounds(destination, scene, observation):
    """Use the exact enabled bin's published geometry bounds, never raw mask outliers."""
    header = scene.get('collision_layer_bounds')
    if (not isinstance(header, dict) or not isinstance(header.get('layers'), dict)
            or not isinstance(scene.get('scene_token'), str) or not scene['scene_token']
            or not isinstance(scene.get('observation_id'), str) or not scene['observation_id']
            or type(scene.get('generation')) is not int or scene['generation'] < 0
            or any(header.get(key) != scene.get(key)
                   for key in ('scene_token', 'observation_id', 'generation'))
            or any(observation.get(key) != scene.get(key) for key in ('observation_id', 'generation'))):
        raise ValueError('drop_requires_current_bin_occupancy')
    identifier = destination.get('id')
    if destination.get('kind') != 'bin' or not isinstance(identifier, str) or not identifier:
        raise ValueError('drop_requires_complete_enabled_bin_occupancy')
    name = 'semantic_instance::' + identifier
    if any(layer.startswith(name + '::bin_shell::') for layer in header['layers']):
        raise ValueError('scene_geometry_policy_requires_rebuild:cad_shell')
    layer = header['layers'].get(name, {})
    lower = np.asarray(layer.get('minimum_world_m'), float)
    upper = np.asarray(layer.get('maximum_world_m'), float)
    model = _valid_model_container_bounds(layer, scene, identifier, name)
    if (not model or layer.get('enabled') is not True
            or name in scene.get('disabled_obstacle_names', [])
            or lower.shape != (3,) or upper.shape != (3,)
            or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower)):
        raise ValueError('drop_requires_complete_enabled_bin_occupancy')
    evidence = {'source': 'published_objects_container_occupancy_bounds', 'entity_id': identifier,
        'scene_token': scene['scene_token'], 'observation_id': scene['observation_id'],
        'generation': scene['generation'], 'layer_name': name, 'layer_names': [name],
        'minimum_world_m': lower.tolist(), 'maximum_world_m': upper.tolist(),
        'identity_source': destination.get('identity_source')}
    evidence.update(bounds_source=layer['source'], geometry_source=layer['geometry_source'],
        geometry_observation_id=layer['observation_id'], geometry_kind=layer['kind'])
    evidence.update({key: deepcopy(layer[key]) for key in (
        'asset_id', 'source_sha256', 'mesh_sha256', 'geometry_observation_ids') if key in layer})
    return evidence


def container_release_reference(destination, scene, observation):
    bounds = container_occupied_bounds(destination, scene, observation)
    rim_z = destination['placement_reference']['rim_z_m']
    if not np.isclose(bounds['maximum_world_m'][2], rim_z, rtol=0, atol=1.e-6):
        raise ValueError('drop_requires_current_bin_occupancy')
    return {'release_mode': 'container_release',
        'rim_z_m': rim_z,
        'center_world_xy_m': ((np.asarray(bounds['minimum_world_m'][:2]) + bounds['maximum_world_m'][:2]) / 2).tolist(),
        'rim_provenance': deepcopy(bounds), 'scene_token': scene['scene_token']}
