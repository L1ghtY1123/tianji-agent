"""Container release geometry. Semantic mode is supplied by the graph binding."""
from copy import deepcopy

import numpy as np

from ...robot.frames import TCP_POSITION_TOLERANCE_M


def release_mode(request):
    mode = (request or {}).get('release_mode')
    if mode not in {'surface_setdown', 'container_release'}:
        raise ValueError('placement_release_mode_required')
    return mode


def configure_release_region(destination, settings, *, position=None):
    """Bind the admissible placement region to the registered inner floor of the target container."""
    from ...workcell.named_positions import IN_BOX

    reference = destination['placement_reference']
    support_polygon = reference.setdefault('measured_container_polygon_world_xy_m',
                                          deepcopy(reference['region_polygon_world_xy_m']))
    if (reference.get('source') != 'validated_cad_support_plane'
            or reference.get('support_entity_id') != destination['id']):
        raise ValueError('named_box_position_requires_registered_interior')
    registration = reference.get('region_measurement') or {}
    if (registration.get('observation_id') != reference.get('observation_id')
            or registration.get('generation') != reference.get('generation')):
        raise ValueError('named_box_position_requires_current_cad_pose')
    if position not in (None, IN_BOX):
        raise ValueError('unsupported_box_placement_position')
    polygon = np.asarray(support_polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError('invalid_container_floor_polygon')
    center = ((polygon.min(axis=0) + polygon.max(axis=0)) / 2).tolist()
    reference.pop('named_position', None)
    reference.update(placement_position=IN_BOX, fixed_xy=False, position_world_m=[*center, reference['floor_z_m']],
                     region_polygon_world_xy_m=deepcopy(support_polygon),
                     configured_release_region={'frame': 'box_floor', 'source': 'measured_container_interior'})


def container_release_reference(destination, scene, observation):
    from ...robot_skills.container_geometry import container_occupied_bounds

    bounds = container_occupied_bounds(destination, scene, observation)
    return {'release_mode': 'container_release',
        'rim_z_m': float(bounds['maximum_world_m'][2]),
        'center_world_xy_m': ((np.asarray(bounds['minimum_world_m'][:2]) + bounds['maximum_world_m'][:2]) / 2).tolist(),
        'release_position_tolerance_m': TCP_POSITION_TOLERANCE_M,
        'rim_provenance': deepcopy(bounds), 'scene_token': scene['scene_token']}
