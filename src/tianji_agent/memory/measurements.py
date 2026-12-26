"""Bind the registered physical instance to its measured pose and point source."""
from copy import deepcopy

import numpy as np

from ..perception.geometry.observation_geometry import measured_position
from .contracts import ObjectObservation, PositionMeasurement
from .objects import restored_object_record
from .references import bound_identity_coverage_source


def measurement_reference(measured, observation):
    """Persist the pose/source fingerprint; raw RGBD and masks stay in their database tables."""
    import hashlib
    import json

    points = np.asarray(measured.get('points_world_m', []), dtype=np.float64)
    camera_id = measured['measurement_camera_selection']['selected_camera_id']
    reference = {'observation_id': observation['observation_id'], 'generation': observation['generation'],
                 'capture_time_s': observation['views'][camera_id]['capture_time'], 'camera_id': camera_id,
                 'points_sha256': hashlib.sha256(points.tobytes()).hexdigest(),
                 'point_count': len(points), 'cad': measured.get('cad'), 'obb': measured.get('obb')}
    if measured.get('local_geometry_change'):
        reference['local_geometry_change'] = measured['local_geometry_change']
    return json.loads(json.dumps(reference, default=lambda value: value.tolist(), allow_nan=False))


def table_reference(table):
    return {'observation_id': table['measurement_observation_id'], 'generation': table['measurement_generation'],
            'camera_id': table['surface_height_camera_id'], 'capture_time_s': table['capture_time_s'],
            'table': deepcopy(table)}


def observation_update(observation, existing):
    entities = deepcopy(existing)
    for identifier, entity in observation.get('scene_entities', {}).items():
        if identifier not in entities:
            entities[identifier] = deepcopy(entity)
    positions = {}
    visible = set()
    evidence = observation.get('visual_identity', {}).get('evidence', {})
    if bound_identity_coverage_source(observation):
        for group_id, identifier in evidence.get('committed_group_ids', {}).items():
            proposal = (entities.get(identifier) or {}).get('current_identity_proposal') or {}
            if (proposal.get('source') in {'confirmed_rgbd_group', 'responses_scene_assignment'} and proposal.get('group_id') == group_id
                    and proposal.get('observation_id') == observation['observation_id']
                    and proposal.get('generation') == observation['generation'] and proposal.get('boxes')):
                visible.add(identifier)
    for key, table in observation.get('demo_tables', {}).get('tables', {}).items():
        if key in entities and table.get('measurement_observation_id') == observation['observation_id']:
            entities[key]['geometry_reference'] = table_reference(table)
    for obj in observation['objects']:
        identifier = obj['id']
        if not identifier.isascii() or not identifier.isdecimal():
            continue  # Configured regions have their own spatial configuration.
        entity = entities.get(identifier, {})
        for key in ('id', 'kind', 'color'):
            if key in obj:
                entity.setdefault(key, deepcopy(obj[key]))
        if 'roles' not in entity:
            entity['roles'] = ['container', 'collision'] if obj['kind'] == 'bin' else ['collision']
        if 'segmentation_query' not in entity and obj.get('segmentation_prompt'):
            entity['segmentation_query'] = {
                'kind': obj['kind'], 'color': obj.get('color', 'unknown'), 'prompt': obj['segmentation_prompt']}
        entity['geometry_reference'] = measurement_reference(obj, observation)
        entities[identifier] = entity
        visible.add(identifier)
        position = measured_position(obj)
        if position is not None:
            measurement = entity.get('last_position_measurement') or {}
            extent = (measurement.get('visible_extent_world_m')
                      if measurement.get('observation_id') == observation['observation_id'] else None)
            positions[identifier] = PositionMeasurement(observation_id=observation['observation_id'],
                capture_time_s=observation.get('time'),
                position_world_m=tuple(position.tolist()), visible_extent_world_m=extent, source=obj.get('position_source', 'rgbd_visible_surface'))
    return ObjectObservation(observation_id=observation['observation_id'],
        entities=tuple(restored_object_record(entity) for key, entity in entities.items()
                       if key.isascii() and key.isdecimal()),
        visible_ids=tuple(sorted(visible)), positions=positions, searched_ids=evidence.get('searched_ids'))
