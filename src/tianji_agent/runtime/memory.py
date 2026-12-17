"""Execution adapters for typed memory inputs and detached presentation snapshots."""
from copy import deepcopy

import numpy as np

from ..memory.contracts import (
    GeometryMeasurement,
    GeometryObservation,
    ObjectObservation,
    PositionMeasurement,
)
from ..memory.references import bound_identity_coverage_source
from ..memory.objects import restored_object_record
from ..perception.geometry.observation_geometry import current_table_measurements, measured_position


def measurement_reference(measured, observation):
    """Persist the pose/source fingerprint; raw RGBD and masks stay in their database tables."""
    import hashlib
    import json

    points = np.asarray(measured.get('points_world_m', []), dtype=np.float64)
    reference = {'observation_id': observation['observation_id'], 'generation': observation['generation'],
                 'points_sha256': hashlib.sha256(points.tobytes()).hexdigest(),
                 'point_count': len(points), 'cad': measured.get('cad'), 'obb': measured.get('obb')}
    if measured.get('local_geometry_change'):
        reference['local_geometry_change'] = measured['local_geometry_change']
    return json.loads(json.dumps(reference, default=lambda value: value.tolist(), allow_nan=False))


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


def geometry_update(observation):
    """Project sensor data into the execution layer's current geometry inputs."""
    measured = {}
    for obj in observation['objects']:
        position = measured_position(obj)
        item = {'observation_id': observation['observation_id'], 'geometry_status': 'measured'}
        if position is not None:
            item['position'] = position.tolist()
        measured[obj['id']] = GeometryMeasurement.model_validate(item)
    for identifier, item in current_table_measurements(observation).items():
        measured[identifier] = GeometryMeasurement.model_validate({**item, 'geometry_status': 'measured'})
    return GeometryObservation(observation_id=observation['observation_id'], measurements=measured)


def merge_geometry_measurements(previous, update: GeometryObservation):
    retained = {}
    for identifier, item in previous.items():
        status = 'cached' if item.kind == 'table' else 'missing'
        retained[identifier] = GeometryMeasurement.model_validate(item.model_dump() | {'geometry_status': status})
    return retained | {key: row.model_copy(deep=True) for key, row in update.measurements.items()}


def freeze_scene_observation(observation):
    """Keep the sensor input bound to a collision publication in execution state."""
    result = deepcopy({key: value for key, value in observation.items()
                       if key not in {'object_memory_snapshot', 'scene_entities', 'visual_reference'}})
    for key in ('registered_entities', 'membership', 'progress'):
        result.get('visual_identity', {}).pop(key, None)
    return result


def planning_observation(observation, object_memory, planning_regions):
    """Join current instance metadata to the map's frozen measurement for one skill call."""
    result = deepcopy(observation)
    result['object_memory_snapshot'] = object_memory.snapshot()
    result['scene_entities'] = deepcopy(result['object_memory_snapshot']['entities'])
    result['scene_entities'].update(deepcopy(planning_regions))
    return result


def object_motion_history(object_memory):
    fields = ('transport_status', 'transfers', 'processing_history', 'output_entity_id')
    return {identifier: {field: deepcopy(record.get(field)) for field in fields}
            for identifier, record in object_memory.entities().items() if record['status'] == 'active'}


def perception_motion_context(object_memory, spatial_memory):
    """Dated physical changes select pose initialization; task progress never enters perception."""
    invalidated = set(spatial_memory.lifecycle()['invalidated_entity_ids'])
    return {identifier: {**history, 'geometry_invalidated': identifier in invalidated}
            for identifier, history in object_motion_history(object_memory).items()}


def execution_snapshot(task_progress, object_memory, geometry_measurements, planning_regions, *, memory=None):
    """Compose the workbench response without giving either memory a task dependency."""
    if memory is None:
        memory = object_memory.snapshot()
    entities = memory['entities']
    measurements = {key: row.model_dump(mode='json', exclude_none=True)
                    for key, row in geometry_measurements.items()}
    scene_entities = {key: deepcopy(entity) | deepcopy(measurements.get(key, {}))
                      for key, entity in entities.items()}
    scene_entities.update(deepcopy(planning_regions))
    return {**task_progress.snapshot(), **memory, 'scene_entities': scene_entities,
            'scene_objects_observation_id': object_memory.observation_id}
