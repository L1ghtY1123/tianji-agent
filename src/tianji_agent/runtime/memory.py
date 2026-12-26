"""Execution adapters for typed memory inputs and detached presentation snapshots."""
from copy import deepcopy

from ..memory.contracts import GeometryMeasurement, GeometryObservation
from ..perception.geometry.observation_geometry import current_table_measurements, measured_position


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
                       if key not in {'object_memory_snapshot', 'scene_entities', 'visual_reference', 'geometry_objects', 'geometry_sources'}})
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
    invalidated = set(spatial_memory.lifecycle()['changed_by_operation_ids'])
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
