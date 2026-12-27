"""Execution adapters for typed memory inputs and detached presentation snapshots."""
from copy import deepcopy

from ..memory.contracts import GeometryMeasurement, GeometryObservation
from ..memory.measurements import measured_position
from ..perception.instances.bindings import measurement_identity
from ..perception.geometry.observation_geometry import current_table_measurements


def record_object_observation(memory, measurements, capture, observation, *, run_id, step):
    observation['identity_binding'] = measurement_identity(observation)
    observation['mapping_request_hash'] = observation['identity_binding']['request_hash']
    observation['missing_geometry'] = observation['visual_identity'].get('missing_geometry', {})
    measured = geometry_update(observation)
    visible_ids = memory.commit_observation(capture, observation, run_id=run_id, step=step)
    measurements.update(measured.measurements)
    return visible_ids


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


def motion_observation(observation):
    """Only physical inputs and their binding cross into scene assembly and motion."""
    fields = ('observation_id', 'generation', 'time', 'source', 'checkpoint', 'mapping_world',
              'mapping_request_hash', 'identity_binding', 'capture_only', 'return_motion',
              'stationary_capture', 'arms', 'views', 'camera_ids', 'observation_provenance',
              'objects', 'table', 'demo_tables', 'demo_mapping')
    return {key: observation[key] for key in fields if key in observation}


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


def perception_motion_context(object_memory, invalidated):
    """Dated physical changes select pose initialization; task progress never enters perception."""
    return {identifier: {**history, 'geometry_invalidated': identifier in invalidated}
            for identifier, history in object_motion_history(object_memory).items()}


def measured_scene_entities(entities, geometry_measurements, frame):
    """Overlay only display samples that belong to the committed geometry."""
    scene_entities = deepcopy(entities)
    for key, entity in scene_entities.items():
        # A cached point only describes the exact measurement still bound in SQLite.
        ref = entity.get('geometry_reference')
        if not ref or entity['status'] != 'active':
            entity['geometry_status'] = 'missing'
            continue
        sample = geometry_measurements.get(key)
        if sample and sample.observation_id == ref['observation_id']:
            entity.update(sample.model_dump(mode='json', exclude_none=True,
                exclude={'id', 'observation_id', 'description', 'kind', 'color', 'geometry_status'}))
        entity['geometry_status'] = 'measured' if ref['observation_id'] == frame else 'cached'
    return scene_entities


def execution_snapshot(task_progress, object_memory, geometry_measurements, planning_regions, *, memory=None):
    """Compose the workbench response without giving either memory a task dependency."""
    if memory is None:
        memory = object_memory.snapshot()
    scene_entities = measured_scene_entities(memory['entities'], geometry_measurements, object_memory.observation_id)
    scene_entities.update(deepcopy(planning_regions))
    return {**task_progress.snapshot(), **memory, 'scene_entities': scene_entities,
            'scene_objects_observation_id': object_memory.observation_id}
