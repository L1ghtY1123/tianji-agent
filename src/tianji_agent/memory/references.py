"""Read permanent entity identity and dated physical history."""
from copy import deepcopy

IDENTITY_ARCHIVE_LIMIT = 3


def select_identity_history(history, entity):
    """Bound dated references by recent evidence, another view and original identity."""
    seen = {entity.get('reference_observation_id')}
    available = []
    for event in reversed(history):
        state = event.get('state', {})
        observation_id = state.get('reference_observation_id')
        confirmed = (event.get('kind') in {'instance_registered', 'instance_rgbd_grounded', 'scene_instance_confirmed', 'processing_result'}
                     or event.get('kind') == 'observe_scene' and event.get('evidence', {}).get('status') == 'success')
        if (not confirmed or not observation_id or observation_id in seen
                or not state.get('identity_request_hash') or not state.get('bbox')
                or state.get('world_key') != entity.get('world_key')):
            continue
        seen.add(observation_id)
        available.append(state)
    if len(available) <= IDENTITY_ARCHIVE_LIMIT:
        return available, len(available)
    selected = [available[0], available[-1]]
    cameras = {row.get('reference_camera_id') for row in selected}
    alternate = next((row for row in available[1:-1] if row.get('reference_camera_id') not in cameras),
                     available[1])
    selected.insert(1, alternate)
    return selected, len(available)


def visual_identity_state(reference):
    """Identity and lineage facts used in the observation reuse key."""
    state = (reference or {}).get('object_memory_snapshot', {})
    fields = ('id', 'input_entity_id', 'output_entity_id', 'process_id', 'processing_skill', 'skill', 'status')
    transformations = state.get('transformations', {})
    return {'lost_entity_ids': list(state.get('lost_entity_ids', ())),
            'retired_entity_ids': list(state.get('retired_entity_ids', ())),
            'object_history': deepcopy(state.get('object_history', {})),
            'transformations': {identifier: {key: deepcopy(record[key]) for key in fields if key in record}
                                for identifier, record in transformations.items()}}
