"""Read permanent entity identity and dated physical history."""
import hashlib
import json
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


def association_digest(observation, group_ids):
    data = [observation['observation_id'], observation['generation'], group_ids]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def bound_identity_coverage_source(observation):
    """Require one Responses assignment for this exact capture and its registered IDs."""
    visual = observation.get('visual_identity', {})
    coverage = visual.get('identity_coverage', {})
    evidence = visual.get('evidence', {})
    accepted = set(coverage.get('accepted_entity_ids', ()))
    committed = evidence.get('committed_group_ids', {})
    if (coverage.get('source') != 'rgbd_instance_association' or evidence.get('source') != coverage['source']
            or evidence.get('registration_basis') != 'responses_scene_assignment'
            or coverage.get('observation_id') != observation['observation_id']
            or evidence.get('observation_id') != observation['observation_id'] or evidence.get('generation') != observation.get('generation')
            or coverage.get('selection_rule') != 'committed_instance_groups'
            or coverage.get('association_digest') != evidence.get('association_digest')
            or evidence.get('association_digest') != association_digest(observation, committed)):
        return False
    assignment = (evidence.get('grounding') or {}).get('assignments') or {}
    measured = {row['id'] for row in observation.get('objects', ()) if row.get('kind') != 'marker'}
    return bool(measured <= accepted and evidence.get('component') == 'responses' and evidence.get('request_hash')
                and evidence['request_hash'] == coverage.get('request_hash') and accepted <= set(committed.values())
                and all(assignment.get(k) == evidence[k] for k in ('request_hash', 'observation_id', 'generation')))



def current_memory_entities(reference, fallback=None):
    reference = reference or {}
    state = reference.get('object_memory_snapshot', {})
    entities = state.get('entities', fallback if fallback is not None else reference.get('entities', {}))
    retired = set(state.get('retired_entity_ids', ()))
    return {identifier: deepcopy(entity) for identifier, entity in entities.items()
            if identifier not in retired and entity.get('status', 'active') == 'active'}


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
