"""Check Responses provenance before exposing a measurement to memory or motion."""
import hashlib
import json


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


def measurement_identity(observation):
    if not bound_identity_coverage_source(observation):
        raise ValueError('scene_responses_evidence_required')
    visual = observation['visual_identity']
    evidence = visual['evidence']
    # An unbound object without head depth cannot be covered by the anonymous layer.
    uncovered = [{**candidate, 'status': 'unbound', 'reason': 'unbound_obstacle_without_head_depth'}
                 for candidate in visual.get('unassociated_candidates', ())
                 if candidate['kind'] != 'table' and not candidate['measured_head_depth']]
    return {'observation_id': observation['observation_id'], 'generation': observation['generation'],
            'request_hash': evidence['request_hash'], 'association_digest': evidence['association_digest'],
            'source': evidence['registration_basis'], 'group_ids': dict(evidence['committed_group_ids']),
            'searched_ids': evidence.get('searched_ids'), 'uncovered_obstacles': uncovered}
