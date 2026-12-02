"""Use a fresh, identified RGBD measurement to locate a previously released object."""
import numpy as np

from .support_geometry import measured_relation


def landing_geometry_ids(records, receipts):
    required = set()
    for receipt in receipts:
        target = receipt['target_id']
        required.update((target, receipt['support_entity_id']))
        goal = records[target].get('placement_goal') or receipt.get('placement_goal') or {}
        required.update(rule['reference_ref'] for rule in goal.get('conditions', ()))
    return required


def visible_identity(observation, identifier):
    for view in observation['views'].values():
        for field in ('instance_masks', 'identity_masks'):
            mask = view.get(field, {}).get(identifier)
            if mask is not None and np.any(mask):
                return True
    return False


def current_table_surface(observation, support):
    table = observation.get('demo_tables', {}).get('tables', {}).get(support, {})
    obs_id = observation['observation_id']
    check = table.get('fixed_surface_check') or {}
    if check.get('observation_id') == obs_id and check.get('generation', table.get('measurement_generation')) == observation['generation']:
        return {**table, **check}
    if (table.get('measurement_generation') == observation['generation']
            and obs_id in (table.get('measurement_observation_id'), table.get('partial_observation_id'))):
        return table
    return {}


def release_frame_is_current(receipt, observation):
    if observation['generation'] != receipt['generation']:
        return False
    stamp = observation.get('time')
    verified = receipt.get('verification_time')
    if stamp is None or verified is None:
        return False
    if observation['observation_id'] == receipt.get('observation_id'):
        # verify_release validated every exposure after open/retreat before issuing this receipt.
        return stamp == verified and receipt.get('source') == 'bound_release_execution'
    return stamp > verified


def placement_evidence(receipt, observation, *, goal=None):
    """Collect current visual and metric evidence for the bound placement instruction."""
    from .named_positions import IN_BOX, ON_OBJECT, TABLE_NAME

    from .demo_transfer_verification import release_execution_evidence_id

    region = receipt['placement_region']
    config = region.get('named_position') or {}
    goal = goal or receipt.get('placement_goal') or {}
    name = goal.get('position') or config.get('name')
    target, support = receipt['target_id'], receipt['support_entity_id']
    objects = {o['id']: o for o in observation['objects']}
    if not name:
        is_box = receipt.get('release_mode') == 'container_release' or objects.get(support, {}).get('kind') == 'bin'
        name = IN_BOX if is_box else ON_OBJECT
    obs_id = observation['observation_id']
    pending = {'status': 'unconfirmed', 'target_id': target, 'support_entity_id': support,
               'destination_id': receipt['destination_id'], 'release_feedback_id': receipt['release_feedback_id'],
               'generation': observation['generation'], 'observation_id': obs_id, 'position_name': name,
               'goal_quote': goal.get('quote') or name, 'source': 'post_release_rgbd', 'reason': 'fresh_bound_observation_required'}
    coverage = observation.get('visual_identity', {}).get('identity_coverage', {})
    frames = observation.get('observation_provenance', {})
    if (not release_execution_evidence_id(receipt) or receipt.get('judgments', {}).get('target_released') != 'yes'
            or not release_frame_is_current(receipt, observation) or coverage.get('observation_id') != obs_id
            or any(set(frames.get(k, ())) != {'1','2','3'} for k in ('acquired_camera_ids','analyzed_camera_ids'))):
        return pending, {}
    accepted = coverage.get('accepted_entity_ids', ())
    if target not in accepted or not visible_identity(observation, target):
        return {**pending, 'reason': 'current_target_identity_missing'}, {}
    table = current_table_surface(observation, support)
    if not table and support not in accepted:
        return {**pending, 'reason': 'support_not_remeasured'}, {}
    if goal.get('conditions'):
        from .placement_relations import measure_conditions
        proofs = measure_conditions(observation, target, goal['conditions'])
        states = {row['status'] for row in proofs}
        status = 'outside' if 'no' in states else 'inside' if states == {'yes'} else 'unconfirmed'
        return {**pending, 'source': 'post_release_spatial_predicates', 'condition_results': proofs, 'status': status,
                'reason': 'compiled_placement_conditions'}, {}
    plain = name in (IN_BOX, ON_OBJECT)
    relation = 'in' if name == IN_BOX else 'on'
    proof = measured_relation(observation, target, support, relation)
    pending.update(measured_relation=proof, source='post_release_measured_rgbd', reason=proof['reason'])
    if proof['status'] != 'yes' or plain:
        state = {'yes': 'inside', 'no': 'outside', 'unknown': 'unconfirmed'}[proof['status']]
        return {**pending, 'status': state}, {}
    if name != TABLE_NAME:
        raise ValueError('invalid_placement_relation:' + str(name))
    if not table:
        return {**pending, 'reason': 'support_not_remeasured'}, {}
    from .agent.placement_verification import landing_region

    patch = landing_region(observation, receipt, table)
    if patch is None:
        return {**pending, 'reason': 'named_support_geometry_missing'}, {}
    overlays = {cam: rows for cam, rows in patch['regions'].items() if any(
        target in observation['views'][cam].get(field, {}) for field in ('identity_masks', 'instance_masks'))}
    if not overlays:
        return {**pending, 'reason': 'marked_region_out_of_view'}, {}
    return {**pending, 'reason': 'identified_target_and_projected_region',
            'visual_region': {'layout_revision': region['layout_revision'], 'criterion': 'overlap_or_edge_contact'}}, overlays
