"""Use a fresh, identified RGBD measurement to locate a previously released object."""
import numpy as np

from .support_geometry import measured_relation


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
    from .observation_labels import project_placement_regions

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
    table = current_table_surface(observation, support)
    if (not release_execution_evidence_id(receipt) or receipt.get('judgments', {}).get('target_released') != 'yes'
            or not release_frame_is_current(receipt, observation) or coverage.get('observation_id') != obs_id
            or any(set(frames.get(k, ())) != {'1','2','3'} for k in ('acquired_camera_ids','analyzed_camera_ids'))
            or (not table and support not in coverage.get('accepted_entity_ids', ()))):
        return pending, {}
    target_visible = target in coverage.get('accepted_entity_ids', ()) and visible_identity(observation, target)
    if goal.get('conditions'):
        if not target_visible:
            return {**pending, 'reason': 'current_target_identity_missing'}, {}
        from .placement_relations import measure_conditions
        proofs = measure_conditions(observation, target, goal['conditions'])
        states = {row['status'] for row in proofs}
        status = 'outside' if 'no' in states else 'inside' if states == {'yes'} else 'unconfirmed'
        return {**pending, 'source': 'post_release_spatial_predicates', 'condition_results': proofs, 'status': status,
                'reason': 'compiled_placement_conditions'}, {}
    if not target_visible:
        return {**pending, 'reason': 'current_target_identity_missing'}, {}
    plain = name in (IN_BOX, ON_OBJECT)
    if target_visible:
        relation = 'in' if name == IN_BOX else 'on'
        proof = measured_relation(observation, target, support, relation)
        pending.update(measured_relation=proof, source='post_release_measured_rgbd', reason=proof['reason'])
        if proof['status'] != 'yes' or plain:
            state = {'yes': 'inside', 'no': 'outside', 'unknown': 'unconfirmed'}[proof['status']]
            return {**pending, 'status': state}, {}
    elif plain:
        return {**pending, 'reason': 'current_target_identity_missing'}, {}
    if name == TABLE_NAME:
        if not table:
            return {**pending, 'reason': 'support_not_remeasured'}, {}
        from .demo_geometry import table_height_at
        height = float(table_height_at(table, region['center_world_xy_m']))
        support_polygon = table.get('surface_polygon_world_xy_m')
    else:
        raise ValueError('invalid_placement_relation:' + str(name))
    if config.get('name') != name or support_polygon is None:
        return {**pending, 'reason': 'named_support_geometry_missing'}, {}
    resolved = config
    square = np.asarray(region['polygon_world_xy_m'], float)
    layout = {**region, **resolved, 'center_world_xy_m': resolved['center_world_xy_m'],
              'floor_z_m': height, 'region_polygon_world_xy_m': square.tolist(),
              'support_entity_id': support, 'observation_id': obs_id}
    layout['center_world_xyz_m'] = [*resolved['center_world_xy_m'], height]
    layout['polygon_world_xyz_m'] = np.column_stack((square, table_height_at(table, square))).tolist()
    projections = project_placement_regions(observation, [{'region_id': receipt['region_id'], 'layout': layout,
                'layout_revision': region['layout_revision']}], require_visible_support=False)
    overlays = {p['camera_id']: [p] for p in projections if any(
        target in observation['views'][p['camera_id']].get(field, {}) for field in ('identity_masks', 'instance_masks'))}
    overlays = {cam: patches for cam, patches in overlays.items()
                if np.all(np.min(patches[0]['polygon'], axis=0) < 1)
                and np.all(np.max(patches[0]['polygon'], axis=0) >= 0)}
    if not overlays:
        return {**pending, 'reason': 'marked_region_out_of_view'}, {}
    return {**pending, 'reason': 'identified_target_and_projected_region',
                'visual_region': {'layout_revision': region['layout_revision'],
                                  'criterion': 'overlap_or_edge_contact'}}, overlays
