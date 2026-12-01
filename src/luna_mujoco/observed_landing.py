"""Use a fresh, identified RGBD measurement to locate a previously released object."""
import numpy as np

from .association_depth import MINIMUM_DEPTH_POINTS
from .support_geometry import measured_relation
from .placement import region_contains_xy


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


def placement_evidence(receipt, observation):
    """Collect current visual and metric evidence for the bound placement instruction."""
    from PIL import Image, ImageDraw
    from .association_geometry import project_samples
    from .named_positions import IN_BOX, ON_OBJECT, TABLE_NAME
    from .observation_labels import project_placement_regions

    region = receipt['placement_region']
    config = region.get('named_position') or {}
    goal = receipt.get('placement_goal') or {}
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
    table = current_table_surface(observation, support) if name in (TABLE_NAME, ON_OBJECT) else {}
    if (receipt.get('source') != 'bound_release_execution' or receipt.get('judgments', {}).get('target_released') != 'yes'
            or not release_frame_is_current(receipt, observation) or coverage.get('observation_id') != obs_id
            or any(set(frames.get(k, ())) != {'1','2','3'} for k in ('acquired_camera_ids','analyzed_camera_ids'))
            or (not table and support not in coverage.get('accepted_entity_ids', ()))):
        return pending, {}
    target_visible = target in coverage.get('accepted_entity_ids', ()) and visible_identity(observation, target)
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
    evidence = {'support_measurement_observation_id': obs_id}
    if height is not None:
        evidence['support_surface_z_m'] = float(height)
    if support_polygon is not None:
        evidence['support_polygon_world_xy_m'] = np.asarray(support_polygon).tolist()
    overlays = {}
    if config.get('name') != name or support_polygon is None:
        return {**pending, 'reason': 'named_support_geometry_missing'}, {}
    resolved = config
    square = np.asarray(region['polygon_world_xy_m'], float)
    layout = {**region, **resolved, 'center_world_xy_m': resolved['center_world_xy_m'],
              'floor_z_m': height, 'region_polygon_world_xy_m': square.tolist(),
              'support_entity_id': support, 'observation_id': obs_id}
    layout['center_world_xyz_m'] = [*resolved['center_world_xy_m'], height]
    layout['polygon_world_xyz_m'] = np.column_stack((square, table_height_at(table, square))).tolist()
    projections = project_placement_regions(observation, [{'region_id': 'A', 'layout': layout,
                'layout_revision': region['layout_revision']}], require_visible_support=False)
    overlays = {p['camera_id']: [p] for p in projections if name != TABLE_NAME or p['camera_id'] == '3'}
    overlays = {cam: patches for cam, patches in overlays.items()
                if np.all(np.min(patches[0]['polygon'], axis=0) < 1)
                and np.all(np.max(patches[0]['polygon'], axis=0) >= 0)}
    if not overlays:
        return {**pending, 'reason': 'marked_region_out_of_view'}, {}
    if target_visible:
        return {**pending, 'reason': 'identified_target_and_projected_region',
                'visual_region': {'layout_revision': region['layout_revision'],
                                  'criterion': 'overlap_or_edge_contact'}}, overlays
    # A fully surveyed patch can be shown to Decisions even if the target was not identified.
    view = observation['views']['3']
    depth = view['depth_m']
    xyz = np.asarray(layout['polygon_world_xyz_m'])
    ids, rows, cols, _ = project_samples(xyz, view)
    if len(ids) != 4:
        return {**pending, 'reason': 'square_not_fully_visible'}, {}
    image = Image.new('1', (depth.shape[1], depth.shape[0]))
    ImageDraw.Draw(image).polygon(list(zip(cols.tolist(), rows.tolist())), fill=1)
    area = np.asarray(image, bool)
    from .cameras import deproject_view
    valid = area & view['valid_depth'] & ~np.asarray(view.get('robot_mask', np.zeros_like(area)), bool)
    surface = deproject_view(view, valid)
    normal = np.cross(xyz[1]-xyz[0], xyz[3]-xyz[0])
    normal /= np.linalg.norm(normal)
    if (len(surface) < MINIMUM_DEPTH_POINTS or len(surface) != int(area.sum())
            or not region_contains_xy(square, support_polygon).all() or np.any(np.abs((surface - xyz[0]) @ normal) > .006)):
        return {**pending, 'reason': 'target_unseen_or_square_occluded'}, {}
    evidence['fully_observed_empty_square'] = True
    return {**pending, 'reason': 'surveyed_patch', 'geometry': evidence}, overlays
