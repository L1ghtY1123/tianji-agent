"""Bind the area judgment on a numbered RGB frame to the same released object and region."""
import numpy as np
from PIL import Image, ImageDraw

from ..demo_geometry import table_height_at
from ..named_positions import TABLE_NAME
from ..observation_labels import project_placement_regions


def landing_region(capture, receipt, table):
    region = receipt['placement_region']
    if not table or (region.get('named_position') or {}).get('name') != TABLE_NAME:
        return None
    center = region['center_world_xy_m']
    polygon = np.asarray(region['polygon_world_xy_m'], dtype=float)
    layout = {'center_world_xy_m': center, 'region_polygon_world_xy_m': polygon.tolist(),
              'center_world_xyz_m': [*center, float(table_height_at(table, center))],
              'polygon_world_xyz_m': np.column_stack((polygon, table_height_at(table, polygon))).tolist(),
              'support_entity_id': receipt['support_entity_id'], 'observation_id': capture['observation_id']}
    patches = project_placement_regions(capture, [{'region_id': receipt['region_id'], 'layout': layout,
        'layout_revision': region['layout_revision']}], require_visible_support=False)
    visible = {p['camera_id']: [p] for p in patches if np.all(np.min(p['polygon'], axis=0) < 1)
               and np.all(np.max(p['polygon'], axis=0) >= 0)}
    return {'target_id': receipt['target_id'], 'support_entity_id': receipt['support_entity_id'],
            'release_feedback_id': receipt['release_feedback_id'], 'layout_revision': region['layout_revision'],
            'regions': visible}


def reprojected_patch_matches(view, target, shown, measured, verdict):
    """If the patch moved on screen, certify that the target's overlap verdict is invariant."""
    height, width = view['rgb'].shape[:2]
    polygons = [np.asarray(points) * [width, height] for points in (shown, measured)]
    if np.array_equal(polygons[0].astype(int), polygons[1].astype(int)):
        return True
    mask = view.get('identity_masks', {}).get(target)
    if mask is None:
        mask = view.get('instance_masks', {}).get(target)
    if mask is None or not np.any(mask) or verdict not in {'inside', 'outside'}:
        return False
    for points in polygons:
        region = Image.new('1', (width, height))
        ImageDraw.Draw(region).polygon([tuple(v) for v in points], fill=1)
        if bool(np.any(mask & np.asarray(region))) != (verdict == 'inside'):
            return False
    return True


def apply_landing_judgment(outcome, overlay, observation, assignment):
    """Only accept the view in which the current geometry and the model saw the same patch."""
    evidence = assignment.get('landing_context') or {}
    answer = assignment.get('landing') or {}
    camera, group = answer.get('camera'), answer.get('group')
    match = next((row for row in assignment.get('groups', ()) if row['group'] == group), {})
    valid = (assignment.get('request_hash') and assignment.get('observation_id') == observation['observation_id']
             and assignment.get('generation') == observation['generation']
             and all(evidence.get(k) == outcome[k] for k in ('target_id', 'support_entity_id', 'release_feedback_id'))
             and evidence.get('layout_revision') == outcome['visual_region']['layout_revision']
             and match.get('history') == outcome['target_id'] and camera in overlay and camera in evidence['regions']
             and any(label.startswith({'3':'H', '2':'L', '1':'R'}[camera]) for label in match.get('members', ())))
    reason = 'marked_region_overlap_verdict' if valid else 'unbound_region_verdict'
    if valid:
        valid = reprojected_patch_matches(observation['views'][camera], outcome['target_id'],
            evidence['regions'][camera][0]['polygon'], overlay[camera][0]['polygon'], answer.get('verdict'))
        if not valid:
            reason = 'reprojected_region_changes_or_lacks_overlap_evidence'
    verdict = answer.get('verdict') if valid else None
    status = verdict if verdict in {'inside', 'outside'} else 'unconfirmed'
    return {**outcome, 'status': status, 'decision': 'met' if status == 'inside' else 'not_confirmed',
            'selected_choice': verdict, 'request_hash': assignment.get('request_hash'),
            'source': 'post_release_responses_rgbd', 'reason': reason}
