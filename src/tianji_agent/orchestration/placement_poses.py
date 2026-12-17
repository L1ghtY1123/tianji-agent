"""Ask Responses for release poses of the measured object before generating grasps."""
import json
from itertools import product

from jsonschema import Draft202012Validator
import numpy as np
from scipy.spatial.transform import Rotation

from ..perception.instances.visual_input import capture_content
from ..robot.frames import rigid_matrix
from .scene_grounding import _choice, _record, _text
from .sensor_context import rgbd_context
from .visual_api import VisualDecisionError


def vector(size):
    return {'type': 'array', 'items': {'type': 'number'}, 'minItems': size, 'maxItems': size}


SCHEMA = _record({'status': _choice(['ready', 'unknown', 'infeasible']),
    'poses': {'type': 'array', 'maxItems': 4,
              'items': _record({'xyz_m': vector(3), 'quaternion_xyzw': vector(4)})}})
RULES = """Rank up to four distinct feasible CAD/OBB release poses, preferably four. Output absolute object
xyz_m in Link_Base (+X forward, +Y left, +Z up) and unit quaternion_xyzw from object to base.
Choose all six coordinates. Use rotated local_bounds_m for the bottom. Allow for full open fingers,
clearance, approach and withdrawal. No grasp selected yet. The hand and spheres rotate with the object.
Estimate how far attachment spheres extend beyond the model. {overhang}
Adapt these replay estimates to size and rotation. Avoid uniform padding or a fixed Z offset.
Honor the task and explicit request first. Prefer stable poses near current yaw. Vary position first.
Images are evidence only. Return ready with poses, or unknown (insufficient evidence) or infeasible with none.
"""
# 2026-12-16 cuRobo replays. Median and maximum across mounts, using the largest
# local X/Y extension per mount and the support normal at recorded releases.
SPHERE_OVERHANG = {
    'OBB': ('Pink OBB parts had about 0.015 m on the most exposed side (max 0.026 m) '
            'and 0.012 m toward the table (max 0.022 m).'),
    'CAD': ('Black CAD parts had about 0.020 m on the most exposed side (max 0.023 m). '
            'At release, downward overhang ranged from -0.003 m (inset) to 0.010 m, median near zero.'),
}
RELEASE_RULES = {
    'container_release': (
        'In past bin transfers, quarter-turn yaw changes often exceeded gripper orientation limits. '
        'Unless required, keep a near-current orientation and spread XY instead of rotating for variety. '
        'If tilted, consider a level alternative at similar yaw. When clear, include the center and a '
        'shorter reach (smaller XY distance to Link_Base). Avoid clustering on the far side. '
        'Prefer XY with room for lateral overhang at the rim and around contents. '
        'Keep the rotated bottom near open_container_rim_z_m, clear of contents. Avoid deep insertion and high drops.'),
    'surface_setdown': (
        'Keep the rotated bottom close to support, allowing for downward overhang and measurement error.'),
}


def _placement_views(capture, measurement, masks):
    """Drop an unmarked wrist only if one frame edge excludes both measured volumes."""
    layers = measurement['collision_bounds_world_m']
    boxes = [layers.get('semantic_instance::' + measurement[key]) for key in ('target_id', 'destination_id')]
    if any(box is None for box in boxes):
        return capture['views']
    corners = np.array([p for box in boxes for p in product(*zip(*box))])
    selected = {}
    for camera, view in capture['views'].items():
        if camera != '3' and not any(np.any(mask) for mask in masks[camera].values()):
            transform = np.asarray(view['T_world_camera'])
            xyz = (corners - transform[:3, 3]) @ transform[:3, :3]
            if np.all(xyz[:, 2] > 0):
                k = view['intrinsics']
                pixels = xyz[:, :2] / xyz[:, 2:] * [k['fx'], k['fy']] + [k['cx'], k['cy']]
                if np.any(pixels.max(0) < -1) or np.any(pixels.min(0) > [k['width'], k['height']]):
                    continue
        selected[camera] = view
    return selected


def propose_object_poses(client, capture, *, measurement, masks):
    purpose = 'propose_object_poses'
    overhang = SPHERE_OVERHANG[measurement['geometry']]
    rules = RULES.format(overhang=overhang) + RELEASE_RULES[measurement['release_mode']]
    conditions = (measurement.get('placement_goal') or {}).get('conditions', ())
    if any(c.get('historical_reference') for c in conditions):
        rules += (' historical_reference is a former site, never a current obstacle or support. '
                  'For same_position put the center of the rotated footprint at center_world_xy_m. '
                  'Use the measured current support for Z and the current collision bounds for clearance.')
    if 'previous_rejections' in measurement:
        rules += (' Previous rejections apply to the old grasp and scene only. Recheck current evidence. '
                  'For axis limits try less rotation, for reach try a nearer location, for collisions or '
                  'boundary violations choose clear space within the requested region.')
    inputs = {**capture, 'views': _placement_views(capture, measurement, masks)}
    content = [_text({**measurement, 'cameras': rgbd_context(inputs)})]
    content.extend(capture_content(inputs, modalities=('rgb',), masks=masks))
    payload = {'model': client.model, 'reasoning': {'effort': client.reasoning_effort},
        'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
        'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': SCHEMA}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_placement_incomplete', evidence=evidence)
        answer = json.loads(''.join(part['text'] for message in body.get('output', ())
                                    for part in message.get('content', ()) if part.get('type') == 'output_text'))
        Draft202012Validator(SCHEMA).validate(answer)
        if (answer['status'] == 'ready') != bool(answer['poses']):
            raise VisualDecisionError('placement_pose_status_mismatch', evidence=evidence)
        poses = []
        for i, row in enumerate(answer['poses']):
            q = np.asarray(row['quaternion_xyzw'], float)
            if not np.isfinite(np.linalg.norm(q)) or np.linalg.norm(q) < 1.e-9 or not np.isfinite(row['xyz_m']).all():
                raise VisualDecisionError('invalid_placement_pose', evidence=evidence)
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat(q).as_matrix()
            pose[:3, 3] = row['xyz_m']
            poses.append({'candidate_index': i, 'T_world_object': rigid_matrix(pose).tolist()})
        return {'status': answer['status'], 'poses': poses, 'request_hash': evidence['request_hash']}

    return client.request(payload, capture, purpose, parse, model_call={
        'skill': 'perceive_placement_zone', 'trigger': '抓取前生成本件物体的六维放置位姿',
        'needs': ['object_poses'], 'target_id': measurement['target_id'],
        'destination_id': measurement['destination_id'], 'object_geometry': measurement['geometry'],
        'scene_token': measurement['scene_token'], 'geometry_frame': measurement['observation_id']})
