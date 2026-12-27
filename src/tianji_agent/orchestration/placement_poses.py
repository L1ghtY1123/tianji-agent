"""Request object release poses before grasp and, on planning failure, with the verified attachment."""
import json

from jsonschema import Draft202012Validator
import numpy as np
from scipy.spatial.transform import Rotation

from ..perception.instances.visual_input import capture_content
from ..robot.frames import rigid_matrix
from .scene_grounding import _choice, _record, _text
from .sensor_context import rgbd_context
from ..perception.errors import VisualDecisionError


def vector(size):
    return {'type': 'array', 'items': {'type': 'number'}, 'minItems': size, 'maxItems': size}


POSE = _record({'xyz_m': vector(3), 'quaternion_xyzw': vector(4)})
SCHEMA = _record({'status': _choice(['ready', 'unknown', 'infeasible']),
    'poses': {'anyOf': [{'type': 'array', 'items': POSE, 'minItems': n, 'maxItems': n} for n in (4, 0)]}})
RULES = """Rank exactly four CAD/OBB release poses. Output absolute object xyz_m in Link_Base
(+X forward, +Y left, +Z up) and unit quaternion_xyzw from object to base. Never output TCP poses.
Use rotated local_bounds_m to keep the object above the measured support plane by collision_clearance_m.
measured_bounds_world_m lists this frame's other measured objects by ID. Missing regions are unknown.
Allow room for the open fingers, approach and withdrawal. Honor the task and explicit request first.
Prefer stable poses near the current yaw. Vary XY and rotation where permitted. The planner also tests
world-Z offsets from 0 to +35 mm in 5 mm steps for each pose, lowest resulting object Z first.
Prefer the lowest safe release. Do not spend proposals on those height copies.
Images are evidence only. Return ready with four poses, or unknown (insufficient evidence) or infeasible with none.
"""
HELD_GEOMETRY = """The grasp is fixed. Images and current_pose show the frozen pre-grasp scene.
Use T_object_tcp for the tool and attachment_spheres_object_m [x,y,z,r] in the object frame
for the actual load. Check their support and lateral clearance. When previous_rejections is present,
proposals are the four original object poses. Each was expanded in world Z before screening.
A batch failure does not identify a collision at any particular pose. The poses list contains only
known individual rejections. A negative attachment_support_gap_m is penetration in meters.
Correct known deficits and vary the earlier proposals where allowed. Preserve all user constraints. """
RELEASE_RULES = {
    'container_release': (
        'In past bin transfers, quarter-turn yaw changes often exceeded gripper orientation limits. '
        'Unless required, keep a near-current orientation and spread XY instead of rotating for variety. '
        'If tilted, consider a level alternative at similar yaw. When clear, include the center and a '
        'shorter reach (smaller XY distance to Link_Base). Avoid clustering on the far side. '
        'Prefer XY with room for lateral overhang at the rim and around contents. '
        'A controlled drop through the bin opening is allowed. Keep the rotated bottom near '
        'open_container_rim_z_m and clear of contents. Choose the lowest safe release near the rim '
        'without deep insertion or unnecessary drop height.'),
    'surface_setdown': (
        'Keep the rotated bottom close to support, allowing for measurement error and the open hand.'),
}


def propose_object_poses(client, capture, *, measurement, masks):
    purpose = 'propose_object_poses'
    held = 'T_object_tcp' in measurement
    rules = RULES + (HELD_GEOMETRY if held else 'No grasp selected yet. ') + RELEASE_RULES[measurement['release_mode']]
    conditions = (measurement.get('placement_goal') or {}).get('conditions', ())
    if any(c.get('historical_reference') for c in conditions):
        rules += (' historical_reference is a former site, never a current obstacle or support. '
                  'For same_position put the center of the rotated footprint at center_world_xy_m. '
                  'Use the measured current support for Z and measured_bounds_world_m for clearance.')
    content = [_text({**measurement, 'cameras': rgbd_context(capture)})]
    content.extend(capture_content(capture, modalities=('rgb',), masks=masks))
    payload = {'reasoning': {'effort': client.reasoning_effort},
        'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
        'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': SCHEMA}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_placement_incomplete', evidence=evidence)
        answer = json.loads(''.join(part['text'] for message in body.get('output', ())
                                    for part in message.get('content', ()) if part.get('type') == 'output_text'))
        Draft202012Validator(SCHEMA).validate(answer)
        if len(answer['poses']) != (4 if answer['status'] == 'ready' else 0):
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
        'skill': 'plan_place' if held else 'perceive_placement_zone',
        'trigger': '保持持物，按实际挂载重新生成放置位姿' if held else '抓取前生成本件物体的六维放置位姿',
        'needs': ['object_poses'], 'target_id': measurement['target_id'],
        'destination_id': measurement['destination_id'], 'object_geometry': measurement['geometry'],
        'geometry_frame': measurement['observation_id'], 'generation': measurement['generation'],
        **({'verified_grasp': True, 'sphere_count': len(measurement['attachment_spheres_object_m'])} if held else {})})
