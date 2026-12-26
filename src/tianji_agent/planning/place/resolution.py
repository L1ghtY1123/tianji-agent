"""Bind accepted release targets to the observation, attachment and joint feedback."""
from ...task_graph.evidence_versions import digest
import hashlib
import json
from copy import deepcopy

import numpy as np

from ..carrying import held_collision_binding
from . import TASK1_POLICY, OBJECT_POLICY
from .object_goals import verified_pose
from .surfaces import held_object_height


def placement_input_digest(inputs, version):
    if version == 1:
        return digest(inputs)
    if version != 2:
        raise ValueError('unknown_placement_input_digest')
    # Bind full measured arrays, including dtype and shape, without expanding
    # every depth sample or mask into Python scalars and decimal JSON.
    def encode(value):
        if isinstance(value, np.ndarray) and value.dtype.kind in 'biufUS':
            array = np.ascontiguousarray(value)
            if array.dtype.kind == 'f' and not np.isfinite(array).all():
                raise ValueError('nonfinite_placement_input')
            checksum = hashlib.sha256(array.reshape(-1).view(np.uint8)).hexdigest()
            return {'array_sha256': checksum, 'dtype': array.dtype.str, 'shape': list(value.shape)}
        return value.tolist()
    holding = inputs['holding']
    points = holding.get('points_tool_m')
    if isinstance(points, list):
        inputs = {**inputs, 'holding': {**holding, 'points_tool_m': np.asarray(points, dtype=float)}}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(',', ':'), allow_nan=False,
                                     default=encode).encode()).hexdigest()


def resolution_input(observation, target_id, arm, scene, holding, destination_id, request, settings, zone):
    height = held_object_height(holding)
    return {'target_id': target_id, 'destination_id': destination_id, 'arm': arm,
        'observation_id': observation['observation_id'], 'generation': observation['generation'],
        'scene_token': scene['scene_token'], 'placement_request': request, 'planning_settings': settings, 'zone': zone,
        'robot_feedback': {name: {key: feedback[key] for key in ('joints_rad', 'gripper_position_rad')}
                           for name, feedback in observation['arms'].items()},
        'occupancy_bounds': scene.get('collision_layer_bounds'), 'object_height_measurement': height,
        'carrying_binding': held_collision_binding(holding, scene, arm, target_id),
        'holding': {key: holding.get(key) for key in ('instance_id', 'arm', 'owner_id', 'frame',
            'verified', 'attached', 'points_tool_m', 'uncertainty_m', 'measurement_provenance',
            'grasp_support_reference', 'attachment_evidence')},
        'destination': next(item for item in observation['objects'] if item['id'] == destination_id)}


def validate_resolution(resolution, inputs, *, require_same_feedback=True):
    """Validate immutable pose bindings; stale feedback never authorizes a cached path."""

    unsigned = {key: value for key, value in resolution.items() if key != 'resolution_id'}
    check = feedback_consistency(resolution.get('robot_feedback'), inputs['robot_feedback'])
    bound_inputs = {**inputs, 'robot_feedback': resolution.get('robot_feedback')}
    if (set(check['arms']) != {'A', 'B'} or (require_same_feedback and not check['consistent'])
            or resolution.get('input_digest') != placement_input_digest(bound_inputs, resolution.get('input_digest_version', 1))
            or resolution.get('resolution_id') != digest(unsigned) or not resolution.get('candidates')):
        raise ValueError('placement_resolution_changed')
    selection = resolution['selection_evidence']
    candidates = resolution['candidates']
    zone = inputs['zone']
    policy = zone['policy']
    grasp = inputs['holding']['grasp_support_reference']['T_world_tcp_at_grasp']
    required = inputs['planning_settings']['trajectory_collision_clearance_m']
    if (selection.get('orientation_policy') != policy or policy not in (TASK1_POLICY, OBJECT_POLICY)
            or selection['candidate_count'] != len(candidates) or len(candidates) > 32):
        raise ValueError('placement_resolution_changed')
    for row in candidates:
        goal = row['goal']
        ref = goal['release_reference']
        index = ref['candidate_index']
        if (row['candidate_id'] != f'placement-{index}' or goal['candidate_index'] != index
                or type(index) is not int or not 0 <= index < len(zone['release_candidates'])
                or policy != goal.get('source') or policy != ref['orientation_policy'] or policy != ref['height_source']
                or ref.get('object_id') != inputs['target_id'] or goal.get('destination_id') != inputs['destination_id']
                or ref.get('scene_token') != inputs['scene_token'] or ref['scene_token'] != zone['scene_token']
                or ref.get('release_mode') != inputs['placement_request']['release_mode']
                or ref['object_height_measurement'] != inputs['object_height_measurement']
                or ref['minimum_support_clearance_m'] != required
                or min(ref['support_clearance_m'], ref['gripper_support_clearance_m']) < required - 1.e-8
                or any(ref.get(k) != v for k, v in zone['release_candidates'][index].items())
                or not np.allclose(verified_pose(ref, grasp), goal['T_world_tcp'], atol=1.e-8, rtol=0)):
            raise ValueError('object_release_reference_changed')
    return check


FEEDBACK_CONSISTENCY_ATOL_RAD = 1e-6

def feedback_consistency(previous, current):
    """Preserve both snapshots; ignore only the established numerical identity noise."""
    report = {'consistent': True, 'consistency_atol_rad': FEEDBACK_CONSISTENCY_ATOL_RAD,
              'reference_feedback': deepcopy(previous), 'current_feedback': deepcopy(current), 'arms': {}}
    if not isinstance(previous, dict) or not isinstance(current, dict) or set(previous) != {'A', 'B'} or set(current) != {'A', 'B'}:
        report['consistent'] = False
        return report
    for arm in ('A', 'B'):
        left, right = previous[arm], current[arm]
        a, b = np.asarray(left['joints_rad'], float), np.asarray(right['joints_rad'], float)
        fingers = np.asarray([left['gripper_position_rad'], right['gripper_position_rad']], float)
        if a.shape != (7,) or b.shape != (7,) or not np.isfinite(np.concatenate((a, b, fingers))).all():
            report['consistent'] = False
            return report
        joint_delta = float(np.max(np.abs(a - b)))
        gripper_delta = float(fingers[1] - fingers[0])
        report['arms'][arm] = {'maximum_joint_delta_rad': joint_delta, 'gripper_delta_rad': gripper_delta}
        report['consistent'] &= max(joint_delta, abs(gripper_delta)) <= FEEDBACK_CONSISTENCY_ATOL_RAD
    return report
