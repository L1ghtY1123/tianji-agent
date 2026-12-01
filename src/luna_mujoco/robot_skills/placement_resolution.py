"""Bounded numerical candidates and provenance, independent of task policy."""
import hashlib
import json
from copy import deepcopy

import numpy as np

from ..carrying import held_collision_binding
from ..demo_placement import TCP_HEIGHT_SOURCE, release_rotation, release_tcp_z
from ..placement import held_object_height

RETRYABLE_PLACEMENT_ERRORS = {'CUROBOV2FAST_TRAJOPT_FAILED', 'CUROBOV2FAST_TRAJECTORY_COLLISION',
    'CUROBOV2FAST_PLANNING_FAILED', 'CUROBOV2FAST_NO_VALID_TRAJECTORY', 'CUROBOV2FAST_GRASP_FAILED',
    'execution_collision', 'release_height_no_valid_goal', 'release_height_no_held_ik_goal', 'placement_configuration_conflict',
    'place_goal_workspace_rejected', 'placement_release_above_container', 'placement_release_too_high'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
        default=lambda item: item.tolist()).encode()).hexdigest()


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


def resolution_input(observation, target_id, arm, scene, holding, destination_id, request, settings):
    return {'target_id': target_id, 'destination_id': destination_id, 'arm': arm,
        'observation_id': observation['observation_id'], 'generation': observation['generation'],
        'scene_token': scene['scene_token'], 'placement_request': request, 'planning_settings': settings,
        'robot_feedback': {name: {key: feedback[key] for key in ('joints_rad', 'gripper_position_rad')}
                           for name, feedback in observation['arms'].items()},
        'occupancy_bounds': scene.get('collision_layer_bounds'), 'object_height_measurement': held_object_height(holding),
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
    for candidate in resolution['candidates']:
        reference = candidate.get('goal', {}).get('release_reference', {})
        mode = inputs['placement_request']['release_mode']
        offset_field = 'container_release_bottom_clearance_m' if mode == 'container_release' else 'place_bottom_clearance_m'
        margin = inputs['planning_settings'][offset_field]
        height = inputs['object_height_measurement']
        surface = reference['release_surface_z_m']
        tcp_z = release_tcp_z(surface, height['height_m'], margin)
        grasp_tcp = inputs['holding']['grasp_support_reference']['T_world_tcp_at_grasp']
        pitch = inputs['planning_settings']['container_release_pitch_deg']
        if mode == 'container_release' and reference.get('container_release_pitch_deg') != pitch:
            raise ValueError('placement_release_orientation_changed')
        policy, rotation = release_rotation(mode, grasp_tcp, pitch, arm=inputs['arm'])
        pose = np.asarray(candidate['goal']['T_world_tcp'])
        if (reference.get('orientation_policy') != policy or pose.shape != (4, 4)
                or not np.allclose(pose[:3, :3], rotation, atol=1e-9, rtol=0)):
            raise ValueError('placement_release_orientation_changed')
        if (reference.get('height_source') != TCP_HEIGHT_SOURCE or reference.get('release_mode') != mode
                or reference.get('release_margin_m') != margin or reference.get('object_height_measurement') != height
                or not np.isclose(reference['tcp_relative_z_m'], tcp_z - surface, atol=1e-9, rtol=0)
                or not np.isclose(reference['tcp_world_z_m'], tcp_z, atol=1e-9, rtol=0)
                or not np.isclose(candidate['goal']['T_world_tcp'][2][3], reference['tcp_world_z_m'],
                                  atol=1e-9, rtol=0)):
            raise ValueError('placement_resolution_requires_fixed_height')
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
