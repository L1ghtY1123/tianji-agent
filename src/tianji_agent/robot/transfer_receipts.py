"""Verify immutable release and delivery evidence without invoking skills or planning."""
import hashlib
import json

import numpy as np

from .errors import joint_endpoint_evidence
from .gripper import position_state

JOINT_RELEASE_SOURCE = 'planned_release_joints_and_base_feedback'


def execution_key(evidence):
    return hashlib.sha256(json.dumps({key: value for key, value in evidence.items() if key != 'sha256'},
        sort_keys=True, allow_nan=False, default=lambda value: value.tolist()).encode()).hexdigest()


def release_execution_evidence_id(evidence):
    """Validate a Base release measurement, including a measured failure to open."""
    if (evidence.get('source') != 'bound_release_execution' or not evidence.get('execution_evidence_id')
            or evidence.get('identity_source') != 'execution_chain' or evidence.get('placement_outcome') != 'unmeasured'
            or evidence.get('post_release_metric_pose_measured') is not False or evidence.get('arm') not in {'A', 'B'}
            or type(evidence.get('generation')) is not int
            or not all(evidence.get(k) for k in ('observation_id', 'binding_id', 'target_id',
                                                  'destination_id', 'release_feedback_id'))):
        return None
    presence = evidence.get('holding_presence') or {}
    feedback = presence.get('feedback') or {}
    measured = feedback.get('measured') or {}
    state = position_state(measured.get('position_counts'))
    if (presence.get('source') != 'measured_gripper_opening' or measured.get('source') != 'tianji_base'
            or state is None or state != measured.get('position_state')
            or any(feedback.get(k) != evidence[k] for k in ('arm', 'generation', 'observation_id'))):
        return None
    expected = ('released', 'yes', 'no') if state == 'fully_open' else ('rejected', 'no', 'unknown')
    if (evidence.get('status'), (evidence.get('judgments') or {}).get('target_released'), presence.get('status')) != expected:
        return None
    receipt = {k: v for k, v in evidence.items() if k != 'execution_evidence_id'}
    digest = execution_key(receipt)
    return digest if evidence['execution_evidence_id'] == digest else None


def confirmed_joint_arrival(endpoint, opening, target_joints):
    try:
        arrival = joint_endpoint_evidence(opening.get('joints_rad'), target_joints)
    except (TypeError, ValueError):
        return False
    return (endpoint.get('source') == JOINT_RELEASE_SOURCE
            and arrival['reached'] and arrival == endpoint.get('joint_arrival'))


def _measured_opening(opening, endpoint, target, destination, mode):
    """Verify that arrival and gripper opening refer to the same Base sample."""
    arrival = endpoint.get('joint_arrival') or {}
    if not confirmed_joint_arrival(endpoint, opening, arrival.get('target_joints_rad')):
        return False
    sample = opening.get('opening') or {}
    tcp = opening.get('actual_tcp_world')
    return bool(target and destination and opening.get('target_id') == target
        and opening.get('destination_id') == destination and opening.get('arm') in {'A', 'B'}
        and opening.get('session_id') and opening.get('scene_token') and type(opening.get('generation')) is int
        and sample.get('source') == 'tianji_base' and position_state(sample.get('position_counts')) == 'fully_open'
        and endpoint.get('release_mode') == mode and endpoint.get('at_release_goal') is True
        and tcp is not None and np.shape(tcp) == (4, 4) and np.array_equal(tcp, endpoint.get('actual_tcp_world')))


def measured_container_opening(opening, endpoint, geometry, target, destination):
    return (_measured_opening(opening, endpoint, target, destination, 'container_release')
            and geometry.get('entity_id') == destination and geometry.get('generation') == opening['generation']
            and geometry.get('scene_token') == opening['scene_token'])


def delivery_site(destination_id, release_mode):
    """Classify the commanded release independently of its observed outcome."""
    from ..workcell.named_positions import TABLE_POSITION

    if release_mode == 'container_release':
        return 'container'
    return 'station_a' if destination_id == TABLE_POSITION else 'surface'


def confirmed_region(receipt, destination_ref):
    """The station specifies release XY. Only the supporting table is confirmed visually."""
    if receipt['acceptance_case'] == 'station_a':
        return receipt['visual_evidence']['support_entity_id']
    return destination_ref


def placement_review_matches(proof, receipt, *, status):
    """Require an independent, later three-camera observation of this release."""
    opening = receipt.get('opening_feedback') or (receipt.get('evidence') or {}).get('opening_feedback') or {}
    return (proof.get('status') == status and proof.get('source') == 'openai_responses'
            and proof.get('request_hash') and proof.get('observation_id')
            and proof['observation_id'] not in (opening.get('event_id'), (receipt.get('visual_evidence') or {}).get('observation_id'))
            and proof.get('session_id') == opening.get('session_id') and proof.get('session_id')
            and type(proof.get('frame_time')) in (int, float)
            and type(opening.get('release_feedback_time')) in (int, float)
            and proof['frame_time'] > opening['release_feedback_time']
            and isinstance(proof.get('camera_ids'), (tuple, list))
            and all(proof['camera_ids'].count(k) == 1 for k in ('1', '2', '3')) and len(proof['camera_ids']) == 3
            and all(proof.get(k) == receipt.get(k) and receipt.get(k) is not None
                    for k in ('target_id', 'destination_id', 'arm', 'generation', 'binding_id', 'release_feedback_id')))


def valid_delivery_receipt(evidence, target_id, destination_id, feedback_id):
    confirmed = (evidence.get('verification_basis') == 'visual'
                 and evidence.get('placement_outcome') == 'visually_confirmed'
                 and placement_review_matches(evidence.get('placement_observation') or {}, evidence, status='yes'))
    return confirmed and _valid_receipt(evidence, target_id, destination_id, feedback_id)


def valid_release_receipt(evidence, target_id, destination_id, feedback_id):
    return (evidence.get('verification_basis') == 'opening_feedback'
            and evidence.get('placement_outcome') == 'pending'
            and _valid_receipt(evidence, target_id, destination_id, feedback_id))


def _valid_receipt(evidence, target_id, destination_id, feedback_id):
    source = evidence.get('source')
    if source not in {'bound_container_release', 'bound_surface_release'}:
        return False
    visual = evidence.get('visual_evidence') or {}
    opening = evidence.get('opening_feedback') or {}
    endpoint = evidence.get('release_endpoint') or {}
    fields = ('target_id', 'destination_id', 'arm', 'observation_id', 'binding_id', 'release_feedback_id', 'generation')
    if source == 'bound_container_release':
        measured = measured_container_opening(opening, endpoint, evidence.get('container_geometry') or {}, target_id, destination_id)
        status = 'inside'
    else:
        measured = _measured_opening(opening, endpoint, target_id, destination_id, 'surface_setdown')
        status = 'delivered'
    if evidence.get('verification_basis') == 'opening_feedback':
        status = 'released'
    if evidence.get('acceptance_case') != delivery_site(destination_id, endpoint.get('release_mode')):
        return False
    return bool(measured and evidence.get('receipt_id') and endpoint.get('at_release_goal') is True
        and evidence.get('status') == status and evidence.get('rule') == 'bound_release_and_empty_gripper'
        and evidence.get('target_id') == target_id and evidence.get('destination_id') == destination_id
        and feedback_id and evidence.get('release_feedback_id') == feedback_id
        and all(evidence.get(key) is not None and evidence[key] == visual.get(key) for key in fields)
        and opening.get('source') == 'tianji_base'
        and all(opening.get(k) == evidence[k] for k in ('arm', 'generation'))
        and visual.get('placement_outcome') == 'unmeasured'
        and visual.get('status') == 'released' and visual.get('holding_presence', {}).get('status') == 'no'
        and evidence.get('post_release_metric_pose_measured') is False and release_execution_evidence_id(visual)
        and evidence['receipt_id'] == execution_key({k: v for k, v in evidence.items() if k not in ('observation_id', 'receipt_id')}))
