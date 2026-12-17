"""Bind gripper feedback and the release endpoint to the selected transfer."""
import hashlib
import json
import math
from copy import deepcopy

import numpy as np

from ..task_graph.placement import ReleaseLedgerSnapshot
from ..robot.frames import tcp_position_within_tolerance
from ..planning.place import DEMO_POLICY
from ..planning.place.release_pose import JOINT_RELEASE_SOURCE, release_tcp_z
from ..robot.errors import joint_endpoint_evidence
from ..robot.gripper import position_state
from ..perception.instances.identity import valid_placement_region


def _require(condition, reason):
    if not condition:
        raise ValueError("release_verification_" + reason)


def _execution_key(evidence):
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
    digest = _execution_key(receipt)
    return digest if evidence['execution_evidence_id'] == digest else None


def _confirmed_joint_arrival(endpoint, opening, target_joints):
    try:
        arrival = joint_endpoint_evidence(opening.get('joints_rad'), target_joints)
    except (TypeError, ValueError):
        return False
    return (endpoint.get('source') == JOINT_RELEASE_SOURCE
            and arrival['reached'] and arrival == endpoint.get('joint_arrival'))


def _measured_opening(opening, endpoint, target, destination, mode):
    """Verify that arrival and gripper opening refer to the same Base sample."""
    if 'joints_rad' in opening or endpoint.get('source') == JOINT_RELEASE_SOURCE:
        arrival = endpoint.get('joint_arrival') or {}
        if not _confirmed_joint_arrival(endpoint, opening, arrival.get('target_joints_rad')):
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


def valid_container_entry(evidence, target_id, destination_id, feedback_id):
    return (evidence.get('source') == 'bound_container_release'
            and valid_delivery_receipt(evidence, target_id, destination_id, feedback_id))


def delivery_site(destination_id, release_mode):
    """Classify the destination for occupancy and subsequent station pickup only."""
    from ..workcell.named_positions import TABLE_POSITION

    if release_mode == 'container_release':
        return 'container'
    return 'station_a' if destination_id == TABLE_POSITION else 'surface'


def placement_review_matches(proof, receipt, *, status):
    """Require an independent, later three-camera observation of this release."""
    opening = receipt.get('opening_feedback') or (receipt.get('evidence') or {}).get('opening_feedback') or {}
    return (proof.get('status') == status and proof.get('source') in {'openai_responses', 'openai_decisions'}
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


def demo_endpoint(evidence):
    endpoint = evidence.get('release_endpoint') or {}
    return (evidence.get('source') == 'bound_surface_release' and evidence.get('acceptance_case') == 'station_a'
            and endpoint.get('orientation_policy') == endpoint.get('height_policy') == DEMO_POLICY)


def valid_delivery_receipt(evidence, target_id, destination_id, feedback_id):
    if evidence.get('verification_basis') == 'demo_opening':
        confirmed = (demo_endpoint(evidence) and evidence.get('placement_outcome') == 'unmeasured'
                     and 'placement_observation' not in evidence)
    else:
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
        and evidence['receipt_id'] == _execution_key({k: v for k, v in evidence.items() if k not in ('observation_id', 'receipt_id')}))


def opening_receipt(binding, release_reference, capture, visual):
    """Bind the measured opening at the planned arm endpoint to its destination."""
    zone = binding.get('placement_zone', {})
    intent = zone.get('intent', {})
    mode = intent.get('release_mode')
    _require(mode in {'container_release', 'surface_setdown'} and release_reference.get('release_mode') == mode,
             'release_mode_changed')
    box = mode == 'container_release'
    if box:
        _require(intent.get('relation') == 'inside' and zone.get('semantic_scope') == 'entire_region'
                 and release_reference.get('scene_token') == binding['scene_token']
                 and release_reference.get('rim_provenance', {}).get('entity_id') == binding['destination_id'],
                 'container_entry_geometry_binding_changed')
    validate_release_capture(capture, binding)
    _require(release_execution_evidence_id(visual) and visual.get('status') == 'released'
        and visual.get('binding_id') == binding['binding_id']
        and visual.get('observation_id') == capture['observation_id']
        and visual.get('target_id') == binding['target_id'] and visual.get('destination_id') == binding['destination_id']
        and visual.get('placement_outcome') == 'unmeasured', 'container_release_unconfirmed')
    opening = binding['evidence'].get('opening_feedback') or {}
    _require(opening.get('source') == 'tianji_base' and opening.get('session_id') == capture.get('session_id')
             and all(opening.get(k) == binding[k] for k in ('arm', 'target_id', 'destination_id', 'generation', 'scene_token'))
             and position_state(opening.get('opening', {}).get('position_counts')) == 'fully_open'
             and np.array_equal(opening.get('actual_tcp_world'), binding['release_tcp']),
             'container_opening_feedback_missing')
    if binding['evidence']['release_endpoint'].get('source') == JOINT_RELEASE_SOURCE and capture.get('source') == 'gripper_opening_event':
        _require(np.array_equal(capture['arms'][binding['arm']].get('joints_rad'), opening.get('joints_rad')),
                 'opening_joint_feedback_changed')
    position = release_position_check(binding)
    receipt = {key: deepcopy(binding[key]) for key in (
        'target_id', 'destination_id', 'arm', 'generation', 'region_id', 'placement_region',
        'layout_revision', 'binding_id', 'release_feedback_id', 'release_feedback_time')}
    receipt.update(source='bound_container_release' if box else 'bound_surface_release', status='released',
        placement_outcome='pending',
        rule='bound_release_and_empty_gripper', observation_id=capture['observation_id'],
        pre_release_measurement_observation_id=binding['observation_id'],
        identity_source='execution_chain', post_release_metric_pose_measured=False,
        visual_evidence=deepcopy(visual), opening_feedback=deepcopy(opening),
        release_position_check={key: value for key, value in position.items() if key != 'meaning'},
        release_endpoint=deepcopy(binding['evidence']['release_endpoint']))
    receipt['verification_basis'] = 'opening_feedback'
    receipt['acceptance_case'] = delivery_site(binding['destination_id'], mode)
    if receipt['acceptance_case'] == 'station_a' and zone.get('station_a_region'):
        receipt['station_a_region'] = deepcopy(zone['station_a_region'])
    if box:
        receipt['container_geometry'] = deepcopy(release_reference['rim_provenance'])
    receipt['receipt_id'] = _execution_key({key: value for key, value in receipt.items() if key != 'observation_id'})
    return receipt


def delivery_receipt(opening, review):
    if review is None:
        _require(demo_endpoint(opening) and valid_release_receipt(
            opening, opening['target_id'], opening['destination_id'], opening['release_feedback_id']),
            'demo_opening_not_bound')
        receipt = {**opening, 'verification_basis': 'demo_opening', 'placement_outcome': 'unmeasured',
                   'status': 'delivered'}
    else:
        _require(valid_release_receipt(opening, review['target_id'], review['destination_id'], review['release_feedback_id'])
                 and placement_review_matches(review, opening, status='yes'), 'placement_observation_not_bound')
        receipt = {**opening, 'verification_basis': 'visual', 'placement_outcome': 'visually_confirmed',
                   'status': 'inside' if opening['source'] == 'bound_container_release' else 'delivered',
                   'placement_observation': deepcopy(review)}
    receipt['receipt_id'] = _execution_key({k: v for k, v in receipt.items() if k not in ('observation_id', 'receipt_id')})
    return receipt


def freeze_release_execution(state, context, run_id, *, scene):
    """Keep historical release proof without any executable trajectory."""
    plan, execution = context['place_plan'], context['demo_place_execution']
    evidence = {'owner_id': run_id, **{key: state[key] for key in (
        'target_id', 'destination_id', 'arm', 'generation')},
        'destination_ref': context.get('destination', {}).get('reference_id', state['destination_id']),
        'scene': {key: deepcopy(scene[key]) for key in (
            'scene_token', 'observation_id', 'generation', 'target_id')},
        'place': {key: deepcopy(plan[key]) for key in (
            'arm', 'target_id', 'destination_id', 'generation', 'scene_token', 'observation_id',
            'carrying_binding', 'placement_request')},
        'release_reference': deepcopy(plan['goal']['release_reference']),
        # Raw sensing/map snapshots remain in their original archives. Repeating
        # them here serializes all RGBD arrays on every integrity check. Keep
        # every held execution/geometry field and its existing source IDs.
        'held': {key: deepcopy(value) for key, value in context['holding'].items()
                 if key not in {'observation', 'scene', 'scene_observation', 'identity_reference', 'scene_entities'}},
        'execution': {key: deepcopy(execution[key]) for key in ('arm', 'released', 'release_commanded')},
        **{key: deepcopy(context[key]) for key in (
            'pending_transfer', 'release_tcp', 'release_endpoint_evidence')},
        'completed_feedback': deepcopy(execution['completed_feedback'])}
    if context['release_endpoint_evidence'].get('source') == JOINT_RELEASE_SOURCE:
        evidence['place']['release_joints_rad'] = deepcopy(plan['phases']['place']['positions_rad'][-1])
    if 'placement_zone' in plan:
        evidence['place']['placement_zone'] = deepcopy(plan['placement_zone'])
    evidence['execution']['stages'] = {
        'release_collision_check': deepcopy(execution['stages']['release_collision_check'])}
    evidence['sha256'] = _execution_key(evidence)
    return evidence


def release_execution_context(state, context, run_id):
    evidence = context.get('release_execution_evidence')
    if evidence is None:
        return context
    _require(evidence.get('owner_id') == run_id
             and all(evidence.get(key) == state.get(key) for key in (
                 'target_id', 'destination_id', 'arm', 'generation'))
             and evidence.get('sha256') == _execution_key(evidence), 'execution_evidence_changed')
    return {**context, 'release_scene': deepcopy(evidence['scene']), 'place_plan': evidence['place'],
        'holding': evidence['held'], 'demo_place_execution': evidence['execution'],
        **{key: evidence[key] for key in ('pending_transfer', 'release_tcp', 'release_endpoint_evidence')}}


def build_release_binding(state, context, ledger: ReleaseLedgerSnapshot, run_id, release, *, scene):
    """Check the actual held/attachment/place/release records before any visual request."""
    context = release_execution_context(state, context, run_id)
    target, arm, generation = state["target_id"], state["arm"], state["generation"]
    scene = context.get('release_scene', scene)
    plan, holding = context['place_plan'], context['holding']
    execution = context.get("demo_place_execution", {})
    pending = context.get("pending_transfer", {})
    record = ledger.record
    _require(target == ledger.target_id == ledger.current_id and record.get("status") != "completed"
             and target not in ledger.completed_ids and not pending.get("verified"), "target_already_completed")
    expected = {"arm": arm, "instance_id": target, "generation": generation,
                "scene_token": scene["scene_token"], "observation_id": scene["observation_id"], "owner_id": run_id}
    _require(arm in {"A", "B"} and ledger.bound_arm == arm, "arm_changed")
    _require(scene.get("generation") == generation and scene.get("target_id") == target, "scene_changed")
    for binding in (holding, plan.get("carrying_binding", {})):
        _require(all(binding.get(key) == value for key, value in expected.items()), "holding_binding_changed")
    _require(plan.get("arm") == arm and plan.get("target_id") == target
             and plan.get("destination_id") == state["destination_id"]
             and all(plan.get(key) == expected[key] for key in ("generation", "scene_token", "observation_id")),
             "place_binding_changed")
    held = holding.get("verification", {})
    attachment = holding.get("attachment_evidence", {})
    _require(held.get("success") is True and held.get("status") == "held"
             and held.get("feedback_id") == f"feedback-{generation}-{held.get('feedback_time')}"
             and state["facts"].get("grasp_completed"), "held_evidence_missing")
    _require(attachment.get("attached") is True and attachment.get("scene_token") == scene["scene_token"],
             "attachment_evidence_missing")
    check = execution.get("stages", {}).get("release_collision_check", {})
    _require(execution.get("arm") == arm and execution.get("released") is True
             and execution.get("release_commanded") is True
             and check.get("collision_free") is True and check.get("attached") is True
             and check.get("scene_token") == scene["scene_token"]
             and check.get("carrying_owner_id") == run_id,
             "place_execution_incomplete")
    _require(pending.get("target_id") == target and pending.get("destination_id") == state["destination_id"]
             and pending.get("scene_token") == scene["scene_token"]
             and np.array_equal(pending.get("release_tcp"), context.get("release_tcp")),
             "pending_transfer_changed")
    release_time, held_time = release.get("feedback_time"), held.get("feedback_time")
    _require(type(release_time) in (int, float) and math.isfinite(release_time)
             and type(held_time) in (int, float) and math.isfinite(held_time) and held_time <= release_time
             and release.get("feedback_id") == f"feedback-{generation}-{release_time}"
             and release.get("success") is True and release.get("release_commanded") is True
             and release.get("released") is True and release.get("execution_completed") is True
             and record.get("release_feedback_id") == release["feedback_id"], "release_feedback_invalid")
    placement = ledger.placement_request
    _require(plan.get("placement_request") == placement and placement.get("object_id") == target,
             "placement_region_changed")
    current = ledger.visual_progress
    _require(valid_placement_region(current) and current["placement_region"].get("layout_revision")
             == placement.get("layout_revision"), "placement_region_invalid")
    binding = {**expected, "target_id": target, "destination_id": state["destination_id"],
        "region_id": current["region_id"],
        "layout_revision": placement["layout_revision"], "placement_region": deepcopy(current["placement_region"]),
        "transfer_index": ledger.transfer_index, "release_feedback_id": release["feedback_id"],
        "release_feedback_time": release_time, "held_feedback_id": held["feedback_id"],
        "release_tcp": deepcopy(context["release_tcp"]),
        "identity_source": "execution_chain", "source": "validated_held_attachment_place_release",
        "evidence": {"held": deepcopy(held), "attachment": deepcopy(attachment),
                     "release_endpoint": deepcopy(context["release_endpoint_evidence"]),
                     "opening_feedback": deepcopy(pending.get("opening_feedback")),
                     "release_collision_check": deepcopy(check), "physical_release": deepcopy(release)}}
    if context['release_endpoint_evidence'].get('source') == JOINT_RELEASE_SOURCE:
        binding['planned_release_joints_rad'] = deepcopy(
            plan['release_joints_rad'] if 'release_joints_rad' in plan else plan['phases']['place']['positions_rad'][-1])
    if 'verified_perf_counter_ns' in release:
        binding["release_verified_perf_counter_ns"] = release["verified_perf_counter_ns"]
    if 'placement_zone' in plan:
        binding['placement_zone'] = deepcopy(plan['placement_zone'])
    planned = (plan.get('goal', {}).get('release_reference')
               or context.get('release_execution_evidence', {}).get('release_reference', {}))
    binding['planned_release_world_m'] = deepcopy(planned['position_world_m'])
    binding['object_release_reference'] = deepcopy(planned)
    binding['planned_object_reference_world_m'] = deepcopy(planned['object_reference_world_m'])
    for k in ('minimum_support_clearance_m', 'release_surface_z_m', 'tcp_relative_z_m', 'object_height_measurement', 'release_margin_m'):
        if k in planned:
            binding[k] = deepcopy(planned[k])
    rim = planned.get('rim_provenance')
    if rim is not None:
        binding['destination_geometry'] = deepcopy(rim)
    binding["binding_id"] = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return binding


def validate_release_capture(capture, binding):
    digest = hashlib.sha256(json.dumps({key: value for key, value in binding.items() if key != 'binding_id'},
                                      sort_keys=True, allow_nan=False).encode()).hexdigest()
    _require(binding.get('binding_id') == digest, 'release_binding_integrity_changed')
    _require(release_identity_confirmed(binding), 'held_identity_binding_missing')
    _require(capture.get("generation") == binding["generation"]
             and capture.get("observation_id") and capture["observation_id"] != binding["observation_id"],
             "capture_binding_invalid")
    timestamp = capture.get("time")
    _require(type(timestamp) in (int, float) and math.isfinite(timestamp)
             and timestamp >= binding["release_feedback_time"], "capture_not_after_release")
    if capture.get('source') == 'gripper_opening_event':
        from .grasp_verification import gripper_feedback_state

        opening = binding['evidence']['opening_feedback']
        arm = binding['arm']
        _require(opening.get('source') == 'tianji_base' and opening.get('arm') == capture.get('arm') == arm
                 and opening.get('generation') == capture['generation']
                 and opening.get('event_id') == capture['observation_id']
                 and capture.get('session_id') == opening.get('session_id') and bool(opening.get('session_id'))
                 and capture.get('feedback_id') == binding['release_feedback_id']
                 and timestamp == opening.get('release_feedback_time') == binding['release_feedback_time']
                 and not capture.get('views') and opening.get('opening') ==
                     gripper_feedback_state(capture, arm, opening=True)['measured']
                 and np.array_equal(capture['arms'][arm].get('tcp'), opening.get('actual_tcp_world'))
                 and valid_placement_region(binding), 'opening_event_binding_invalid')
        return
    verified_at = binding.get("release_verified_perf_counter_ns")
    if verified_at is not None:
        captured_at = capture.get("captured_perf_counter_ns")
        _require(type(verified_at) is int and verified_at >= 0
                 and type(captured_at) is int
                 and captured_at > verified_at, "capture_not_after_release")
    else:
        # Historical captures can prove ordering with strictly increasing
        # simulation time; equal ticks require the real acquisition timestamp.
        _require(timestamp > binding["release_feedback_time"], "capture_not_after_release")
    from .grasp_verification import WRIST_CAMERAS
    cameras = set(capture.get('views', {}))
    if capture.get('source') in {'gripper_feedback', 'gripper_wrist_rgbd', 'gripper_scene_rgbd'}:
        expected = {'gripper_feedback': set(), 'gripper_wrist_rgbd': {WRIST_CAMERAS[binding['arm']]},
                    'gripper_scene_rgbd': {'3', '2', '1'}}[capture['source']]
        opening = binding['evidence'].get('opening_feedback')
        if opening:
            _require(capture.get('session_id') == opening.get('session_id'), 'gripper_session_changed')
        _require(cameras == expected and capture.get('arm') == binding['arm']
                 and capture.get('feedback_id') and capture.get('session_id'), 'gripper_sample_binding_invalid')
    else:
        _require(cameras == {'1', '2', '3'}, 'release_capture_source_invalid')
    _require(valid_placement_region(binding), "placement_region_invalid")


def release_identity_confirmed(binding):
    """Accept holding evidence for this target, arm, scene and run."""
    held = binding.get('evidence', {}).get('held', {})
    identity = held.get('identity_binding') or {}
    accepted = (identity.get('source') == 'continuous_grasp_execution'
        and identity.get('visual_identity_verified') is False
        and identity.get('outcome') == held.get('target_identity_outcome') == 'execution_assumed'
        and held.get('holding_presence', {}).get('status') == 'yes'
        and bool(held.get('observation_id'))
        and identity.get('holding_observation_id') == held['observation_id']
            == held['holding_presence'].get('observation_id'))
    return (accepted and held.get('success') is True and held.get('status') == 'held'
        and all(held.get(key) == binding.get(key) and binding.get(key) is not None
                for key in ('target_id', 'arm', 'generation'))
        and all(identity.get(key) == binding.get(key) and binding.get(key) is not None
                for key in ('target_id', 'arm', 'generation', 'owner_id', 'scene_token'))
        and identity.get('source_observation_id') == binding.get('observation_id')
        and bool(identity.get('reference_observation_id')))


def release_position_check(binding):
    """Check opening-time joints and the destination binding, with support for archived TCP receipts."""
    endpoint = binding.get('evidence', {}).get('release_endpoint', {})
    try:
        actual = np.asarray(binding['release_tcp'], float)
        reference = np.asarray(endpoint['tool_reference_point_m'], float)
        target = np.asarray(binding['planned_release_world_m'], float)
        center = np.asarray(binding['placement_region']['center_world_xy_m'], float)
        from ..planning.place import DEMO_POLICY, OBJECT_POLICY
        from ..planning.place.object_goals import verified_pose
        policy = endpoint.get('height_policy')
        displacement = policy in (DEMO_POLICY, OBJECT_POLICY)
        _require(actual.shape == (4, 4) and reference.shape == (3,) and target.shape == (3,)
                 and center.shape == (2,) and np.isfinite(actual).all() and np.isfinite(reference).all()
                 and np.isfinite(target).all() and (displacement or np.allclose(center, target[:2], atol=1e-9, rtol=0)),
                 'numeric_position_invalid')
        point = actual[:3, :3] @ reference + actual[:3, 3]
        if displacement:
            proof = binding['object_release_reference']
            commanded = verified_pose(proof, proof['T_world_tcp_at_grasp'])
            zone = binding['placement_zone']
            index = proof['candidate_index']
            _require(policy == proof['orientation_policy'] == zone['policy']
                     and index == endpoint['placement_index'] and 0 <= index < len(zone['release_candidates'])
                     and all(proof.get(k) == v for k, v in zone['release_candidates'][index].items())
                     and np.allclose(endpoint['target_tcp_world'], commanded, atol=1.e-8, rtol=0)
                     and proof['input_sha256'] == endpoint['candidate_input_sha256']
                     and np.allclose(target, commanded[:3, 3], atol=1e-8, rtol=0)
                     and np.allclose(endpoint['target_tcp_z_world'], commanded[:3, 2], atol=1e-8, rtol=0),
                     'object_release_reference_changed')
        # Fixed placements and archived receipts bind their original surface measurements.
        height, margin, surface = binding['object_height_measurement'], binding['release_margin_m'], binding['release_surface_z_m']
        if displacement:
            minimum_gap = binding.get('minimum_support_clearance_m', margin)
            _require(endpoint.get('minimum_support_clearance_m', margin) == minimum_gap
                     and endpoint['gripper_support_clearance_m'] >= minimum_gap - 1e-8
                     and endpoint['object_support_clearance_m'] >= minimum_gap - 1e-8, 'object_release_reference_changed')
            _require(np.allclose(target[:2], commanded[:2, 3], atol=1.e-9, rtol=0), 'object_release_reference_changed')
        requested_z = commanded[2, 3] if displacement else release_tcp_z(surface, height['height_m'], margin)
        _require(height['instance_id'] == binding['target_id'] and endpoint['object_height_m'] == height['height_m']
                 and endpoint['release_margin_m'] == margin
                 and np.isclose(binding['tcp_relative_z_m'], requested_z - surface, atol=1e-9, rtol=0)
                 and np.isclose(target[2], requested_z, atol=1e-9, rtol=0), 'numeric_position_invalid')
        elevation = {'release_surface_z_m': surface, 'target_tcp_relative_z_m': binding['tcp_relative_z_m'],
                     'object_height_m': height['height_m'], 'release_margin_m': margin, 'actual_tcp_relative_z_m': float(point[2] - surface)}
        container = binding.get('placement_zone', {}).get('intent', {}).get('release_mode') == 'container_release'
        _require(endpoint['at_release_goal'] is True
                 and np.allclose(endpoint['target_reference_world_m'], target, atol=1e-9, rtol=0)
                 and (endpoint.get('release_mode') == 'container_release') == container
                 and np.allclose(endpoint['actual_tcp_world'], actual, atol=1e-9, rtol=0)
                 and np.allclose(endpoint['actual_reference_world_m'], point, atol=1e-9, rtol=0),
                 'numeric_position_invalid')
        if endpoint.get('source') == JOINT_RELEASE_SOURCE or 'planned_release_joints_rad' in binding:
            opening = binding['evidence']['opening_feedback']
            _require(_confirmed_joint_arrival(endpoint, opening, binding['planned_release_joints_rad']),
                     'opening_joint_endpoint_unconfirmed')
            arrival = {'joint_arrival': deepcopy(endpoint['joint_arrival'])}
        else:
            # Stored receipts predate encoder-based arrival and retain their original evidence.
            error = float(np.linalg.norm(point - target))
            _require(endpoint.get('source') == 'configured_front_tcp_and_actual_tcp'
                     and tcp_position_within_tolerance(error)
                     and np.isclose(endpoint['position_error_m'], error, atol=1e-9, rtol=0), 'numeric_position_invalid')
            arrival = {'position_error_m': error}
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError('release_verification_numeric_position_missing') from error
    return {'source': endpoint['source'], 'time_scope': 'at_gripper_opening_before_current_images',
        'reference_xy_m': point[:2].tolist(), 'reference_world_m': point.tolist(),
        'target_reference_world_m': target.tolist(), **arrival, 'endpoint_source': 'completed_motion_phase',
        **elevation,
        'reference_kind': policy if displacement else 'configured_front_tcp',
        'meaning': 'Opening-time TCP feedback from the completed release phase; landing pose is unmeasured.'}


def verify_release_result(capture, binding):
    """Read measured opening on the bound arm and release event."""
    from ..perception.observation_requirements import assessment
    from .grasp_verification import gripper_feedback_state

    validate_release_capture(capture, binding)
    feedback = gripper_feedback_state(capture, binding['arm'], opening=True)
    state = feedback['measured'].get('position_state')
    if state is None:
        from ..robot.errors import BaseFeedbackError
        raise BaseFeedbackError('current_jaw_feedback_missing')
    released = 'yes' if state == 'fully_open' else 'no'
    holding = 'no' if released == 'yes' else 'unknown'
    evidence = {'source': 'measured_gripper_opening', 'request_hash': None, 'camera_ids': [], 'model_called': False}
    raw_answers = []
    outcome = 'unmeasured'
    status = 'released' if released == 'yes' else 'rejected'
    judgments = {'target_released': released}
    observation = assessment(judgments, {'target_released': 'yes'}, capture['observation_id'])
    visual = {key: deepcopy(binding[key]) for key in ('binding_id', 'target_id', 'destination_id', 'arm',
        'generation', 'region_id', 'layout_revision', 'placement_region', 'release_feedback_id')}
    visual.update(source='bound_release_execution', identity_source='execution_chain', status=status,
        observation_id=capture['observation_id'], post_release_metric_pose_measured=False,
        support_entity_id=(binding.get('placement_zone') or {}).get('support_entity_id', binding['destination_id']),
        placement_outcome=outcome, verification_steps={'holding_presence': holding,
            'destination': 'not_checked'},
        holding_presence={'status': holding, 'source': evidence.get('source'), 'feedback': feedback},
        verification_time=capture['time'], verification_perf_counter_ns=capture.get('captured_perf_counter_ns'),
        wrist_error=capture.get('wrist_error'), judgments=judgments, answers=raw_answers,
        request_hash=evidence.get('request_hash'), camera_ids=evidence.get('camera_ids', []),
        observation_assessment=observation)
    if capture.get('source') == 'gripper_opening_event':
        visual['measurement_checkpoint'] = 'at_release_waypoint'
    visual['execution_evidence_id'] = _execution_key(visual)
    return {'visual_evidence': visual, 'evidence': {**evidence, 'answers': raw_answers},
            'demo_objects_check': {'status': 'not_requested'}, 'observation_assessment': observation,
            'binding_id': binding['binding_id'], 'observation_id': capture['observation_id'], 'geometry_updated': False}
