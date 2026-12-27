"""Bind measured gripper feedback and the independent placement review to one transfer."""
from copy import deepcopy
from time import perf_counter_ns

from ..robot.errors import DiagnosticError
from ..robot.transfer_receipts import valid_release_receipt


def record_release_opening(runner, context, events, release_check):
    """Persist the actual gripper event even if withdrawing the arm then fails."""
    from ..planning.place.release_pose import release_endpoint_evidence
    from ..memory.contracts import ObjectMotionReceipt, ObjectOperation
    from ..robot.gripper import gripper_feedback_state
    from ..robot.transfer_receipts import delivery_site

    plan = context['place_plan']
    reference = plan['goal']['release_reference']
    arm, target, destination = runner.state['arm'], runner.state['target_id'], runner.state['destination_id']
    for event in events:
        if event.get('closed') is not False or event.get('phase') != 'place':
            continue
        completion, feedback = event['receipt'], event['feedback']
        session = context['latest_capture']['session_id']
        if (feedback.get('source') != 'tianji_base' or event.get('arm') != arm
                or feedback['generation'] != runner.state['generation'] or not session or feedback.get('session_id') != session
                or completion.get('physical_completion_confirmed') is not True
                or plan['target_id'] != target or plan['destination_id'] != destination or plan['arm'] != arm):
            continue
        key = f"{runner.run_id}:{runner.state['current_step']['invocation_id']}"
        opening = gripper_feedback_state({**feedback, 'observation_id': key}, arm, opening=True)['measured']
        opened = opening.get('position_state') == 'fully_open'
        kind = 'release_opened' if opened else 'release_commanded'
        tcp = feedback['arms'][arm]['tcp']
        event_id = f"{key}:open:{feedback['time']}"
        if (context.get('release_feedback_sample') or {}).get('observation_id') == event_id:
            return True
        proof = {'source': 'tianji_base', 'event_id': event_id, 'target_id': target, 'destination_id': destination, 'arm': arm,
            'session_id': feedback['session_id'], 'generation': feedback['generation'], 'scene_token': plan['scene_token'],
            'release_feedback_time': feedback['time'], 'opening': opening, 'actual_tcp_world': deepcopy(tcp),
            'joints_rad': deepcopy(feedback['arms'][arm]['joints_rad'])}
        holding = context['holding']
        carrying = {'source': 'verified_holding_and_actual_open_waypoint', 'destination_id': destination,
            'source_observation_id': holding['observation_id'],
            'grasp_verification_observation_id': holding['verification']['observation_id'],
            'grasp_verification_source': holding['verification']['source'],
            'object_reference_world_m': [row[3] for row in tcp[:3]], 'T_world_tcp': deepcopy(tcp),
            'scope': 'Rigid carrying prediction at opening; landing is unmeasured.'}
        motion = ObjectMotionReceipt(entity_id=target, kind=kind, arm=arm, generation=feedback['generation'],
            feedback_time_s=feedback['time'], evidence={**proof, 'carried_geometry_at_open': carrying})
        runner.memory.record_operation(ObjectOperation(entity_id=target, event_key=key + ':' + kind,
            kind=kind, last_motion_receipt=motion, evidence=proof))
        context['release_opening_feedback'] = proof
        if not opened:
            return
        endpoint = release_endpoint_evidence(plan, holding, feedback['arms'][arm])
        if not endpoint['at_release_goal']:
            return
        zone = plan['placement_zone']
        box = reference['release_mode'] == 'container_release'
        entry = {**proof, 'source': 'measured_open_at_container_goal' if box else 'measured_open_at_surface_goal',
            'placement_region': {'polygon_world_xy_m': zone['polygon_world_xy_m'], 'floor_z_m': zone['floor_z_m']},
            'release_endpoint': endpoint, 'post_release_metric_pose_measured': False}
        entry['acceptance_case'] = delivery_site(destination, reference['release_mode'])
        if box:
            entry['container_geometry'] = deepcopy(reference['rim_provenance'])
        field = 'box_release_feedback' if box else 'surface_release_feedback'
        kind = 'box_open' if box else 'surface_open'
        runner.memory.record_operation(ObjectOperation(entity_id=target, event_key=key + ':' + kind,
            kind=kind + '_at_goal', transport_status='released',
            **{field: entry}, evidence=entry))
        _bind_opening(runner, context, feedback, proof, endpoint, release_check)
        return True


def _bind_opening(runner, context, feedback, opening, endpoint, release_check):
    """Bind the opening at the waypoint, before retreat or any later review."""
    from ..robot_skills.transfer_receipts import (
        build_release_binding, freeze_release_execution, verify_release_result,
    )
    from ..perception.geometry.observation_geometry import observed_object

    target, arm, destination = opening['target_id'], opening['arm'], opening['destination_id']
    plan, holding = context['place_plan'], context['holding']
    reference = plan['goal']['release_reference']
    stamp = feedback['time']
    feedback_id = f"feedback-{feedback['generation']}-{stamp}"
    capture = {'source': 'gripper_opening_event', 'observation_id': opening['event_id'],
        'feedback_id': feedback_id, 'arm': arm, 'captured_perf_counter_ns': perf_counter_ns(),
        'time': stamp, 'generation': feedback['generation'], 'session_id': feedback['session_id'],
        'arms': {arm: deepcopy(feedback['arms'][arm])}}
    physical = {'success': True, 'status': 'confirmed', 'source': 'tianji_base',
        'verification_scope': 'release_waypoint', 'execution_completed': True,
        'release_commanded': True, 'released': True, 'feedback_id': feedback_id, 'feedback_time': stamp}
    tcp = opening['actual_tcp_world']
    context.update(release_tcp=tcp, release_endpoint_evidence=endpoint,
        pending_transfer={'release_mode': reference['release_mode'], 'opening_feedback': opening,
            'target_id': target, 'destination_id': destination,
            'destination_kind': observed_object(context['observation'], destination)['kind'],
            'scene_token': plan['scene_token'], 'release_tcp': tcp,
            'selected_grasp_tcp': deepcopy(holding['grasp_support_reference']['T_world_tcp_at_grasp']),
            **({'release_height_m': reference['tcp_relative_z_m']} if 'tcp_relative_z_m' in reference else {})})
    waypoint = {'arm': arm, 'released': True, 'release_commanded': True,
        'stages': {'release_collision_check': release_check},
        'completed_feedback': {'generation': feedback['generation'], 'time': stamp}}
    scene = runner.memory.collision.scene
    execution = freeze_release_execution(runner.state, {**context, 'demo_place_execution': waypoint},
                                        runner.run_id, scene=scene)
    context['release_execution_evidence'] = execution
    runner.task_progress.record_release(target, feedback_id=feedback_id)
    binding = build_release_binding(runner.state, context, runner.task_progress.release_snapshot(target, destination),
                                    runner.run_id, physical, scene=scene)
    evidence = verify_release_result(capture, binding)['visual_evidence']
    attempt = {'target_id': target, 'physical_release': physical}
    context.update(
        release_feedback_sample=capture, release_verification_attempt=attempt,
        release_binding=binding, visual_result=evidence)
    for key in ('post_place_capture', 'delivery_receipt', 'delivery_view', 'placement_conditions_result'):
        context.pop(key, None)
    context.pop('holding')
    runner.holding_state = None
    runner.state['visual_result'] = evidence
    runner.state['facts'].update(released=True, grasp_held=False, attached=True, place_verification_completed=False,
                                 place_evidence_pending=True, table_release_verified=False)
    runner.emit('release_verification_binding', '本次开爪的执行链与目标 ID', binding)
    from ..robot_skills.transfer_receipts import opening_receipt

    receipt = opening_receipt(binding, reference, capture, evidence)
    context['release_receipt'] = receipt
    context['pending_transfer']['verified'] = True
    context['place_verification'] = {**physical, 'execution_key': execution['sha256'],
        'verification_basis': 'opening_feedback', 'visual_evidence': evidence, 'placement_outcome': 'pending'}
    runner.memory.record_release(execution, attempt, context['place_verification'])
    runner.emit('placement_pending', '已开爪，待上撤并回观测位后验放', receipt)


def require_release_frame(controller, context, capture):
    receipt = context.get('release_receipt') or {}
    frame = capture['observation_id']
    target, destination = receipt.get('target_id'), receipt.get('destination_id')
    transfer = context.get('pending_transfer') or {}
    retreat = context.get('place_retreat_feedback') or {}
    field = 'box_release_feedback' if receipt.get('source') == 'bound_container_release' else 'surface_release_feedback'
    opening = controller.memory.objects.entities().get(target, {}).get(field) or {}
    if (not target or not destination or transfer.get('verified') is not True
            or transfer.get('target_id') != target or transfer.get('destination_id') != destination
            or not valid_release_receipt(receipt, target, destination, receipt.get('release_feedback_id'))
            or not opening.get('event_id') or opening['event_id'] != receipt['observation_id']
            or any(opening.get(k) != receipt['opening_feedback'].get(k) for k in
                   ('target_id', 'destination_id', 'arm', 'session_id', 'generation', 'scene_token', 'release_feedback_time'))
            or receipt['observation_id'] != capture.get('release_sample_id')
            or not (opening['session_id'] == retreat.get('session_id') == capture['session_id'])
            or not (receipt['generation'] == retreat.get('generation') == capture['generation'] == controller.state['generation'])
            or any(view['capture_time'] <= retreat['time'] for view in capture['views'].values())):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    return receipt


def confirm_placement(runner, context, review):
    """Commit one delivery from its release and matching post-retreat visual review."""
    from ..robot_skills.transfer_receipts import delivery_receipt

    binding = context['release_binding']
    evidence = context['release_receipt']['visual_evidence']
    target, destination = binding['target_id'], binding['destination_id']
    attempt = context['release_verification_attempt']
    physical = attempt['physical_release']
    execution = context['release_execution_evidence']
    receipt = delivery_receipt(context['release_receipt'], review)
    if not runner.task_progress.confirm_delivery(target, receipt):
        raise ValueError('delivery_receipt_binding_changed')
    box = receipt['source'] == 'bound_container_release'
    completed = runner.task_progress.records[target]['status'] == 'completed'
    field = 'container_entry' if box else 'surface_release'
    result = {**physical, 'execution_key': execution['sha256'], 'verification_scope': receipt['source'],
        'verification_basis': receipt['verification_basis'], 'visual_evidence': evidence,
        'verification_steps': {**evidence['verification_steps'], 'destination': receipt['verification_basis']},
        field: receipt, 'placement_outcome': receipt['placement_outcome'], 'reason': None}
    runner.memory.record_release(execution, attempt, result, review=review)
    context['place_verification'] = result
    product = context.get('pending_unpack_product') or {}
    if product.get('id') == target and product['input_entity_id'] in runner.task_progress.completed_input_ids():
        context.pop('pending_unpack_product', None)
    if completed or box:
        context['delivery_receipt'] = receipt
    runner.state['facts'].update(place_evidence_pending=False,
                                table_release_verified=not box and destination == runner.task_bindings.get('work_area_id'))
    runner.emit('container_entry_confirmed' if box else 'surface_release_confirmed',
                '视觉确认放置效果，已登记交付', receipt)
    return result
