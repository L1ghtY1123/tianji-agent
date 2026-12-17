"""Receipt-bound containment history backed by anonymous TSDF updates."""
from copy import deepcopy
from time import perf_counter_ns


def occupancy_record(request, previous=None):
    return {**deepcopy(previous or {}), 'status': 'stale', 'source': 'container_contents_pending',
        'container_id': request['container_id'], 'entry_receipt_id': request['receipt_id'],
        'release_binding_id': request['binding_id'], 'object_pose_measured': False,
        'layer_names': list((previous or {}).get('layer_names', ()))}


def completed_deliveries(entities):
    """Only the last terminal transfer may retire a measured object from active geometry."""
    from ..robot_skills.transfer_receipts import valid_delivery_receipt

    retired = {}
    for identifier, entity in entities.items():
        transfers = entity.get('transfers') or []
        if not transfers or transfers[-1].get('terminal_delivery') is not True:
            continue
        transfer = transfers[-1]
        field = 'container_entry' if transfer['source'] == 'bound_container_release' else 'surface_release'
        receipt = entity.get(field) or {}
        if (receipt.get('receipt_id') == transfer.get('receipt_id')
                and valid_delivery_receipt(receipt, identifier, transfer['destination_id'], transfer['release_feedback_id'])):
            retired[identifier] = receipt
    return retired


def delivery_support_is_mapped(receipt, scene):
    support = (receipt.get('visual_evidence') or {}).get('support_entity_id')
    if receipt['source'] == 'bound_container_release':
        support = receipt['destination_id']
    if not support:
        return False
    return (scene.get('object_layers', {}).get('entities', {}).get(support, {}).get('status') in {'observed', 'retained'}
            or scene.get('collision_layer_bounds', {}).get('layers', {}).get('semantic_table::' + support, {}).get('enabled') is True)


def record_release_opening(runner, context, events, release_check):
    """Persist the actual gripper event even if withdrawing the arm then fails."""
    from ..planning.place.release_pose import release_endpoint_evidence
    from ..memory.contracts import ObjectMotionReceipt, ObjectOperation
    from ..robot_skills.grasp_verification import gripper_feedback_state
    from ..robot_skills.transfer_receipts import delivery_site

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
        changes = {'current_region': None, 'confirmed_observation_id': None, 'observed_support': None,
                   'transport_status': 'released'} if opened else {}
        runner.record_object_operation(context, ObjectOperation(entity_id=target, event_key=key + ':' + kind,
            kind=kind, last_motion_receipt=motion, evidence=proof, **changes))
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
        runner.record_object_operation(context, ObjectOperation(entity_id=target, event_key=key + ':' + kind,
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
    scene = runner.spatial_memory.scene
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
    from ..robot_skills.transfer_receipts import demo_endpoint, opening_receipt

    receipt = opening_receipt(binding, reference, capture, evidence)
    context['release_receipt'] = receipt
    context['pending_transfer']['verified'] = True
    context['place_verification'] = {**physical, 'execution_key': execution['sha256'],
        'verification_basis': 'opening_feedback', 'visual_evidence': evidence, 'placement_outcome': 'pending'}
    if demo_endpoint(receipt):
        # The demo has met its placement goal now. A later retreat fault must still stop motion.
        confirm_placement(runner, context, review=None)
    else:
        runner.emit('placement_pending', '已开爪，放置效果待核验', receipt)


def confirm_placement(runner, context, review):
    """Commit the bound visual review or the dedicated A-point demo opening."""
    from ..memory.contracts import ObjectOperation
    from ..memory.release import release_memory_changes
    from ..robot_skills.transfer_receipts import delivery_receipt

    binding = context['release_binding']
    capture = context['release_feedback_sample']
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
    # A successful stage may still supply the live reference geometry of a later placement.
    terminal = completed and not (runner.task_progress.task_spec.scope == 'ids'
                                  and target in runner.task_progress.current_geometry_ids(()))
    field = 'container_entry' if box else 'surface_release'
    result = {**physical, 'execution_key': execution['sha256'], 'verification_scope': receipt['source'],
        'verification_basis': receipt['verification_basis'], 'visual_evidence': evidence,
        'verification_steps': {**evidence['verification_steps'], 'destination': receipt['verification_basis']},
        field: receipt, 'terminal_delivery': terminal, 'placement_outcome': receipt['placement_outcome'], 'reason': None}
    changes = release_memory_changes(runner.object_memory.entities()[target], execution, attempt, result)
    for transfer in changes.get('transfers', ()):
        transfer['release_motion_time_s'] = binding['release_feedback_time']
    runner.record_object_operation(context, ObjectOperation(entity_id=target, event_key=capture['observation_id'] + ':delivery',
        kind='demo_release_confirmed' if review is None else 'placement_confirmed',
        observation_id=review['observation_id'] if review is not None else None,
        evidence={**(review or {}), 'receipt_id': receipt['receipt_id'],
                  'verification_basis': receipt['verification_basis']}, **changes))
    context['place_verification'] = result
    product = context.get('pending_unpack_product') or {}
    if product.get('id') == target and product['input_entity_id'] in runner.task_progress.completed_input_ids():
        context.pop('pending_unpack_product', None)
    if completed or box:
        context['delivery_receipt'] = receipt
    runner.state['facts'].update(place_evidence_pending=False,
                                table_release_verified=not box and destination == runner.task_bindings.get('work_area_id'))
    runner.emit('container_entry_confirmed' if box else 'surface_release_confirmed',
                '演示已到 A 点并张爪，物体落点未观测' if review is None else '视觉确认放置效果，已登记交付', receipt)
    return result
