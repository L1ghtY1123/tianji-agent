"""Receipt-bound containment history backed by anonymous TSDF updates."""
from copy import deepcopy


def occupancy_record(request, previous=None):
    return {**deepcopy(previous or {}), 'status': 'stale', 'source': 'container_contents_pending',
        'container_id': request['container_id'], 'entry_receipt_id': request['receipt_id'],
        'release_binding_id': request['binding_id'], 'object_pose_measured': False,
        'layer_names': list((previous or {}).get('layer_names', ()))}


def published_container_occupancy(entity, container, scene, invalidated_ids=()):
    """Defer individual recognition from accepted history, independently of visibility."""
    from .demo_transfer_verification import valid_container_entry

    identifier = entity.get('id')
    entry = entity.get('container_entry') or {}
    container_id = entry.get('destination_id')
    if (not valid_container_entry(entry, identifier, container_id, entry.get('release_feedback_id'))
            or container.get('id') != container_id
            or entry.get('generation') != scene.get('generation')):
        return None
    name = 'semantic_instance::' + container_id
    region = scene.get('collision_layer_bounds', {}).get('layers', {}).get(name, {})
    return {'id': identifier, 'entity_id': identifier, 'container_id': container_id,
        'entry_receipt_id': entry['receipt_id'], 'scene_token': scene.get('scene_token'),
        'generation': scene['generation'], 'observation_id': entry['observation_id'],
        'layer_name': None if 'declared_geometry_ids' in scene else 'workspace_environment',
        'minimum_world_m': region.get('minimum_world_m'), 'maximum_world_m': region.get('maximum_world_m'),
        'region_source': 'container_bounds_for_identity_scope_only',
        'geometry_source': 'delivery_receipt' if 'declared_geometry_ids' in scene else 'workspace_tsdf_esdf', 'object_pose_measured': False}


def current_container_receipts(entities, generation):
    """Only the latest physical release of this ID can protect unseen contents."""
    from .demo_transfer_verification import valid_container_entry
    receipts = {}
    for entity in entities:
        identifier = entity['id']
        entry = entity.get('container_entry') or {}
        transfers = entity.get('transfers') or []
        motion = entity.get('last_motion_receipt') or {}
        if (entry.get('source') == 'bound_container_release' and (generation is None or entry.get('generation') == generation)
                and entity.get('status', 'active') == 'active' and transfers
                and transfers[-1].get('receipt_id') == entry.get('receipt_id')
                and transfers[-1].get('release_motion_time_s') == motion.get('feedback_time_s')
                and motion.get('kind') in {'release_opened', 'release_commanded'}
                and motion.get('entity_id') == identifier and motion.get('generation') == entry.get('generation')
                and valid_container_entry(entry, identifier, entry.get('destination_id'), transfers[-1].get('release_feedback_id'))):
            receipts[identifier] = entry['receipt_id']
    return receipts


def completed_box_entries(entities):
    """A recorded entry ends identity tracking for the lifetime of the physical ID."""
    from .demo_transfer_verification import valid_container_entry

    entries = {}
    for identifier, entity in entities.items():
        receipt = entity.get('container_entry') or {}
        if not valid_container_entry(receipt, identifier, receipt.get('destination_id'), receipt.get('release_feedback_id')):
            receipt = entity.get('box_release_feedback') or {}
            if (receipt.get('source') != 'measured_open_at_container_goal'
                    or receipt.get('target_id') != identifier or not receipt.get('destination_id')):
                continue
        entries[identifier] = receipt
    return entries


def record_release_opening(runner, context, events):
    """Persist the actual gripper event even if withdrawing the arm then fails."""
    from .demo_placement import release_endpoint_evidence
    from .memory_contracts import ObjectMotionReceipt, ObjectOperation
    from .robot_skills.grasp_verification import gripper_feedback_state

    plan, holding = context['place_plan'], context['holding']
    reference = plan['goal']['release_reference']
    arm, target, destination = runner.state['arm'], runner.state['target_id'], runner.state['destination_id']
    for event in events:
        if event.get('closed') is not False or event.get('phase') != 'place':
            continue
        completion, feedback = event['receipt'], event['feedback']
        if (feedback['generation'] != runner.state['generation'] or not feedback.get('session_id')
                or completion.get('physical_completion_confirmed') is not True
                or plan['target_id'] != target or plan['destination_id'] != destination or plan['arm'] != arm):
            continue
        key = f"{runner.run_id}:{runner.state['current_step']['invocation_id']}"
        opening = gripper_feedback_state({**feedback, 'observation_id': key}, arm)['measured']
        opened = opening.get('position_state') == 'fully_open'
        kind = 'release_opened' if opened else 'release_commanded'
        tcp = feedback['arms'][arm]['tcp']
        proof = {'source': 'tianji_base', 'target_id': target, 'destination_id': destination, 'arm': arm,
            'session_id': feedback['session_id'], 'generation': feedback['generation'], 'scene_token': plan['scene_token'],
            'release_feedback_time': feedback['time'], 'opening': opening, 'actual_tcp_world': deepcopy(tcp)}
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
        if not opened or reference['release_mode'] != 'container_release':
            return
        endpoint = release_endpoint_evidence(plan['goal'], holding, tcp)
        if not endpoint['at_release_goal']:
            return
        zone = plan['placement_zone']
        entry = {**proof, 'source': 'measured_open_at_container_goal',
            'placement_region': {'polygon_world_xy_m': zone['polygon_world_xy_m'], 'floor_z_m': zone['floor_z_m']},
            'container_geometry': deepcopy(reference['rim_provenance']), 'release_endpoint': endpoint,
            'post_release_metric_pose_measured': False}
        runner.record_object_operation(context, ObjectOperation(entity_id=target, event_key=key + ':box_open',
            kind='box_open_at_goal', current_region=destination, transport_status='confirmed',
            box_release_feedback=entry, evidence=entry))
        return
