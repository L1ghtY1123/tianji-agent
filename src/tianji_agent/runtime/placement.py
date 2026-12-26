"""Bind release candidates to a measured destination, a frozen pick frame and the selected grasp."""
import asyncio
from collections import Counter
from copy import copy, deepcopy
from time import monotonic, time

import numpy as np
from scipy.spatial.transform import Rotation

from ..planning.place import TASK1_POLICY, HEIGHT_OFFSETS_M, OBJECT_POLICY
from ..planning.grasp.poses import open_finger_dimensions
from ..planning.carrying import selected_grasp_pose
from ..planning.place.release_pose import sphere_array
from ..planning.place.object_goals import task1_release_candidates, object_pose, support_plane, transform_spheres
from ..planning.place.relations import _vertices
from ..planning.place.containers import bind_bin_placement, container_release_reference
from .grounding import _check_capture
from ..memory.contracts import valid_product_creation
from ..perception.geometry.observation_geometry import observed_object
from ..perception.geometry.measured_regions import measured_object_region
from ..perception.geometry.table_region import measured_table_region
from ..task_graph.evidence_versions import digest
from ..planning.place.explicit_pose import bind_pose_request
from ..planning.place.zone import perceive_placement_zone


def bind_region(controller, observation):
    identifier = controller.state.get('destination_id') or controller.task_bindings.get('destination_id')
    if identifier.startswith(('table-region:', 'surface-region:')):
        destination = (measured_table_region(observation, identifier.removeprefix('table-region:'))
            if identifier.startswith('table-region:') else
            measured_object_region(observation, identifier.removeprefix('surface-region:')))
        goal = controller.task_progress.records[controller.task_progress.current_id].get('placement_goal') or {}
        if goal.get('conditions'):
            destination['placement_reference'].update(placement_conditions=deepcopy(goal['conditions']), fixed_xy=False)
        observation['objects'] = [obj for obj in observation['objects'] if obj['id'] != identifier]
        observation['objects'].append(destination)
        observation.setdefault('scene_entities', {})[identifier] = deepcopy(destination)
        controller.planning_regions[identifier] = deepcopy(destination)
        controller.task_progress.bind_shared_work_area(destination, observation)
        request = controller.task_progress.placement_requests[(controller.task_progress.current_id, controller.task_progress.transfer_index(), identifier)]
        request['release_mode'] = controller.task_progress.records[controller.task_progress.current_id]['release_mode']
        request['source'] = destination['source']
        request.update(free_placement=True, fixed_xy=False)
        request['placement_preference'] = controller.task_progress.records[controller.task_progress.current_id].get(
            'placement_preference', 'clearance')
        return controller.task_progress.placement_request(identifier)
    destination = observed_object(observation, identifier)
    if destination['kind'] == 'bin':
        bind_bin_placement(observation, destination)
    controller.task_progress.bind_shared_work_area(destination, observation)
    key = (controller.task_progress.current_id, controller.task_progress.transfer_index(), identifier)
    request = controller.task_progress.placement_requests[key]
    request['release_mode'] = controller.task_progress.records[controller.task_progress.current_id]['release_mode']
    reference = destination['placement_reference']
    request['fixed_xy'] = bool(reference.get('fixed_xy') or reference.get('precise_xy'))
    request['free_placement'] = not request['fixed_xy']
    request['placement_preference'] = controller.task_progress.records[controller.task_progress.current_id].get(
        'placement_preference', 'clearance')
    if reference.get('precise_xy'):
        request.update(selected_reference_world_xy_m=deepcopy(reference['position_world_m'][:2]),
                       xy_tolerance_m=reference['xy_tolerance_m'], precise_xy=True)
    else:
        request.pop('precise_xy', None)
        request.pop('selected_reference_world_xy_m', None)
    return controller.task_progress.placement_request(identifier)

def discard_pose_request(context):
    context.pop('pose_inputs', None)
    task = context.pop('pose_request', None)
    if task is not None:
        if not task.done():
            task.cancel()
        elif not task.cancelled():
            task.exception()  # A failed grasp may abandon a completed request.


def invalidate_placement(controller, context, *, zone=False):
    keys = ['placement_resolution', 'place_plan', 'place_plan_binding', 'place_plan_observation_id']
    controller.state.setdefault('facts', {}).update(place_plan_ready=False)
    if zone:
        discard_pose_request(context)
        keys.append('placement_zone')
        controller.state['facts']['placement_zone_ready'] = False
    for key in keys:
        context.pop(key, None)


def declared_destination_binding(controller, observation, target, destination_id, local_task):
    """Reuse the compiled task relation and the current measured instance binding."""
    record = controller.task_progress.records[target]
    root = record.get('root_input_id', target)
    coverage = observation.get('visual_identity', {}).get('identity_coverage', {})
    destination = observed_object(observation, destination_id)
    physical_destination = destination.get('parent_entity_id', destination_id)
    bound = record.get('destination_ref')
    if bound not in {destination_id, physical_destination} or root not in controller.task_progress.input_ids:
        return None
    role = ('final_destination' if bound == local_task.get('destination_ref') else
            'declared_work_area' if bound == local_task.get('work_area_ref') else
            'permitted_intermediate' if bound in local_task.get('allowed_intermediate_refs', []) else None)
    if role is None:
        return None
    if (destination.get('source') == 'measured_object_surface' or destination.get('kind') not in {'table', 'marker'}) and (
            coverage.get('observation_id') != observation.get('observation_id')
            or physical_destination not in coverage.get('accepted_entity_ids', [])):
        return None
    # Confirmed products inherit their input's destination, but not an unperformed
    # processing requirement. Walk the ledger rather than trusting a root ID alone.
    current, visited = root, set()
    while current != target:
        if current in visited:
            return None
        visited.add(current)
        parent = controller.task_progress.records.get(current, {})
        child = parent.get('output_entity_id')
        child_record = controller.task_progress.records.get(child, {})
        if (parent.get('status') != 'consumed' or child_record.get('input_entity_id') != current
                or not valid_product_creation(child_record.get('creation_evidence'), current, child_record.get('process_id'))):
            return None
        current = child
    lineage = (*visited, target)
    previous_visits = sum(transfer.get('destination_ref', transfer['destination_id']) == bound
                          for identifier in lineage for transfer in controller.task_progress.records[identifier].get('transfers', ()))
    previous_visits += sum(p['entity_id'] in lineage and p['destination_ref'] == bound
                           for stage in controller.task_progress.phase_history for p in stage['placements'])
    actual, required = Counter(record.get('processing_history', [])), Counter(local_task.get('processing', []))
    if role == 'final_destination' and any(actual[name] < count for name, count in required.items()):
        return None
    return {'source': 'compiled_task_requirement_and_current_identity',
        'task_sha256': digest(local_task), 'transfer_role': role, 'destination_visit': previous_visits + 1,
        'root_input_id': root, 'target_id': target, 'destination_id': destination_id,
        'current_identity_observation_id': observation['observation_id'],
        'current_identity_coverage': deepcopy(coverage), 'historical_relation_reused': True,
        'current_pose_or_completion_claimed': False}


def placement_measurement(observation, scene, zone, target, destination, task, goal, clearance):
    obj = observed_object(observation, target)
    pose = object_pose(observation, obj)
    local = (_vertices(observation, target) - pose[:3, 3]) @ pose[:3, :3]
    normal, offset = support_plane(observation, destination, zone)
    layers = scene['collision_layer_bounds']['layers']
    measurement = {
        'observation_id': observation['observation_id'], 'scene_token': scene['scene_token'],
        'instruction': task['instruction'], 'target_id': target, 'destination_id': destination['id'],
        'transfer': zone['current_transfer'], 'placement_goal': goal, 'generation': observation['generation'],
        'collision_clearance_m': clearance,
        'open_fingers': open_finger_dimensions(),
        'request': zone['explicit_placement_pose'], 'release_mode': zone['intent']['release_mode'],
        'geometry': 'CAD' if obj.get('cad') else 'OBB',
        'asset': (obj.get('cad') or {}).get('asset_id'),
        'current_pose': {'xyz_m': pose[:3, 3].tolist(),
                         'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()},
        'local_bounds_m': [local.min(0).tolist(), local.max(0).tolist()],
        'measurement_uncertainty_m': obj.get('uncertainty_m'),
        'support_plane_world_n_dot_p_plus_d': [*normal.tolist(), float(offset)],
        'support_polygon_world_xy_m': zone['polygon_world_xy_m'], 'floor_z_m': zone['floor_z_m'],
        'collision_bounds_world_m': {name: [layer['minimum_world_m'], layer['maximum_world_m']]
            for name, layer in layers.items() if layer.get('enabled') and 'minimum_world_m' in layer}}
    if zone['intent']['release_mode'] == 'container_release':
        rim = container_release_reference(destination, scene, observation)
        measurement['open_container_rim_z_m'] = rim['rim_z_m']
    return measurement


def placement_inputs(controller, record, zone):
    """Only live references can move while a pose request is in flight."""
    goal = record.get('placement_goal') or {}
    live = {rule['reference_ref'] for rule in goal.get('conditions', ()) if rule['at'] == 'current'}
    live.update((record.get('destination_ref'), zone.get('support_entity_id')))
    entities = controller.memory.objects.entities()
    return digest({'goal': goal, 'references': {
        ref: {key: entities[ref].get(key) for key in ('status', 'observation_id', 'transport_status',
              'last_position_measurement', 'last_motion_receipt', 'geometry_reference')}
        for ref in live if ref in entities}})


def previous_pose_rejections(context, evidence, spheres, plane):
    """Keep the original proposals and separate batch errors from proven per-pose rejections."""
    zone = context.get('placement_zone')
    if not zone or zone['policy'] != OBJECT_POLICY or not zone.get('release_candidates'):
        return None
    details = evidence.get('details') or {}
    search = details.get('placement_search', {})
    resolution = context.get('placement_resolution')
    screening = resolution or search
    reasons = {row['candidate_index']: row['reason'] for row in screening.get('candidate_failures', [])
               if 'reason' in row}
    if resolution:
        # Solver indices refer to survivors. A failed path can be caused by the start state.
        for row in search.get('candidate_failures', []):
            if row.get('code') == 'release_goal_unreachable':
                goal = resolution['candidates'][row['candidate_index']]['goal']
                reasons[goal['candidate_index']] = row['code']
    # A failed batch alone cannot tell us which waypoints are infeasible.
    proposals, poses = [], []
    for candidate in zone['release_candidates']:
        index = candidate['candidate_index']
        original = candidate['height_offset_m'] == 0
        if not original and index not in reasons:
            continue
        pose = np.asarray(candidate['T_world_object'])
        reference = {'proposal_index': candidate['proposal_index'], 'xyz_m': pose[:3, 3].tolist(),
                     'quaternion_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()}
        if original:
            proposals.append(reference)
        if index in reasons:
            gaps = transform_spheres(pose, spheres) @ plane[:3] + plane[3] - spheres[:, 3]
            poses.append({**reference, 'candidate_index': index, 'reason': reasons[index],
                          'attachment_support_gap_m': float(gaps.min())})
    return {'target_id': zone['semantic_evidence']['binding']['target_id'], 'destination_id': zone['destination_id'],
            'observation_id': zone['observation_id'], 'proposals': proposals, 'poses': poses,
            'batch_reason': details.get('reason'), 'solver_status': details.get('status')}


async def start_pose_request(controller, context, capture, measurement, masks):
    started = asyncio.Event()

    async def request_poses():
        started.set()
        # Keep the audit callback bound to this run. The HTTP client and locked response cache are shared.
        client = copy(controller.compiler)
        client.audit, done = controller.visual_audit_sink()
        try:
            result = await controller.call_algorithm(client.propose_object_poses, capture,
                                                     measurement=measurement, masks=masks)
            return result, height_variants(result['poses'])
        finally:
            done.set()

    context['pose_request'] = asyncio.create_task(request_poses())
    await started.wait()


async def retry_placement(controller, context, evidence):
    """Reuse the bound pick frame. The verified attachment is now known in the same object frame."""
    from .skill_effects import evaluate

    zone = context['placement_zone']
    capture, measurement, masks = context['pose_inputs']
    record = controller.task_progress.records[controller.state['target_id']]
    if (not all(evaluate(controller, context, ['holding_target', 'destination_bound', 'release_region']).values())
            or measurement['target_id'] != controller.state['target_id']
            or any(zone[k] != measurement[k] for k in ('scene_token', 'observation_id', 'generation', 'destination_id'))
            or zone['semantic_evidence']['placement_inputs'] != placement_inputs(controller, record, zone)):
        raise ValueError('placement_scene_changed')
    holding = context['holding']
    grasp = selected_grasp_pose(holding, attached=True)
    tool = sphere_array(holding['attachment_evidence']['attachment_spheres_tool_m'])
    object_from_tool = np.linalg.inv(zone['T_world_object_at_pick']) @ grasp
    spheres = np.column_stack((transform_spheres(object_from_tool, tool), tool[:, 3]))
    rejected = previous_pose_rejections(context, evidence, spheres, measurement['support_plane_world_n_dot_p_plus_d'])
    retry = {**measurement, 'attachment_spheres_object_m': spheres.tolist(),
             'T_object_tcp': object_from_tool.tolist(), 'planning_failure': evidence.get('reason'),
             'previous_rejections': rejected}
    invalidate_placement(controller, context)
    context['placement_zone'] = {k: v for k, v in zone.items() if k != 'release_candidates'}
    await start_pose_request(controller, context, capture, retry, masks)


async def perceive_for_controller(controller, context):
    invalidate_placement(controller, context, zone=True)
    target, destination_id = controller.state['target_id'], controller.state['destination_id']
    observation = context['observation']
    destination = observed_object(observation, destination_id)
    record = controller.task_progress.records[target]
    try:
        if destination['kind'] == 'bin':
            bind_bin_placement(observation, destination)
        # This is the measured destination's physical mode, not a language parse.
        zone = perceive_placement_zone(observation, destination_id,
            {'relation': 'inside' if destination['kind'] == 'bin' else 'on',
             'release_mode': record['release_mode'],
             'preference': record.get('placement_preference', 'clearance')})
    except ValueError as error:
        return {'status': 'unknown', 'reason': str(error),
            'target_id': target, 'destination_id': destination_id,
            'observation_id': observation['observation_id'], 'generation': observation.get('generation'),
            'details': {'component': 'placement_geometry', 'stage': 'perceive_placement_zone'},
            'required_evidence': 'Current identified support/reference geometry and unambiguous language; '
                                 'the graph may choose an observation capability. No fallback region was selected.'}
    from ..workcell.named_positions import TABLE_NAME, TABLE_POSITION, position_settings

    task1 = context['destination']['placement_mode'] == TASK1_POLICY
    if (task1 and destination_id == TABLE_POSITION and destination.get('kind') == 'marker'
            and zone.get('geometry_source') == 'configured_xy_measured_support'):
        station = position_settings(context['planning_settings'], TABLE_NAME)
        zone['station_a_region'] = {'configured_marker_id': destination_id,
            'table_id': zone['support_entity_id'], 'source': zone['geometry_source'],
            'center_world_xy_m': station['center_world_xy_m'], 'size_m': station['size_m']}
    requirement = controller.task_spec.model_dump(mode='json')
    active = controller.active_object_task
    zone.update(original_requirement=requirement,
                active_object_requirement=active.model_dump(mode='json') if active else None,
                bound_destination_ref=record.get('destination_ref', destination_id))
    local = zone['active_object_requirement'] or requirement
    bound, final, work = zone['bound_destination_ref'], local.get('destination_ref'), local.get('work_area_ref')
    zone['current_transfer'] = {'bound_destination_ref': bound, 'final_destination_ref': final,
        'work_area_ref': work, 'scope': 'final_destination' if bound == final else
        'declared_work_area' if bound == work else 'other_transfer_requires_semantic_permission'}
    confirmed = declared_destination_binding(controller, observation, target, destination_id, local)
    if not confirmed:
        return {'status': 'unknown', 'reason': 'compiled_destination_or_current_identity_unavailable'}
    if local.get('unsupported_placement_constraints'):
        return {'status': 'failure', 'reason': 'unsupported_placement_requirement'}
    zone['explicit_placement_pose'] = bind_pose_request(local, bound, confirmed['destination_visit'], zone)
    for rule in (record.get('placement_goal') or {}).get('conditions', ()):
        if rule['relation'] == 'same_position':
            zone['explicit_placement_pose'].update(point_kind='same_position',
                center_world_xy_m=rule['historical_reference']['center_world_m'][:2])
    scene = controller.memory.collision.scene
    if (scene.get('target_id') != target or scene.get('observation_id') != zone['observation_id']
            or scene.get('generation') != zone['generation'] or controller.memory.collision.refresh_required):
        raise ValueError('placement_scene_changed')
    zone.update(scene_token=scene['scene_token'], policy=TASK1_POLICY if task1 else OBJECT_POLICY)
    grounding = {'source': zone['policy'], 'binding': confirmed, 'model_called': not task1}
    if task1:
        zone['release_candidates'] = task1_release_candidates(observation, target, destination, zone)
    else:
        capture = context['latest_capture']
        _check_capture(controller, context, capture, controller.run_id)
        grounding['placement_inputs'] = placement_inputs(controller, record, zone)
        measurement = placement_measurement(observation, scene, zone, target, destination, local,
            record.get('placement_goal'), context['planning_settings']['trajectory_collision_clearance_m'])
        masks = {key: view.get('identity_masks', view.get('instance_masks', {}))
                 for key, view in observation['views'].items()}
        zone['T_world_object_at_pick'] = object_pose(observation, observed_object(observation, target)).tolist()
        context['pose_inputs'] = capture, measurement, masks
        await start_pose_request(controller, context, capture, measurement, masks)
    zone.update(semantic_scope='entire_region', semantic_evidence=grounding)
    context['placement_zone'] = zone
    record.update(placement_intent=deepcopy(zone['intent']))
    return {'status': 'success', 'intent': zone['intent'], 'placement_zone': zone,
            'semantic_scope': zone['semantic_scope'], 'evidence': grounding}


def height_variants(poses):
    """Keep model ranking within each world-Z layer. Each pose still describes the object."""
    candidates = []
    for height in HEIGHT_OFFSETS_M:
        for row in poses:
            transform = deepcopy(row['T_world_object'])
            transform[2][3] += height
            candidates.append({'proposal_index': row['candidate_index'],
                               'height_offset_m': height, 'T_world_object': transform})
    # The four proposals can start at different heights. Rank the object, not the offset or TCP.
    candidates.sort(key=lambda row: (round(row['T_world_object'][2][3], 9), row['proposal_index']))
    for index, candidate in enumerate(candidates):
        candidate['candidate_index'] = index
    return candidates


async def resolve_placement(controller, context):
    # The plan must consume the exact request started for this target, destination and scene.
    from .skill_effects import evaluate

    zone = context['placement_zone']
    pending = context.get('pose_request')
    if pending is not None:
        start = monotonic()
        result, candidates = await pending
        wait_s = monotonic() - start
        controller.check_generation()
        record = controller.task_progress.records[controller.state['target_id']]
        if (zone is not context.get('placement_zone') or controller.memory.collision.refresh_required
                or zone['semantic_evidence']['placement_inputs'] != placement_inputs(controller, record, zone)
                or not evaluate(controller, context, ['release_region'])['release_region']):
            raise ValueError('placement_scene_changed')
        grounding = dict(zone['semantic_evidence'], request_hash=result['request_hash'],
                         generated_count=len(result['poses']), candidate_count=len(candidates), wait_s=wait_s)
        controller.emit('placement_poses_ready', '接收本件放置候选', {
            'target_id': controller.state['target_id'], 'destination_id': controller.state['destination_id'],
            'observation_id': zone['observation_id'], 'request_hash': result['request_hash'],
            'generated_count': len(result['poses']), 'candidate_count': len(candidates),
            'wait_s': wait_s, 'status': result['status']})
        if not result['poses']:
            unknown = result['status'] == 'unknown'
            return {'status': 'unknown' if unknown else 'failure', 'evidence': grounding,
                    'reason': 'placement_region_semantics_unknown' if unknown else 'placement_no_object_pose'}
        context.pop('pose_request')
        context['placement_zone'] = {**zone, 'semantic_evidence': grounding, 'release_candidates': candidates}
    if not evaluate(controller, context, ['placement_candidates'])['placement_candidates']:
        raise ValueError('placement_candidates_unconfirmed')


async def prepare_placement(controller, context, observation, request):
    """Bind the selected grasp and proposed release poses to the current support and compiled task permission."""
    target, destination = controller.state['target_id'], controller.state['destination_id']
    if context['placement_zone']['semantic_scope'] != 'entire_region':
        return {'status': 'failure', 'reason': 'placement_semantics_not_compiled'}
    controller.state['current_step'].update(stage='prepare_placement', stage_started_at=time())
    result = await controller.call_algorithm(controller.algorithms.prepare_placement,
        observation, target, controller.state['arm'], controller.memory.collision.scene,
        context['holding'], destination, placement_request=request,
        placement_zone=context['placement_zone'], planning_settings=controller.transfer_settings(context), report_progress=True)
    context['placement_resolution'] = result
    return result
