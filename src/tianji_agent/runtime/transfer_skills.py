"""Transfer skills bind task choices to the current measurements and motion primitives."""
import asyncio
from copy import deepcopy
from time import time

import numpy as np

from ..perception.geometry.measured_regions import measured_object_region
from ..perception.geometry.observation_geometry import observed_object
from ..perception.geometry.table_region import measured_table_region
from ..planning.observation_motion import source_view_evidence
from ..planning.place import TASK1_POLICY
from ..planning.place.relations import placement_conditions
from ..planning.services import AlgorithmError
from ..robot.errors import DiagnosticError
from ..workcell.named_positions import TABLE_POSITION
from .placement import (
    bind_region, invalidate_placement, perceive_for_controller, prepare_placement, resolve_placement, retry_placement,
)


def finish_handoff(controller, context):
    """Discard the temporary view. Permanent receipts remain in the ledger and physical history."""
    for key in ('pending_transfer', 'delivery_view', 'post_place_capture', 'post_place_verification_input',
                'release_receipt', 'place_verification', 'place_retreat_feedback'):
        context.pop(key, None)
    controller.state['facts']['transfer_pending'] = False


def accept_transfer_scene(controller, context, inputs):
    """Apply the verified binding to the transfer, independent of how its geometry was obtained."""
    from .memory import freeze_scene_observation

    observation = inputs['observation']
    context['scene_observation'] = freeze_scene_observation(observation)
    bound = inputs['target_id'] is not None
    invalidate_placement(controller, context)
    context.pop('plan', None)
    facts = controller.state['facts']
    facts.update(scene_available=True, scene_ready=bound, views_ready=bound, grasp_plan_ready=False,
                 observation_map_ready=not bound and not observation.get('return_motion'))
    if context.get('grasps_observation_id') != observation['observation_id']:
        for key in ('generated_grasps', 'grasps', 'grasp_sampling_input'):
            context.pop(key, None)
        facts.update(grasp_candidates_generated=False, grasps_ready=False)
    arm = controller.task_progress.bound_arm() if controller.task_progress else None
    facts.update(arms_evaluated=False, arm_selected=arm is not None)
    controller.state.update(arm=arm, planning_attempts=[])
    if bound:
        context['view_evidence'] = inputs['view_evidence']
        finish_handoff(controller, context)


async def identify_target(controller, context, *, target_id):
    invalidate_placement(controller, context, zone=True)
    controller.task_progress.check_transfer('identify_target', target_id, None)
    record = controller.task_progress.records.get(target_id, {})
    root = record.get('root_input_id') or target_id
    if controller.task_progress.input_ids and (root not in controller.task_progress.input_ids
            or root == target_id and controller.task_progress.verified_staging(root)):
        controller._require_next_input_view(context)
    if (controller.object_tasks and controller.active_object_task is not None
            and root != controller.active_object_task.target_refs[0]):
        raise ValueError('target_outside_active_object_task:' + target_id)
    if controller.state['facts'].get('target_selected'):
        if context.get('holding') or controller.state.get('partial_execution_failure'):
            raise ValueError('target_change_requires_verified_release')
        previous = controller.task_progress.records.get(controller.state.get('target_id'), {})
        if (controller.state['facts'].get('grasp_completed') and not previous.get('confirmed_observation_id')
                and not controller.task_progress.delivery_for(previous)):
            raise ValueError('target_change_requires_verified_release')
        pose_facts = {key: controller.state['facts'].get(key, False)
                      for key in ('observation_pose_ready', 'grasp_view_ready', 'objects_ready')}
        controller.reset_transfer(context)
        controller.state['facts'].update(pose_facts)
    capture = context.get('latest_capture') or {}
    measured = context.get('observation') or {}
    if (not capture.get('observation_id') or measured.get('observation_id') != capture['observation_id']
            or measured.get('return_motion') or not controller.memory.has_measurement(measured)):
        raise DiagnosticError('current_target_geometry_required', {'target_id': target_id,
            'observation_id': measured.get('observation_id')})
    reason = controller._scene_capture_rejection(context, capture)
    if reason:
        raise DiagnosticError('grasp_view_changed', {'target_id': target_id, 'observation_id': capture['observation_id'],
            'reason': reason, 'failure_source': 'tianji_base' if reason in {
                'robot_feedback_error', 'command_state_unavailable', 'robot_not_idle'} else 'task'})
    controller._require_pickup_surface(measured, target_id)
    # A shared staging transfer uses the root source; a later owned pickup can require its new location.
    task = controller.active_object_task or controller.task_spec
    controller._refresh_observed_support(context, target_id, task)
    observation = context["observation"]
    target = target_id
    if target in ("missing", "ambiguous"):
        raise ValueError("target_" + target)
    source = observed_object(observation, target)
    if source["kind"] in {'bin', 'marker'}:
        raise ValueError("grasp_target_cannot_be_destination_bin")
    controller.task_progress.select(target)
    controller.update_objects_labels(observation)
    controller.state["target_id"] = target
    context['view_evidence'] = source_view_evidence(observation, source)
    if context.get('observation_purpose') == 'scene':
        context['view_evidence'].update(views_ready=False, geometry_analysis_pending=True)
    controller.state['facts']['views_ready'] = context['view_evidence']['views_ready']
    controller.state['facts']['scene_ready'] = False
    context["initial_points_world"] = np.asarray(source["points_world_m"]).copy()
    return {"target_id": target}


async def identify_destination(controller, context, *, destination_id, destination_kind, release_mode,
                               placement_mode, placement_preference):
    invalidate_placement(controller, context, zone=True)
    controller.task_progress.check_transfer('identify_destination', controller.state['target_id'], destination_id)
    task1 = controller.task_progress.uses_task1(controller.state['target_id']) and destination_id == TABLE_POSITION
    if ((placement_mode == TASK1_POLICY) != task1
            or ((controller.state.get('active_policy_node') or {}).get('template_id') == 'task1') != task1):
        raise ValueError('task1_scope_mismatch')
    identifier = destination_id
    observation = context['observation']
    entity = observation.get('scene_entities', {}).get(identifier, {})
    if entity.get('kind') == 'table':
        destination = measured_table_region(observation, identifier)
        identifier = destination['id']
    else:
        destination = observed_object(observation, identifier)
        if destination['kind'] not in {'marker', 'bin'} and destination_kind == 'support_region':
            destination = measured_object_region(observation, identifier)
            identifier = destination['id']
    if destination['kind'] not in {'marker', 'bin'}:
        raise ValueError('destination_requires_measured_region_or_container')
    measured_kind = 'container' if destination['kind'] == 'bin' else 'support_region'
    if destination_kind != measured_kind:
        raise DiagnosticError('destination_kind_mismatch', {
            'destination_id': identifier, 'declared_kind': destination_kind,
            'measured_kind': measured_kind, 'entity_kind': destination['kind'],
            'observation_id': observation.get('observation_id')})
    local_task = controller.active_object_task or controller.task_spec
    if local_task and 'vla_unpack' in local_task.processing:
        item = controller.task_progress.records[controller.state['target_id']]
        allowed = (local_task.destination_ref if item.get('input_entity_id') else local_task.work_area_ref)
        if destination_id not in {allowed, *local_task.allowed_intermediate_refs}:
            raise ValueError('transfer_not_requested_for_processing_stage')
    final_goal = (local_task if local_task and destination_id == local_task.destination_ref else None)
    if (placement_mode == 'configured_xy'
            and not (final_goal and final_goal.placement_position == '普通桌面'
                     and destination.get('source') == 'measured_table_region')
            and not (final_goal and final_goal.placement_conditions)
            and destination.get('source') != 'measured_object_surface'
            and destination.get('position_source') != 'configured_xy_measured_support'
            and destination['kind'] != 'bin'):
        raise ValueError('fixed_xy_requires_configured_region')
    if local_task is not None and destination_id not in {
            local_task.destination_ref, local_task.work_area_ref, *local_task.allowed_intermediate_refs}:
        return {'success': False, 'status': 'failure', 'reason': 'intermediate_destination_not_compiled'}
    if destination.get('position_source') == 'configured_xy_measured_support':
        destination['placement_reference']['fixed_xy'] = placement_mode == TASK1_POLICY
    for key in ('generated_grasps', 'grasps', 'grasp_sampling_input', 'plan', 'place_plan', 'place_plan_binding', 'place_plan_observation_id',
                'reachability_evaluations'):
        context.pop(key, None)
    for fact in ('grasp_candidates_generated', 'grasps_ready', 'grasp_plan_ready', 'place_plan_ready',
                 'arm_selected', 'arms_evaluated',
                 'destination_is_container'):
        controller.state['facts'][fact] = False
    controller.state['destination_id'] = identifier
    destination = {**destination, 'reference_id': destination_id,
                   'placement_mode': placement_mode}
    context['destination'] = destination
    record = controller.task_progress.records[controller.state['target_id']]
    conditions = []
    if final_goal and final_goal.placement_conditions:
        retry = context.get('recovery_pickup_id') == record['id']
        previous = (record.get('placement_goal') or {}).get('conditions', ()) if retry else None
        conditions = placement_conditions(controller.memory.history, final_goal.placement_conditions,
            context['initial_capture']['observation_id'], observation, retry=previous)
    record.update(
        destination_id=identifier, destination_ref=destination_id,
        destination_kind=destination['kind'], release_mode=release_mode,
        placement_goal=({'position': final_goal.placement_position, 'quote': final_goal.placement_quote,
                         'conditions': conditions}
                        if final_goal and final_goal.placement_position else None),
        placement_preference=placement_preference)
    if destination['kind'] == 'marker':
        bind_region(controller, context['observation'])
    controller.state['facts']['destination_is_container'] = measured_kind == 'container'
    controller.state['facts']['container_release_mode'] = release_mode == 'container_release'
    return {'destination_id': identifier, 'success': True, 'release_mode': release_mode,
            'placement_preference': placement_preference,
            'selection_scope': 'bound_region_not_yet_validated_motion_goal'}


async def perceive_placement_zone(controller, context):
    if controller.state['destination_id'].startswith(('table-region:', 'surface-region:')):
        bind_region(controller, context['observation'])
    return await perceive_for_controller(controller, context)


async def choose_arm(controller, context, *, arm):
    invalidate_placement(controller, context)
    requested = arm
    locked = controller.task_progress.bound_arm()
    if locked is not None:
        if requested not in ('auto', locked):
            raise ValueError('single_arm_transfer_cannot_switch_arm')
        requested = locked
    evaluations = await controller.call_algorithm(controller.algorithms.evaluate_reachability,
        context['observation'], controller.state['target_id'], controller.state['destination_id'],
        requested_arm=None if requested == 'auto' else requested,
        placement_zone=context['placement_zone'])
    context['reachability_evaluations'] = evaluations
    available = [arm for arm in ('A', 'B') if evaluations.get(arm, {}).get('reachable')
                 and requested in ('auto', arm)]
    if context.get('holding'):
        available = [arm for arm in available if arm == context['holding']['arm']]
    if not available:
        return {'success': False, 'reason': 'no_reachable_transfer_arm', 'evaluations': evaluations}
    workspace = evaluations[available[0]]
    source = workspace['source']['position_world_m']
    release = workspace['destination']['position_world_m']
    # A and B are mirror-mounted about Link_Base Y=0. The midpoint side
    # minimizes the sum of squared lateral reaches to these two points.
    midpoint_y = (source[1] + release[1]) / 2
    preferred = 'A' if midpoint_y >= 0 else 'B'
    arm = preferred if preferred in available else available[0]
    selection = {'source': 'transfer_workspace_and_region_midpoint', 'eligible_arms': available,
                 'source_world_m': source, 'placement_reference_world_m': release,
                 'midpoint_y_m': midpoint_y, 'selected_arm': arm}
    context['arm_selection'] = selection
    controller.state['facts'].update(grasps_ready=False, grasp_plan_ready=False, place_plan_ready=False)
    for key in ('grasps', 'grasp_sampling_input', 'plan', 'plan_binding'):
        context.pop(key, None)
    controller.task_progress.bind_arm(arm)
    controller.state['arm'] = arm
    return {'arm': arm, 'evaluations': evaluations, 'selection': selection, 'success': True}


def _grasp_pool(controller, context):
    controller.require_grasp_view(context)
    if not controller.state['facts'].get('views_ready'):
        raise ValueError('current_target_geometry_required')

    observation = context['observation']
    target = controller.state['target_id']
    analysis = (context.get('_observation_analysis') or {}).get('key')
    if analysis and context.get('capture_epochs', {}).get(observation['observation_id']) != controller.observation_epoch:
        raise ValueError('grasp_view_changed')
    generation_input = controller.grasp_generation_input(context)
    generated = context.get('generated_grasps')
    same_pool = bool(analysis and generated and context.get('_grasp_generation_input') == generation_input)

    return observation, target, analysis, generation_input, generated, same_pool


def _clear_filtered_grasps(controller, context):
    controller.state['facts'].update(grasps_ready=False, grasp_plan_ready=False, place_plan_ready=False)
    for key in ('grasps', 'grasp_sampling_input', 'sampling_evidence', 'plan', 'plan_binding', 'plan_observation_id'):
        context.pop(key, None)


async def generate_grasps(controller, context):
    try:
        observation, target, _, generation_input, generated, same_pool = _grasp_pool(controller, context)
        if same_pool and (controller.state['current_step'].get('trigger') or {}).get('kind') != 'planning':
            controller.emit('grasp_computation_reused', '复用当前物体的抓姿候选',
                            {'skill': 'generate_grasps', 'target_id': target, 'observation_id': observation['observation_id']})
            return controller._grasp_generation_result(generated)
    except (Exception, asyncio.CancelledError):
        invalidate_placement(controller, context)
        raise
    invalidate_placement(controller, context)
    _clear_filtered_grasps(controller, context)
    controller.state['facts']['grasp_candidates_generated'] = False
    context.pop('generated_grasps', None)
    generated = await controller.call_algorithm(controller.algorithms.generate_grasps, observation, target,
        planning_settings=context['planning_settings'],
        sampling_round=generated['sampling_round'] + 1 if same_pool else 1, report_progress=True)
    controller.check_generation()
    if (target != controller.state['target_id'] or generated.get('target_id') != target
            or generated['observation_id'] != context['observation']['observation_id']
            or generated['generation'] != context['observation']['generation']):
        raise AlgorithmError('stale generated grasp pool', code='planning_stale_evaluation')
    context['generated_grasps'] = generated
    context['grasps_observation_id'] = observation['observation_id']
    context['_grasp_generation_input'] = generation_input
    return controller._grasp_generation_result(generated)


async def filter_grasp_poses(controller, context):
    observation, target, analysis, _, _, same_pool = _grasp_pool(controller, context)
    if analysis and context.get('_grasp_generation_input') is not None and not same_pool:
        raise AlgorithmError('grasp generation inputs changed', code='planning_stale_evaluation')
    previous = context.get('grasp_sampling_input') or {}
    if (same_pool and context.get('grasps') is not None and previous.get('binding') is not None
            and not controller.memory.collision.refresh_required
            and previous['binding'] == controller.motion_plan_binding(context, observation=observation)):
        controller.emit('grasp_computation_reused', '复用同一候选池的姿态筛选结果',
                  {'skill': 'filter_grasp_poses', 'target_id': target, 'observation_id': observation['observation_id']})
        return context['grasps']

    _clear_filtered_grasps(controller, context)
    context['grasps'] = await controller.filter_bound_grasps(context, observation)
    return context['grasps']


async def plan_grasp(controller, context):
    await controller.verify_scene(context)
    snapshot = context['observation']
    controller.require_grasp_view(context)
    controller.require_grasp_view(context, snapshot)
    capture_id = context.get('observation_pose_capture_id')
    if not capture_id or any(frame.get('observation_id') != capture_id
            for frame in (snapshot, context.get('observation', {}), controller.memory.collision.scene)):
        raise ValueError('grasp_requires_current_observation_scene')
    result = await controller.plan_grasp(snapshot, controller.state['target_id'], controller.state['arm'], context)
    context['plan'] = {**result, 'sampling_evidence': deepcopy(context['sampling_evidence'])}
    return context['plan']


async def execute_grasp(controller, context):
    controller.task_progress.check_transfer('execute_grasp', controller.state['target_id'],
                                            (context.get('destination') or {}).get('reference_id'))
    return await controller.execute_grasp(context)


async def verify_grasp(controller, context):
    result = await controller.verify_grasp(context)
    controller.refresh_observation_labels(context)
    if result["success"]:
        controller.state["facts"].update(grasp_completed=True, grasp_held=True,
                                  attached=bool(context['holding'].get('attached')))
        context.pop('plan', None)
    return result


async def plan_place(controller, context):
    for key in ('place_plan', 'place_plan_binding', 'place_plan_observation_id'):
        context.pop(key, None)
    controller.state['facts']['place_plan_ready'] = False
    await controller.verify_scene(context)
    observation = controller.measured_state(context)
    await controller.execution_stage(context, 'prepare_attachment', controller.prepare_attachment, context, observation)
    if 'placement_retry' in context:
        await retry_placement(controller, context, context['placement_retry'])
    failure = await resolve_placement(controller, context)
    if failure:
        return failure
    observation = controller.measured_state(context)
    request = bind_region(controller, observation)
    selection = await prepare_placement(controller, context, observation, request)
    if selection.get('status') != 'success':
        return selection
    controller.state['current_step'].update(stage='plan_place_path', stage_started_at=time())
    # Goal geometry stays tied to the capture. Start the trajectory from the latest arm feedback.
    fresh = controller.measured_state(context, motion_only=True)
    if any(observation[k] != fresh[k] for k in ('generation', 'observation_id')):
        raise ValueError('place_observation_changed')
    observation = {**observation, 'arms': fresh['arms'], 'feedback_time': fresh['feedback_time']}
    binding = controller.motion_plan_binding(context, observation=observation)
    context['place_plan'] = await controller.call_algorithm(controller.algorithms.plan_place, observation,
        controller.state['target_id'], controller.state['arm'], controller.memory.collision.scene, context['holding'],
        controller.state['destination_id'], planning_settings=controller.transfer_settings(context),
        placement_request=request,
        placement_resolution=context['placement_resolution'], report_progress=True)
    binding.require_current(controller.motion_plan_binding(context))
    context['place_plan']['input_binding'] = binding.model_dump()
    context['place_plan_observation_id'] = context['observation']['observation_id']
    context['place_plan_binding'] = {key: controller.state[key] for key in ('target_id', 'destination_id', 'arm')}
    return context['place_plan']

async def execute_place(controller, context):
    controller.task_progress.check_transfer('execute_place', controller.state['target_id'],
                                            (context.get('destination') or {}).get('reference_id'))
    expected = {key: controller.state[key] for key in ('target_id', 'destination_id', 'arm')}
    if context.get('place_plan_binding') != expected:
        raise ValueError('place_plan_binding_changed')
    return await controller.execute_place(context)
