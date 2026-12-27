"""The update_scene skill: freeze its inputs, request a publication and archive verified results."""
import asyncio
from copy import deepcopy

from ..algorithm_clients.errors import AlgorithmError
from ..memory.contracts import CollisionUpdate
from ..perception.geometry.object_obb import current_object_obb
from ..perception.geometry.observation_geometry import observed_object
from ..planning.observation_motion import collision_mapping_scope, source_view_evidence
from .memory import motion_observation


def _check_mapping_frame(controller, context, observation, target_id):
    controller._check_capture_frame(context, observation)
    current = context.get('return_rgbd') or context['observation']
    if (observation['observation_id'] != current.get('observation_id')
            or observation['mapping_request_hash'] != current.get('mapping_request_hash')
            or not controller.memory.has_mapping_input(current)):
        raise ValueError('scene_update_input_unconfirmed')
    if current.get('capture_only'):
        proof = current['return_motion']
        if (target_id or proof.get('capture_hash') != observation['mapping_request_hash']
                or proof.get('observation_id') != observation['observation_id']
                or observation['views'] is not context['latest_capture']['views']):
            raise ValueError('return_survey_binding_unavailable')
    elif not controller.memory.has_measurement(observation):
        raise ValueError('scene_requires_committed_responses_observation')
    if target_id and target_id != controller.state.get('target_id'):
        raise ValueError('collision_selection_target_changed')


def scene_inputs(controller, context, *, bind_target):
    """Resolve one snapshot for the entire call. The publisher receives no task or handoff state."""
    measured = context.get('return_rgbd') or context['observation']
    target = controller.state['target_id'] if bind_target else None
    _check_mapping_frame(controller, context, measured, target)
    if bind_target and not source_view_evidence(measured, observed_object(measured, target))['views_ready']:
        raise ValueError('current_target_geometry_required')
    missing = measured.get('missing_geometry', {})
    observation = controller.memory.scene_input(motion_observation(measured), missing_evidence=missing)
    if not measured.get('capture_only'):
        uncovered = observation['identity_binding']['uncovered_obstacles']
        if uncovered:
            raise AlgorithmError('semantic_scene_identity_unresolved', code='semantic_scene_identity_unresolved',
                                 details={'unresolved': uncovered})
    return {'observation': observation, 'target_id': target, 'planning_settings': context['planning_settings'],
            'missing_geometry': missing, 'sam3_queries': measured.get('sam3_queries', [])}


async def publish_scene(controller, inputs, *, bind_target):
    """Resolve one committed input. No task selection, handoff or motion effects here."""
    observation = inputs['observation']
    target_id = inputs['target_id'] if bind_target else None
    feedback = await asyncio.to_thread(controller.simulation.joint_feedback, controller.state['generation'])
    strategy, pose = collision_mapping_scope(observation, feedback)
    source = 'synchronized_rgbd' if observation.get('capture_only') else 'responses_measurement'
    controller.check_generation()
    spatial = controller.memory.collision
    scene = spatial.scene
    exclusion_state = 'selected' if bind_target else 'observation'
    operation, reason = spatial.mapping_operation(observation, exclusion_state=exclusion_state, target_id=target_id)
    controller.emit('collision_scene_decision', '碰撞场景复用与更新依据', {
        'operation': operation, 'reason': reason, 'observation_id': observation['observation_id'],
        'input_source': source, 'request_hash': observation['mapping_request_hash'],
        'skill': 'update_scene', 'bind_target': target_id is not None,
        'camera_ids': sorted(observation['views']),
        'generation': observation['generation'], 'database_revision': observation['database_revision'],
        'source_database_revision': scene.get('database_revision') if operation != 'global' else None,
        'scene_token': scene.get('scene_token') if operation != 'global' else None,
        'exclusion_state': exclusion_state, 'target_id': target_id})
    snapshot = None
    if operation != 'reuse':
        spatial.invalidate()
        if operation == 'select':
            target = observed_object(observation, target_id)
            if target.get('cad') is None:
                current_object_obb(observation, target)
            candidate = await controller.call_algorithm(controller.algorithms.select_observed_target,
                                                        scene, observation, target_id)
        else:
            lifecycle = {**observation['mapping_lifecycle'], **CollisionUpdate.model_validate(strategy).model_dump(),
                         'invalidated_entity_ids': sorted(spatial.invalidated_ids),
                         'mapping_world': observation['mapping_world']}
            settings = {**inputs['planning_settings'], 'observation': pose['reference_joints_rad']}
            candidate = await controller.call_algorithm(controller.algorithms.build_scene,
                {**observation, 'mapping_lifecycle': lifecycle}, target_id,
                planning_settings=settings, exclusion_state=exclusion_state)
            snapshot = candidate.pop('collision_snapshot', None)
        feedback = await asyncio.to_thread(controller.simulation.joint_feedback, controller.state['generation'])
        collision_mapping_scope(observation, feedback)
        controller.check_generation()
        controller.memory.synchronize()
        if controller.memory.revision != observation['database_revision']:
            raise ValueError('collision_database_revision_changed')
        if not observation.get('capture_only') and not controller.memory.has_measurement(observation):
            raise ValueError('scene_requires_committed_responses_observation')
        coverage = spatial.accept_publication(candidate, observation, target_id=target_id,
            source_token=scene['scene_token'] if operation == 'select' else None)
        if not coverage['objects_complete']:
            return _incomplete_scene(controller, inputs, coverage)
    published_scene = spatial.scene
    controller.state['mapping_strategy'] = {**strategy, 'pose_evidence': pose, 'operation': operation}
    evidence = {
        'scene_token': published_scene['scene_token'], 'exclusion_state': exclusion_state,
        'selected_instance_id': published_scene.get('target_id') if exclusion_state in ('selected', 'held') else None,
        'excluded_instance_id': next(iter(published_scene.get('excluded_object_ids', ())), None),
        'camera_ids': sorted(observation['views']),
        'observed_instance_ids': [item['id'] for item in observation['objects']],
        'database_revision': published_scene['database_revision'],
        'validated_database_revision': observation['database_revision'], 'operation': operation,
        'source_scene_token': scene.get('scene_token') if operation != 'global' else None,
        'input_source': source, 'request_hash': published_scene['request_hash'],
        'geometry_sources': deepcopy(observation['geometry_sources']),
        'table_cache': deepcopy(published_scene.get('mapping_diagnostics', {}).get('table_cache', {})),
        'object_layers': deepcopy(published_scene.get('object_layers', {})),
        'coverage': deepcopy(published_scene.get('coverage', {})),
        'mapping_strategy': deepcopy(published_scene.get('mapping_strategy', {})),
        'missing_geometry': deepcopy(inputs['missing_geometry'])}
    if snapshot is not None and controller.experiment is not None:
        if any(snapshot.get(key) != published_scene.get(key)
               for key in ('scene_token', 'observation_id', 'generation')):
            snapshot = {'status': 'unavailable', 'reason': 'collision_snapshot_binding_mismatch'}
        lifecycle = observation['mapping_lifecycle']
        stage_context = {
            'skill': 'update_scene', 'policy_node': deepcopy(controller.state.get('active_policy_node', {})),
            'scope': strategy['requested_scope'], 'reason': strategy['scope_reason'], 'pose_evidence': pose,
            'entity_ids': deepcopy(lifecycle.get('required_entity_ids', [])),
            'retired_entity_ids': deepcopy(lifecycle.get('retired_entity_ids', [])),
            'lost_entity_ids': deepcopy(lifecycle.get('lost_entity_ids', [])),
            'exclusion_state': exclusion_state,
            'selected_instance_id': published_scene.get('target_id') if exclusion_state in ('selected', 'held') else None,
            'excluded_instance_id': next(iter(published_scene.get('excluded_object_ids', ())), None),
            'input_source': source, 'request_hash': observation['mapping_request_hash'],
            'database_revision': observation['database_revision'],
            'geometry_sources': observation['geometry_sources'],
            'world_semantics': 'committed_geometry_and_current_head',
            'object_labels': {key: value.get('description') or value.get('kind') or key
                              for key, value in observation['scene_entities'].items()}}
        snapshot['stage_context'] = stage_context
    return {**published_scene, 'scene_evidence': evidence, 'collision_snapshot': snapshot}


def publication_evidence(controller, context, inputs, result):
    _check_mapping_frame(controller, context, inputs['observation'], inputs['target_id'])
    return result.pop('scene_evidence', None), result.pop('collision_snapshot', None)


def finish_publication(controller, context, result, archive):
    """Archive only after skill effects and control generation have been verified."""
    evidence, snapshot = archive
    if evidence['operation'] == 'select':
        controller.emit('collision_target_selected', '复用同帧碰撞图并绑定抓取目标', {
            'target_id': result['target_id'], 'observation_id': result['observation_id'],
            'source_scene_token': evidence['source_scene_token'], 'scene_token': result['scene_token']})
    if snapshot is not None and controller.experiment is not None:
        stage_context = snapshot['stage_context']
        artifact = controller.experiment.collision_scene(f'collision/stage-{len(controller.events) + 1:05d}', snapshot)
        controller.emit('collision_scene_archived', '空间记忆快照', {
            'snapshot_artifact': artifact, 'status': snapshot.get('status'),
            'scene_token': result['scene_token'],
            'observation_id': result['observation_id'],
            'exclusion_state': result['exclusion_state'], 'stage_context': stage_context,
            'target_id': result.get('target_id')})
    controller.state['scene_evidence'] = evidence
    source = context.pop('return_rgbd', None) or context['observation']
    context['scene_observation'] = deepcopy(motion_observation(source))


def _incomplete_scene(controller, inputs, coverage):
    missing = coverage.get('missing_entity_ids', [])
    stale = coverage.get('stale_entity_ids', [])
    unpublished = sorted(controller.memory.collision.invalidated_ids)
    workspace = coverage['workspace_environment_enabled']
    return {'success': False, 'status': 'unknown',
            'reason': 'collision_objects_incomplete', 'details': {
                'component': 'perception_mapping', 'observation_id': inputs['observation']['observation_id'],
                'missing_entity_ids': missing, 'stale_entity_ids': stale, 'unpublished_entity_ids': unpublished,
                'known_facts': [] if workspace else ['头部深度环境碰撞层缺失或未启用'],
                'diagnostic_checks': [{'name': 'current_objects_geometry',
                    'question': '必要物体和匿名环境是否都有已启用且有效的碰撞层？',
                    'status': 'unknown', 'actual': {'missing': missing, 'stale': stale,
                        'unpublished': unpublished, 'workspace_environment_enabled': workspace},
                    'expected': {'missing': [], 'stale': [], 'unpublished': [], 'workspace_environment_enabled': True}}],
                'sam3_queries': [{key: query[key] for key in
                    ('camera_id', 'prompt', 'candidate_count', 'candidate_scores', 'status') if key in query}
                    for query in inputs['sam3_queries']]}}
