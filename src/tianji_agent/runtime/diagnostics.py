"""Present recorded failure evidence without guessing a model's internal reasoning."""
import math
from collections import Counter
from copy import deepcopy

from ..robot.errors import exception_details, failure_source
from .execution_state import PolicyStopped, UnhandledSkillResult


def skill_error_result(error, state, arguments):
    """Use the same typed outcome in graph routing and permanent object history."""
    code = getattr(error, 'code', None) or str(error) or type(error).__name__
    details = exception_details(error)
    unknown = details.get('status') == 'unknown' or code.startswith((
        'task_grounding_unknown', 'grounding_capture_invalidated', 'grounding_database_revision_changed',
        'visual_identity_unknown', 'task_target_geometry_unknown', 'source_objects_unknown',
        'observed_support_unknown', 'observed_support_current_geometry_required',
        'historical_selection_unknown', 'pickup_event_unknown', 'historical_geometry_unconfirmed',
        'unpack_product_not_localized',
        'observed_instance_missing_or_ambiguous', 'task_completion_unconfirmed'))
    if code.startswith('task_completion_unconfirmed') and any(
            check.get('status') in {'yes', 'no'}
            and check['status'] != check.get('expected_status', 'yes')
            for check in details.get('diagnostic_checks', []) if check.get('required') is True):
        unknown = False
    return {'success': False, 'status': 'unknown' if unknown else 'failure',
        'arm': state.get('arm'), 'generation': state.get('generation'),
        'target_id': details.get('target_id') or arguments.get('target_id') or state.get('target_id'),
        'failure_source': failure_source(error), 'reason': code, 'error_code': getattr(error, 'code', None) or code.partition(':')[0],
        'message': str(error)[:1000], 'details': details,
        'partial_execution': deepcopy(state.get('current_step'))}


def judgment_details(result, requests, *, failed_names=None):
    """Keep the actual question alongside the score used by the acceptance rule."""
    details = deepcopy(result.get('evidence', {}))
    details['component'] = details.get('component') or 'visual_model'
    details['judgments'] = deepcopy(result['judgments'])
    recorded = {check['name']: check for check in details.get('diagnostic_checks', [])}
    details['diagnostic_checks'] = []
    for request in requests:
        row = result['judgments'][request.name]
        choice = 'confidence' in row
        check = recorded.get(request.name) or {
            'name': request.name, 'question': request.instructions,
            'actual': (row.get('value', row['status']) if details['component'] == 'responses' else
                       row.get('confidence') if choice else row.get('probability')),
            'answer': deepcopy(row)}
        check.update(status=row['status'], required=failed_names is None or request.name in failed_names)
        details['diagnostic_checks'].append(check)
    return details


def _bounded(value, depth=0):
    if isinstance(value, str):
        if value.startswith('data:image/'):
            return '[image omitted]'
        return value[:1200]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= 3:
        return '[see archived evidence]'
    if isinstance(value, list):
        return [_bounded(item, depth + 1) for item in value[:24]]
    if isinstance(value, dict):
        return {key: _bounded(item, depth + 1) for key, item in list(value.items())[:24]
                if key.lower() not in {'api_key', 'authorization', 'headers', 'images', 'image',
                                       'image_url', 'rgb_jpeg', 'mask', 'cloud', 'rgb', 'depth'}}
    return str(value)[:200]


def _component(code, details):
    if details.get('failure_source') == 'tianji_base':
        return details.get('component', 'tianji_base')
    if code in {'CUROBOV2FAST_TRAJOPT_FAILED', 'CUROBOV2FAST_TRAJECTORY_COLLISION'}:
        return 'motion_planning'
    if code == 'CUROBOV2FAST_WORKSPACE_BLOCK_COORDINATES_INVALID':
        return 'workspace_tsdf'
    if code == 'CUROBOV2FAST_CUDA_CONTEXT_LOST':
        return 'curobov2fast_gpu'
    if code == 'CUROBOV2FAST_CUDA_OUT_OF_MEMORY':
        return 'curobov2fast_resource'
    if code == 'unpacked_object_outside_execution_workspace':
        return 'motion_planning'
    if code == 'scene_depth_coverage_unconfirmed':
        return 'perception_mapping'
    if code == 'unpack_depth_unconfirmed_after_observation':
        return 'perception_geometry'
    if code == 'explicit_observation_return_required':
        return 'policy_runtime'
    if code in {'placement_no_candidate', 'place_no_valid_candidate', 'no_collision_free_source_ik',
                'grasp_candidate_preconditions_rejected', 'no_grasp_within_tcp_axis_limits',
                'no_tianji_contact_candidate', 'place_tcp_axis_limit'}:
        return 'motion_planning'
    if details.get('component'):
        return details['component']
    if code.startswith(('planning_', 'grasp_lift_', 'execution_observation_',
                        'execution_collision', 'no_reachable_arm')):
        return 'motion_planning'
    if code.startswith('sam3_'):
        return 'sam3'
    if code.startswith(('decisions_', 'invalid_wrist_judgment')):
        return 'decisions'
    if code.startswith(('responses_', 'task_completion_unconfirmed', 'visual_identity', 'instance_registration_unconfirmed')):
        return 'responses'
    return 'policy_runtime'


def _planning_evidence(details):
    failures = details.get('failures', [])
    counts = Counter((row.get('stage', 'unknown'), row.get('code') or row.get('status', 'unknown'))
                     for row in failures)
    checks = []
    # Keep different reasons visible; several phases may reject the same candidate.
    seen = set()
    for row in failures or [{'details': details}]:
        evidence = row.get('details', {})
        if evidence.get('first_world_collision'):
            checks.append({'name': 'world_collision', 'status': 'failed',
                'candidate_id': row.get('candidate_index'), 'stage': row.get('stage'),
                'question': '完整机器人是否满足当前实测障碍的硬净距？',
                'actual': deepcopy(evidence['first_world_collision'])})
        coverage_status = 'diagnostic' if evidence.get('unknown_space_motion_gate') is False else 'failed'
        for coverage in evidence.get('observation_coverage', []):
            if coverage.get('covered') is not False:
                continue
            key = (row.get('candidate_index'), coverage.get('first_unobserved_sample_index'),
                   coverage.get('sample_offset'))
            if key in seen:
                continue
            seen.add(key)
            fields = ('first_unobserved_sample_index', 'sample_offset', 'first_unobserved_sphere_index',
                      'first_unobserved_sphere_world_m', 'first_unobserved_motion_envelope_m',
                      'closest_capture_robot_sphere_world_m', 'minimum_capture_containment_gap_m',
                      'unobserved_sphere_count', 'unobserved_sphere_count_is_lower_bound',
                      'coverage_evaluation_complete', 'first_unobserved_link', 'segment_joint_delta_rad',
                      'camera_certificates', 'diagnosis_scope', 'union_subdivision_resolution_m', 'scene_token')
            checks.append({'name': 'observed_motion_coverage', 'status': coverage_status,
                           'candidate_id': row.get('candidate_index'),
                           'question': '轨迹扫掠体积是否都有有效观测覆盖证据？',
                           'actual': {field: coverage[field] for field in fields if field in coverage},
                           'expected': 'diagnostic_only_not_motion_gate' if coverage_status == 'diagnostic' else 'covered=true'})
            for camera in coverage.get('camera_certificates', []):
                checks.append({'name': 'camera_motion_coverage', 'status': coverage_status,
                    'candidate_id': row.get('candidate_index'), 'camera_id': camera.get('camera'),
                    'question': '该相机的投影和深度是否单独证明整个扫掠球可见？',
                    'actual': deepcopy(camera), 'expected': 'whole_sphere_certified'})
            if len(checks) >= 12:
                break
        if len(checks) >= 12:
            break
    summaries = [{'stage': stage, 'code': code, 'count': count} for (stage, code), count in counts.items()]
    if not summaries and isinstance(details.get('failure_counts'), list):
        summaries = deepcopy(details['failure_counts'])
    search = details.get('placement_search')
    if isinstance(search, dict):
        checks.append({'name': 'bounded_placement_search', 'status': 'failed',
                       'question': '当前抓取姿态和场景下，已尝试的放置候选为何未通过？',
                       'actual': deepcopy(search)})
        phases = search.get('phase_failures', [])
        summaries = ([{'stage': row['phase'], 'code': row['code'], 'count': row['count']} for row in phases]
                     if phases else [{'stage': 'release_pose', **row} for row in search.get('failure_counts', [])])
    return checks, summaries


def build_failure_report(code, details, state):
    component = _component(code, details)
    checks = deepcopy(details.get('diagnostic_checks', []))
    known = list(details.get('known_facts', []))
    unknown = list(details.get('unknowns', []))
    counts = []
    # Query evidence remains useful even when the later failure is identity or depth.
    for query in details.get('sam3_queries', []):
        checks.append({key: deepcopy(query[key]) for key in (
            'component', 'stage', 'camera_id', 'prompt', 'status', 'candidate_count',
            'candidate_scores', 'error', 'request_hash') if key in query})
        checks.extend(deepcopy(query.get('diagnostic_checks', [])))
    if component == 'motion_planning':
        if details.get('stage') == 'source_clearance_lift':
            checks.append({'name': 'source_clearance_lift', 'status': 'failed',
                'question': '当前发布的来源碰撞层与目标测量是否支持抬升高度计算？',
                'actual': deepcopy(details)})
        planning_checks, counts = _planning_evidence(details)
        checks.extend(planning_checks)
        summary = '运动规划或执行前的几何检查未通过。'
        if counts:
            known.append('候选失败记录共 ' + str(sum(row['count'] for row in counts))
                         + ' 条；同一候选可能在不同阶段出现，不能当作独立候选数量。')
        if any(check['name'] == 'observed_motion_coverage' and check['status'] == 'failed'
               for check in planning_checks):
            known.append('存在扫掠体积缺少有效观测覆盖证据的记录；这不等于已证实发生碰撞。')
            unknown.append('单凭覆盖拒绝不能确定是实际遮挡、视野缺口还是数值边界；需核对坐标、包络与捕获几何。')
        next_step = '按候选、阶段和拒绝码核查轨迹。覆盖不足时核对首个缺口及数值边界。'
        if code == 'CUROBOV2FAST_TRAJECTORY_COLLISION' and details.get('first_world_collision'):
            summary = '规划轨迹未通过实测场景碰撞检查。'
            next_step = '按场景令牌核对首次碰撞的采样点、连杆和障碍物几何。'
        if details.get('endpoint') == '/tools/plan_dual_observation' and 'goal_valid' in details:
            blocked = [label for key, label in (('start_valid', '起点'), ('goal_valid', '终点')) if not details[key]]
            summary = ('双臂' + '和'.join(blocked) + '未通过硬检查，已停止规划。' if blocked else
                       '双臂起点和终点均通过硬检查，求解器未返回合格轨迹。')
            if details.get('fresh_backend_verification'):
                known.append('已用独立双臂规划器在同一张图上复核一次，首次失败已归档。')
            checks.append({'name': 'dual_joint_planning', 'status': 'failed',
                           'question': '双臂起终点检查和原生求解结果如何？',
                           'actual': {key: details[key] for key in ('scene_token', 'start_valid', 'goal_valid',
                               'planning_attempts', 'graph_calls', 'graph_path_found', 'last_validation',
                               'fresh_backend_verification') if key in details}})
            next_step = ('核对对应端点的关节、碰撞部件和实测场景。' if blocked else
                         '核对原生路径搜索结果与最后一次校验记录。')
    elif component == 'robot_execution' and details.get('stage') == 'gripper_departure':
        before = details.get('closed_sample')
        after = details['error_details']
        state_code = after.get('state_code')
        label = '正在闭合（4）' if state_code == 4 else f'状态码 {state_code}'
        movement = '抬升' if before else '下一段运动'
        summary = f"{after['arm']} 臂夹爪在{movement}前复查未通过，{label}。轨迹未下发。"
        if before and before.get('position_counts') is not None:
            known.append(f"闭爪完成时{before['state_name']}，开度 {before['position_counts']}。"
                         f"抬升前开度 {after['position_counts']}。")
        checks.append({'name': 'gripper_departure', 'status': 'failed', 'actual': {
            'close': before, 'departure': after, 'submitted_points': details['submitted_points']}})
        next_step = '核对夹爪反馈和接触状态，确认稳定后再执行运动。'
    elif component == 'robot_execution' and details.get('stage') == 'gripper_completion':
        feedback = [row['actual'] for row in checks if row.get('name') == 'gripper_completion_feedback']
        labels = [f"{row['arm']} 臂夹爪反馈为{row.get('state_name') or '未知状态'}（{row.get('state_code')}）"
                  for row in feedback]
        summary = '等待夹爪完成超时。' + '，'.join(labels)
        next_step = '核对该段闭合或张开命令、编码器和实物状态。'
    elif details.get('failure_source') == 'tianji_base':
        summary = 'tianji_base 通信、设备反馈或命令执行失败。'
        next_step = '核对 Base 返回的原始错误和设备反馈。'
    elif component == 'workspace_tsdf':
        summary = '匿名 TSDF 地图块坐标越界，当前碰撞地图更新失败。'
        for number, attempt in enumerate(details.get('attempts') or (), 1):
            if not isinstance(attempt, dict):
                continue
            actual = {key: attempt[key] for key in (
                'stage', 'axis', 'invalid_block_count', 'native_axis', 'native_range', 'message') if key in attempt}
            if coordinates := attempt.get('block_coordinates'):
                actual['first_invalid_block_xyz'] = coordinates[0]
            limits = attempt.get('grid_range_xyz')
            if isinstance(limits, (list, tuple)) and len(limits) == 2:
                actual['grid_min_xyz'], actual['grid_max_xyz'] = limits
            checks.append({'name': 'workspace_block_coordinates', 'status': 'failed',
                           'attempt': number,
                           'actual': actual})
        next_step = '按曝光和父地图标识重放建图，核对每次更新中异常块的坐标与合法范围。'
    elif component == 'curobov2fast_gpu':
        summary = 'cuRoboV2-Fast 的 CUDA 上下文失效，本次规划计算中断。'
        next_step = '核对规划服务的首个 CUDA 错误和场景重建记录。'
    elif component == 'curobov2fast_resource':
        summary = 'cuRoboV2-Fast GPU 显存不足，本次计算未完成；不能据此判断任务不可达或碰撞无解。'
        if details.get('allocator_message'):
            checks.append({'name': 'cuda_memory_allocator', 'status': 'failed',
                           'actual': details['allocator_message']})
        next_step = '核对分配器原始消息、常驻规划器显存及当前步骤的临时分配峰值。'
    elif component == 'perception_mapping':
        summary = '空间记忆缺少当前有效几何，需要补齐对应实例的碰撞模型。'
        for field, label in (('missing_entity_ids', '碰撞层缺失或未启用'), ('stale_entity_ids', '几何已过期'),
                             ('unpublished_entity_ids', '碰撞层未发布'), ('required_layers_not_retained', '原障碍层未保留')):
            entities = details.get(field, [])
            if entities:
                known.append(label + '：' + '、'.join(str(entity) for entity in entities))
        unknown.append('几何缺失本身不能确定是遮挡、分割零候选还是身份未确认；需核对当前采集证据。')
        next_step = '核对相应实体的三相机 SAM3 候选、Responses 实例归属和实测深度。'
    elif code == 'fixed_task_instruction_mismatch':
        summary = '首帧核对发现指令与固化 Graph 不一致，已在执行前停止。'
        known.append('冲突内容为“' + details['clause'] + '”。')
        next_step = '核对任务原文、Decisions 的路由选择和首帧返回的冲突内容。'
    elif component == 'decisions' and details.get('stage') == 'route_task':
        summary = 'Decisions 未返回有效任务路由，未进入 Graph。'
        next_step = '核对任务文本、路由选项和 Decisions 原始返回。'
    elif component == 'decisions':
        summary = 'Decisions 请求、返回解析或判断验收未通过；具体环节见错误码和检查项。'
        if not unknown:
            unknown.append('接口未提供模型内部判断理由；分数本身不能证明是遮挡、颜色、提示词或分割造成。')
        next_step = '打开对应 observation_id/request_hash 的当前图像、候选标注、问题和原始回答，核对具体未通过项。'
    elif component == 'sam3':
        summary = 'SAM3 候选生成或分割证据未满足后续要求；返回零候选不等于分割低分。'
        if not unknown:
            unknown.append('没有服务返回的分数及内部过滤规则时，不能断言是分割置信度低。')
        next_step = '按相机和 prompt 检查返回候选数、分割分数、掩码面积和有效深度像素；区分服务错误、零候选和几何过滤。'
    else:
        summary = '任务在当前步骤停止，具体原因见错误码和记录证据。'
        next_step = '核查失败步骤和归档证据；未记录的原因保持未知。'
    if details.get('endpoint') and details.get('http_status'):
        checks.append({'name': 'algorithm_response', 'status': 'failed',
                       'actual': {'endpoint': details['endpoint'], 'http_status': details['http_status']}})
    if details.get('message'):
        checks.append({'name': 'reported_error', 'status': 'failed', 'actual': details['message']})
    if details.get('validation_errors'):
        checks.append({'name': 'policy_validation', 'status': 'failed',
            'question': 'Responses 输出是否满足类型、引用范围和技能契约？',
            'actual': deepcopy(details['validation_errors'])})
    evidence = details.get('evidence', {})
    # Long inventories must not hide the rejected candidate beyond the preview limit.
    checks.sort(key=lambda row: (
        not (row.get('candidate_id') is not None and row.get('candidate_id') == details.get('candidate_id')),
        row.get('required') is False,
        row.get('status') not in {'unknown', 'no', 'fail', 'failed', 'error', 'no_candidates'}))
    report = {'failure_source': details.get('failure_source', 'task'), 'component': component, 'code': code, 'summary': summary,
              'skill': (state.get('current_step') or state.get('failed_step') or {}).get('skill'),
              'stage': details.get('stage') or (state.get('current_step') or state.get('failed_step') or {}).get('skill'),
              'target_id': state.get('target_id'), 'arm': state.get('arm') or details.get('arm'),
              'observation_id': details.get('observation_id') or evidence.get('observation_id'),
              'request_hash': details.get('request_hash') or evidence.get('request_hash'),
              'checks': [_bounded(row) for row in checks[:32]],
              'known_facts': known, 'unknowns': unknown, 'next_step': next_step,
              'failure_counts': counts, 'evidence_refs': deepcopy(details.get('evidence_refs', []))}
    if report['request_hash']:
        report['evidence_refs'].append({'request_hash': report['request_hash']})
    return report


def failure_record(error, state):
    code = getattr(error, 'code', None) or str(error)
    details = exception_details(error)
    source = failure_source(error)
    record = {}
    if isinstance(error, (PolicyStopped, UnhandledSkillResult)):
        record['policy_failure'] = {'code': code, 'details': deepcopy(details)}
        result = details.get('result') or details.get('last_result') or {}
        if result.get('status') in {'failure', 'failed', 'unknown', 'rejected'} or result.get('success') is False:
            code = result.get('error_code') or result.get('reason') or code
            details = result_details(result)
            source = result.get('failure_source', source)
            if result.get('skill'):
                state = {**state, 'current_step': {'skill': result['skill']}}
            if result.get('evaluations'):
                details['diagnostic_checks'] = [{'name': 'arm_reachability', 'actual': result['evaluations']}]
    details['failure_source'] = source
    record.update(failure_source=source, error_code=code, error_details=details,
                  failure_report=build_failure_report(code, details, state))
    return record


def result_details(result):
    """Verification skills return their own evidence directly, unlike raised service errors."""
    fields = ('component', 'stage', 'purpose', 'message', 'observation_id', 'request_hash',
              'diagnostic_checks', 'known_facts', 'unknowns', 'evidence_refs', 'sam3_queries')
    details = {}
    semantic = result.get('evidence') or {}
    if not isinstance(semantic, dict):
        semantic = {}
    for source in (semantic.get('evidence') or {}, semantic, result.get('visual_evidence') or {},
                   result, result.get('details') or {}):
        details.update({key: deepcopy(source[key]) for key in fields if key in source})
    details.update(deepcopy(result.get('details') or {}))
    for key in ('observation_assessment', 'workspace_evidence'):
        if result.get(key):
            details.setdefault('diagnostic_checks', []).append({'name': key, 'actual': deepcopy(result[key])})
    return details
