import { failureSourceLabel, summaryItems as reportItems } from './api.js';
const FAILURE_EVENTS = new Set(['task_failure', 'skill_error']);
export const SUCCESS_STATUSES = new Set(['success', 'succeeded', 'complete', 'completed']);
const REPORT_LISTS = ['checks', 'failure_counts', 'known_facts', 'unknowns', 'evidence_refs'];

export async function loadArchivedFailureReport(events, fetchArtifact) {
  const source = events.findLast(event => event.data?.failure_report);
  const report = source?.data.failure_report;
  if (!source?.artifact || !REPORT_LISTS.some(key => report[key]?.first)) return events;
  let fullReport;
  try {
    fullReport = (await fetchArtifact(source.artifact)).failure_report;
    if (!fullReport) throw new Error('归档未包含完整失败报告');
  } catch (error) {
    fullReport = {...report, unknowns:[...reportItems(report.unknowns), `完整失败报告读取失败：${error.message}`]};
  }
  return events.map(event => event === source ? {...event, data:{...event.data, failure_report:fullReport}} : event);
}

function recordedFailure(run, events) {
  const end = events.findLast(event => event.kind === 'run_end')?.data ?? {};
  const report = run.failure_report ?? end.failure_report
    ?? events.findLast(event => event.data?.failure_report)?.data.failure_report;
  // An intermediate skill error belongs to its recovery, not the task conclusion.
  const failures = events.filter(event => FAILURE_EVENTS.has(event.kind)
    && (run.status !== 'running' || event.kind === 'task_failure'));
  const succeeded = SUCCESS_STATUSES.has(run.status ?? end.status);
  return { report: succeeded ? null : report, end, failures, succeeded };
}

export function failureSummary(run = {}, events = []) {
  const { report, end, failures, succeeded } = recordedFailure(run, events);
  if (succeeded) return '';
  const source = failureSourceLabel(run.failure_source ?? report?.failure_source ?? end.failure_source
    ?? failures.findLast(event => event.data?.failure_source)?.data.failure_source);
  return [source, failureDescription(run, events)].filter(Boolean).join(' · ');
}

function failureDescription(run, events) {
  const { report, end, failures, succeeded } = recordedFailure(run, events);
  if (succeeded) return '';
  if (report) {
    const original = report.original_task_failure;
    const step = original?.partial_execution ?? run.failed_step ?? end.failed_step;
    const skill = original?.skill ?? step?.skill ?? report.skill ?? report.stage;
    const code = original?.error_code ?? report.code;
    const invocation = original?.invocation_id ?? step?.invocation_id;
    const service = invocation && events.find(event => event.kind === 'algorithm_error'
      && (event.invocation_id ?? event.data?.invocation_id) === invocation);
    const details = run.error_details ?? end.error_details;
    if (code === 'CUROBOV2FAST_TRAJECTORY_COLLISION') {
      const hit = (original?.details ?? details)?.first_world_collision ?? service?.data?.details?.first_world_collision;
      if (hit?.link && Number.isInteger(hit.checked_sample_index)) {
        return [skill, code, `轨迹校验发现 ${hit.link} 与场景模型相交（采样索引 ${hit.checked_sample_index}）`].filter(Boolean).join(' · ');
      }
    }
    const upstream = (original?.details ?? details)?.error_details?.upstream;
    if (['trajectory_dispatch_uncertain', 'coordinated_trajectory_dispatch_uncertain'].includes(upstream?.error)) {
      const observed = Object.entries(upstream.observed_trajectory_states ?? {});
      const states = ['空闲', '接收轨迹中', '轨迹收齐'];
      const feedback = observed.map(([arm, value]) =>
        `${arm} 臂反馈为${states[value] ?? (Number.isInteger(value) && value >= 3 ? '执行中' : '未知')}`);
      const idle = upstream.cleanup_completed === true && observed.length > 0
        && observed.every(([arm]) => upstream.last_trajectory_states?.[arm] === 0);
      return [skill, step?.stage !== skill ? step?.stage : null, '轨迹下发未获确认', ...feedback,
        idle ? '已停止并确认空闲' : '停止状态待确认'].filter(Boolean).join(' · ');
    }
    if (code === 'place_tcp_axis_limit') {
      return [skill, code, '放置候选姿态超限'].filter(Boolean).join(' · ');
    }
    if (code === 'place_no_valid_candidate') {
      const search = original?.details?.placement_search ?? details?.placement_search;
      const failures = reportItems(search?.failure_counts);
      const count = search?.tested_candidate_count;
      if (search?.scope === 'resolved_pose_path_search' && Number.isInteger(count) && count > 0
          && failures.length === 1 && failures[0].code === 'release_goal_unreachable' && failures[0].count === count) {
        return [skill, code, `cuRobo 在已检查的 ${count} 个释放位姿中未找到可行轨迹`].join(' · ');
      }
      const phases = reportItems(search?.phase_failures);
      const labels = {approach: '持物前往预放置位的路径未通过规划', place: '从预放置位下降到释放点的路径未通过规划',
        release_goal_preflight: '释放位姿预检未通过'};
      if (phases.length) {
        const causes = [...new Set(phases.map(row => labels[row.phase] ?? row.phase).filter(Boolean))];
        if (causes.length) return [skill, code, ...causes].join(' · ');
      }
    }
    if (code === 'collection_inventory_incomplete') {
      const census = original?.details ?? details ?? {};
      const count = census.source_match_count;
      const source = Number.isInteger(count) ? `来源区清点到 ${count} 件` : count === null ? '来源区总数待确认' : null;
      const groups = Array.isArray(census.selected_groups) ? census.selected_groups.length : null;
      const missing = reportItems(census.missing_previous_ids);
      return [skill, '批量目标未找齐',
        census.scope === 'count' ? `任务还需 ${census.required_count} 件` : null,
        source,
        groups !== null && groups !== count ? `已定位 ${groups} 件` : null,
        Number.isInteger(count) && census.initial_candidate_count > count ? `初轮候选有 ${census.initial_candidate_count} 件` : null,
        missing.length ? `待找回 ID ${missing.join('、')}` : null].filter(Boolean).join(' · ');
    }
    if (code === 'task_grounding_unknown') {
      const observation = original?.details?.observation_id ?? details?.observation_id ?? report.observation_id;
      const sameFrame = (event, kind) => observation && event.kind === kind && event.data?.observation_id === observation;
      const binding = events.findLast(event => sameFrame(event, 'task_grounding_evidence') && event.data?.status === 'unknown');
      const selectors = reportItems(events.find(event => sameFrame(event, 'responses_localization'))?.data.task_selectors);
      const rows = reportItems(original?.details?.unresolved_proposals ?? details?.unresolved_proposals
        ?? binding?.data?.missing_evidence);
      const jointMismatch = rows.some(row => row.reason === 'role_combination_unmatched')
        || reportItems(binding?.data?.role_decisions).some(decision =>
          decision.selected_value === 'absent' && decision.refs?.length > 1);
      if (jointMismatch) {
        const registration = events.findLast(event => sameFrame(event, 'scene_association_committed'));
        const unresolved = reportItems(registration?.data?.unresolved_candidates);
        return [skill, '已登记实例中没有符合指令的角色组合',
          unresolved.length ? '有候选尚未确认实例 ID' : null].filter(Boolean).join(' · ');
      }
      const reasons = {no_compatible_current_instance:'当前已登记实例中没有符合此任务条件的对象', unresolved_reference:'参照物尚未绑定',
        head_direction_or_rank_unconfirmed:'头部视角无法确认方位或排序', role_identity_unknown:'实例身份待确认',
        collection_member_not_uniquely_measured:'部分目标缺少可区分的 RGBD 实例 ID',
        requested_subject_absent:'未找到符合条件的物体', role_decision_unavailable:'角色判断服务未返回有效结果'};
      const issues = rows.map(row => {
        const ref = row.proposal?.ref;
        const selector = selectors.find(item => item.ref === ref);
        const subject = row.proposal?.instruction_quote || selector?.instruction_quote || row.proposal?.scene_quote || selector?.scene_quote || ref;
        return [subject, reasons[row.reason] ?? row.reason].filter(Boolean).join(' · ');
      }).filter(Boolean);
      if (issues.length) return [skill, ...issues].filter(Boolean).join(' · ');
    }
    const validation = details?.validation_errors?.[0];
    const detail = service?.data?.error ?? original?.details?.message ?? original?.message
      ?? details?.message ?? (typeof validation === 'string' ? validation : validation?.message);
    const cause = ['grounding_capture_invalidated', 'observed_support_unknown', 'task_source_conflict'].includes(code) ? original?.details?.reason ?? details?.reason : null;
    const descriptions = {current_box_interior_missing:'缺少可核验的当前盒腔几何',
      current_support_identity_missing:'当前帧未确认来源物体的 ID', contact_or_boundary_unresolved:'目标与支撑面或盒边的关系尚未确认',
      outside_support_extent:'目标位于指定来源范围外', outside_box_height:'目标高度超出盒腔',
      robot_not_idle:'静止检查未通过', robot_feedback_unavailable:'未取得当前机器人反馈',
      robot_feedback_error:'机器人反馈异常', command_state_unavailable:'缺少运动指令状态'};
    const causeLabel = cause && (descriptions[cause] ? `${descriptions[cause]} (${cause})` : cause);
    const bridgeReason = [code, detail].some(value => typeof value === 'string' && value.includes('bridge_epoch_changed'))
      ? 'Base 的运动授权已变更，当前轨迹已被拒绝。' : null;
    const parts = [skill, code, detail, causeLabel, bridgeReason].filter(Boolean);
    const label = [...new Set(parts)].join(' · ');
    return label && report.summary && !detail ? `${label}。${report.summary}` : label || report.summary || '失败报告未记录结论';
  }
  const failure = run.failure ?? end.failure ?? failures.at(-1)?.data;
  const conclusion = run.conclusion?.brief || run.error_summary || run.conclusion?.summary
    || end.conclusion?.brief || end.error_summary || end.conclusion?.summary
    || '';
  if (conclusion) return conclusion;
  const reason = run.error || end.error || run.error_code || end.error_code || failure?.error || failure?.code;
  if (!reason) return '';
  const stage = run.failed_step?.skill ?? end.failed_step?.skill ?? failure?.stage;
  return `${stage ? `失败步骤：${stage}。` : ''}${display(reason)}`;
}

function display(value) {
  return typeof value === 'string' ? value : JSON.stringify(value);
}

const MEASUREMENT_LABELS = {
  covered: '覆盖检查通过',
  sample_index: '轨迹采样索引',
  first_unobserved_sample_index: '首个未覆盖的轨迹采样索引',
  first_unobserved_sphere_index: '首个未覆盖的碰撞球索引',
  first_unobserved_sphere_world_m: '首个未覆盖碰撞球（世界坐标 x,y,z 与半径，m）',
  closest_capture_robot_sphere_world_m: '采集时最近的机器人碰撞球（世界坐标 x,y,z 与半径，m）',
  maximum_motion_envelope_m: '最大运动包络（m）',
  first_unobserved_motion_envelope_m: '首个未覆盖位置的运动包络（m）',
  minimum_capture_containment_gap_m: '距采集时机器人包络的最小包含缺口（m）',
  depth_uncertainty_m: '深度不确定度（m）',
  checked_sphere_count: '已检查碰撞球数量',
  requested_sphere_count: '需要检查的碰撞球数量',
  unobserved_sphere_count: '未覆盖的碰撞球数量',
  unobserved_sphere_count_is_lower_bound: '未覆盖数量仅为下界',
  coverage_evaluation_complete: '覆盖检查已遍历全部位置',
  continuous_segment_envelope_checked: '已检查连续轨迹段包络',
  first_unobserved_link: '首个未覆盖的机器人连杆',
  segment_joint_delta_rad: '该轨迹段的关节变化量（rad）',
  projected_bounds_px: '投影边界（左、上、右、下，像素）',
  image_size_px: '图像尺寸（宽、高，像素）',
  required_free_depth_m: '证明球体可见所需的深度（m）',
  minimum_depth_m: '投影区域内最小实测深度（m）',
  invalid_depth_pixels: '无有效深度的像素数',
  insufficient_depth_pixels: '深度不足以证明球体可见的像素数',
  candidate_wrist_distance_range_m: '候选腕部距离范围（m）',
  reach_screening_limit_m: '腕部可达距离筛选上限（m）',
  target_centroid_world_m: '目标实测中心（世界坐标，m）',
  published_envelope_minimum_world_m: '已发布碰撞范围下界（世界坐标，m）',
  published_envelope_maximum_world_m: '已发布碰撞范围上界（世界坐标，m）',
};

const DIAGNOSTIC_LABELS = {
  sam3_internal_filter_threshold: 'SAM3 服务未返回内部过滤阈值',
  sam3_internal_rejection_reason: 'SAM3 服务未返回内部拒绝原因',
  model_internal_reason_not_returned: '接口未返回模型内部判断理由',
  sam3_score_not_recorded: '此候选未记录 SAM3 分数',
};

function measurementRows(value, element) {
  const list = element('ul', '');
  for (const [key, measured] of Object.entries(value)) {
    const label = MEASUREMENT_LABELS[key] ?? key;
    const nested = measured !== null && typeof measured === 'object' && !Array.isArray(measured);
    const row = element('li', `${label}：${nested ? '' : display(measured)}`);
    if (nested) row.append(measurementRows(measured, element));
    list.append(row);
  }
  return list;
}

// One read-only renderer for live state and archived events. Missing evidence stays missing.
export function renderFailureReport(container, run = {}, events = [], { document = container.ownerDocument,
  additionalErrors = [] } = {}) {
  const { report, end, failures, succeeded } = recordedFailure(run, events);
  const open = container.children?.[1]?.open ?? false;
  const summary = failureSummary(run, events);
  const hasDetails = !succeeded && (run.error_details || end.error_details || failures.length);
  container.replaceChildren();
  container.hidden = !summary && !hasDetails && !additionalErrors.length;
  if (container.hidden) return;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  container.append(element('p', display(summary || (succeeded
    ? '任务已成功，视频或归档存在异常记录。' : '失败原因未记录，请查看原始证据。'))));
  const details = element('details', '');
  details.open = open;
  details.className = 'failure-evidence';
  details.append(element('summary', '展开具体检查与证据'));
  if (report) {
    for (const [key, label] of [['component', '组件'], ['code', '错误码'], ['stage', '步骤'],
      ['target_id', '目标 ID'], ['arm', '执行臂'], ['observation_id', '观测 ID'], ['request_hash', '请求哈希']]) {
      if (report[key] != null) details.append(element('p', `${label}：${display(report[key])}`));
    }
    if (report.checks?.count > reportItems(report.checks).length) details.append(element('p',
      `当前仅显示 ${reportItems(report.checks).length} / ${report.checks.count} 项归档摘要，完整检查见原始事件文件。`));
    for (const check of reportItems(report.checks)) {
      const item = element('section', '');
      item.append(element('strong', check.name ?? '检查项'));
      if (check.question) {
        const question = Array.isArray(check.question)
          ? check.question.filter(part => part.type === 'input_text').map(part => part.text).join('\n')
          : check.question;
        item.append(element('p', `判断问题：${question}`));
      }
      const requirement = check.threshold == null
        ? check.expected != null ? '按预期条件检查' : '阈值未记录'
        : `要求：${check.comparison ?? '比较方式未记录'} ${display(check.threshold)}`;
      if (check.actual !== null && typeof check.actual === 'object' && !Array.isArray(check.actual)) {
        item.append(element('p', '实际值：'), measurementRows(check.actual, element), element('p', requirement));
      } else {
        item.append(element('p', `实际值：${check.actual == null ? '未记录' : display(check.actual)} · ${requirement}`));
      }
      for (const [key, label] of [['camera_id', '相机'], ['candidate_id', '候选 ID'], ['entity_id', '实体 ID']]) {
        if (check[key] != null) item.append(element('p', `${label}：${display(check[key])}`));
      }
      for (const [key, label] of [['answer', '原始回答'], ['metric', '指标'], ['sam3_score', 'SAM3 分数'],
        ['prompt', '查询描述'], ['candidate_count', '候选数量'], ['candidate_scores', '候选分数'],
        ['status', '记录状态'], ['reason', '记录原因'], ['expected', '预期值']]) {
        if (check[key] != null) item.append(element('p', `${label}：${display(check[key])}`));
      }
      const displayed = new Set(['name', 'question', 'actual', 'threshold', 'comparison', 'camera_id',
        'candidate_id', 'entity_id', 'answer', 'metric', 'sam3_score', 'prompt', 'candidate_count',
        'candidate_scores', 'status', 'reason', 'expected']);
      const remaining = Object.fromEntries(Object.entries(check).filter(([key]) => !displayed.has(key)));
      if (Object.keys(remaining).length) item.append(element('pre', JSON.stringify(remaining, null, 2)));
      details.append(item);
    }
    if (reportItems(report.failure_counts).length) {
      details.append(element('h3', '按阶段记录的失败次数'));
      for (const failure of reportItems(report.failure_counts)) details.append(element('p',
        `${failure.stage ?? '阶段未记录'} · ${failure.code ?? '原因未记录'} · ${failure.count ?? '次数未记录'} 次`));
    }
    for (const [key, label] of [['known_facts', '已知事实'], ['unknowns', '尚未确认']]) {
      if (!reportItems(report[key]).length) continue;
      details.append(element('h3', label));
      const list = element('ul', '');
      for (const fact of reportItems(report[key])) list.append(element('li',
        typeof fact === 'string' ? DIAGNOSTIC_LABELS[fact] ?? fact : display(fact)));
      details.append(list);
    }
    if (reportItems(report.evidence_refs).length) {
      details.append(element('h3', '证据引用'));
      for (const ref of reportItems(report.evidence_refs)) details.append(element('p', [
        ref.event_id != null ? `事件 #${ref.event_id}` : '', ref.artifact ? `文件：${ref.artifact}` : '',
        ref.request_hash ? `请求哈希：${ref.request_hash}` : '',
      ].filter(Boolean).join(' · ')));
    }
    if (report.stop_error) {
      details.append(element('p', `停止运动时 Base 也报错：${display(report.stop_error.message)}`));
    }
    if (report.next_step) details.append(element('p', `下一步：${display(report.next_step)}`));
  } else if (!succeeded) {
    details.append(element('p', '未归档结构化失败报告；以下为原始错误记录。'));
    const raw = { failure_source: run.failure_source ?? end.failure_source, error: run.error ?? end.error, error_code: run.error_code ?? end.error_code,
      error_details: run.error_details ?? end.error_details, failed_step: run.failed_step ?? end.failed_step,
      failure: run.failure ?? end.failure, events: failures };
    details.append(element('pre', JSON.stringify(raw, null, 2)));
  }
  for (const error of additionalErrors) details.append(element('p', display(error)));
  container.append(details);
}
