import { skillName } from '../task/action-names.js';
import { modelCallInfo } from '../lab/replay/replay-story.js';
import { formatJson, traceDetails, confidenceLabel, candidateCount, createEventTitleResolver } from '../task/model.js';

const EXECUTION_STAGE_LABELS = {
  execution_stage_start: '阶段开始',
  execution_stage_complete: '阶段完成',
  execution_stage_error: '阶段失败',
};
const SKILL_EVENT_LABELS = {
  skill_start: '开始',
  skill_complete: '完成',
  skill_error: '失败',
};
const SYSTEM_EVENT_LABELS = {
  planning_attempt_failed: '规划无解', observation_annotated: '观测图上的身份和几何来源',
  responses_localization: 'Responses 已定位首帧物体并关联角色', task_grounding_evidence: 'Responses 绑定实例与任务角色',
  task_grounding_committed: '已提交 RGBD 身份与任务引用', observed_support_refreshed: '已确认当前支撑关系',
  graspgen_batch_complete: 'GraspGen 候选采样完成', current_camera_boxes: 'Responses 返回实例框、身份与角色',
};
const CATEGORY_LABELS = { jev: '历史模型记录', skill: 'Skill 执行', algorithm: '算法计算', system: '系统事件' };
const PLANNING_BATCH_LABELS = {
  planning_batch_start: '批量抓取规划开始',
  planning_batch_complete: '批量抓取规划完成',
  ik_batch_start: '批量 IK 开始',
  ik_batch_complete: '批量 IK 完成',
};
const PLACEMENT_LABELS = {
  placement_orientation_filter: '执行臂放置姿态筛选',
  placement_layout: '放置区域分区与位置候选',
  placement_position_checked: '固定 TCP 平面位置的世界偏航角候选',
  placement_candidate_selected: '选定完整放置及撤离方案',
};

function candidateIndicesLabel(indices) {
  if (Array.isArray(indices)) return indices.join(', ');
  if (Array.isArray(indices?.first) && Number.isFinite(indices.count)) {
    return `${indices.first.join(', ')}（仅展示 ${indices.first.length} 个，共 ${indices.count} 个）`;
  }
  return '未提供';
}

// Display copy only: preserve received events and their original model evidence.
function summarizeIkCandidateIds(value) {
  if (Array.isArray(value)) return value.map(summarizeIkCandidateIds);
  if (value === null || typeof value !== 'object') return value;
  return Object.fromEntries(Object.entries(value).map(([key, item]) => {
    if (key === 'candidate_indices' && candidateCount(item) !== null) {
      return ['candidate_count', candidateCount(item)];
    }
    return [key, summarizeIkCandidateIds(item)];
  }));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function addJson(parent, label, value) {
  const section = element('details', 'trace-data');
  section.append(element('summary', '', label), element('pre', '', formatJson(value)));
  parent.append(section);
}

export function createTraceList(container, counter) {
  let signature = '';
  const expanded = new Set();
  return function render(events = [], contextEvents = events) {
    const nextSignature = JSON.stringify(events === contextEvents ? events : [events, contextEvents]);
    if (nextSignature === signature) return;
    counter.textContent = events.length;
    if (!events.length) {
      container.replaceChildren();
      const empty = element('div', 'trace-empty');
      empty.append(element('div', 'trace-empty-icon', '⌘'), element('strong', '', '等待第一条指令'), element('p', '', '任务开始后，这里按时间记录模型调用、Skill 执行、算法计算和系统事件。'));
      container.append(empty);
      signature = nextSignature;
      return;
    }
    const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 80;
    const titleForEvent = createEventTitleResolver(contextEvents);
    const cards = events.map((event, index) => {
      const key = String(event.id ?? index);
      const isJev = event.kind === 'jev';
      const stageLabel = EXECUTION_STAGE_LABELS[event.kind];
      const stageSkill = skillName(event.data?.skill) ?? '执行';
      const skillLabel = SKILL_EVENT_LABELS[event.kind];
      const systemLabel = SYSTEM_EVENT_LABELS[event.kind];
      const failed = ['error', 'task_failure', 'skill_error', 'execution_stage_error', 'algorithm_error'].includes(event.kind);
      const algorithmEvent = ['algorithm_start', 'algorithm_complete', 'algorithm_error'].includes(event.kind);
      const placementLabel = PLACEMENT_LABELS[event.kind];
      const batchLabel = PLANNING_BATCH_LABELS[event.kind] && titleForEvent(event,
        event.kind.startsWith('planning_batch_') ? event.title ?? PLANNING_BATCH_LABELS[event.kind] : PLANNING_BATCH_LABELS[event.kind]);
      const ikBatch = ['ik_batch_start', 'ik_batch_complete'].includes(event.kind);
      const ikSkill = skillLabel && [event.title, event.data?.skill, event.data?.id].includes('evaluate_arms');
      const category = isJev ? 'jev' : event.kind === 'vision_model_call' ? 'visual' : stageLabel || skillLabel ? 'skill' : batchLabel || algorithmEvent || placementLabel ? 'algorithm' : 'system';
      const batchFailed = ['planning_batch_complete', 'ik_batch_complete'].includes(event.kind) && event.data?.success_count === 0;
      const card = element('details', `trace-card ${failed ? 'trace-error' : batchFailed || event.kind === 'planning_attempt_failed' ? 'trace-warning' : ''}`);
      card.open = expanded.has(key);
      card.addEventListener('toggle', () => { if (card.open) expanded.add(key); else expanded.delete(key); });
      const summary = element('summary', 'trace-summary');
      const number = element('span', 'trace-number', String(index + 1).padStart(2, '0'));
      const text = element('div', 'trace-title');
      const visual = category === 'visual' && modelCallInfo(event);
      const title = visual ? visual.purpose : titleForEvent(event);
      text.append(element('strong', '', batchLabel ?? placementLabel ?? systemLabel ?? title ?? event.kind ?? '事件'));
      const data = traceDetails(event.data);
      const meta = element('div', 'trace-meta');
      meta.append(element('span', `trace-kind trace-kind-${category}`, visual ? visual.type : CATEGORY_LABELS[category]));
      const action = stageLabel ?? skillLabel ?? ({algorithm_start: '开始', algorithm_complete: '完成', algorithm_error: '失败'})[event.kind];
      if (action) meta.append(element('span', '', action));
      if (stageLabel) meta.append(element('span', '', `${stageSkill} 内部阶段`));
      if (data.duration_s !== null) meta.append(element('span', '', `${data.duration_s.toFixed(2)} 秒`));
      if (isJev && data.confidence !== null) meta.append(element('span', 'confidence', `置信度 ${confidenceLabel(data.confidence)}`));
      text.append(meta);
      const detail = event.data ?? {};
      if (event.kind === 'task_route' && detail.incompatible_clause)
        text.append(element('p', 'trace-event-note', '原选择 ' + detail.decision + ' 无法满足“' + detail.incompatible_clause + '”。'));
      const arrival = detail.release_endpoint?.joint_arrival;
      if (Number.isFinite(arrival?.max_error_deg) && Number.isFinite(arrival.tolerance_deg)
          && ['container_entry_confirmed', 'surface_release_confirmed'].includes(event.kind)) {
        text.append(element('p', 'trace-event-note',
          `${detail.arm} 臂松爪 · 七轴最大偏差 ${arrival.max_error_deg.toFixed(3)}° · 容差 ${arrival.tolerance_deg}°`));
      }
      if (Number.isFinite(detail.offset_world_z_m)) {
        const height = `基座 +Z ${Math.round(detail.offset_world_z_m * 100)} cm`;
        if (event.kind === 'planning_complete' && Number.isInteger(detail.model_candidate_index)) {
          text.append(element('p', 'trace-event-note', `${height} · 选中原始候选 ${detail.model_candidate_index}（从 0 编号）`));
        } else if (event.kind === 'planning_start' && Number.isInteger(detail.submitted)) {
          text.append(element('p', 'trace-event-note', `${height} · 本批 ${detail.submitted} 个候选`));
        }
      }
      if (batchLabel && Number.isFinite(event.data?.batch_index)) {
        const batch = event.data;
        const count = candidateCount(batch.candidate_indices);
        const candidates = ikBatch || Number.isFinite(batch.batch_size) ? `候选 ${count ?? '—'} 个` : `候选编号 ${candidateIndicesLabel(batch.candidate_indices)}`;
        const batchTitle = `批次 ${batch.batch_index} / ${batch.batch_count ?? '—'}`;
        text.append(element('p', 'trace-event-note', `${batchTitle} · ${candidates} · ${batch.arm ?? '—'} 臂`));
        if (Number.isFinite(batch.success_count) && event.kind !== 'ik_batch_start') {
          const remaining = ikBatch && count !== null && batch.success_count >= 0 && batch.success_count <= count
            ? ` · 未通过 ${count - batch.success_count} 个` : '';
          const checked = batch.command_validated_candidate_count;
          const result = ikBatch ? `通过 ${batch.success_count} 个${remaining}`
            : Number.isFinite(checked) ? `完整执行检查通过 ${checked} 个 · SDK 求解成功 ${batch.solver_success_count} 个`
              : `历史成功数 ${batch.success_count} · 执行检查结果见失败明细和最终规划结果`;
          text.append(element('p', 'trace-event-note', result));
          const failures = Array.isArray(batch.failures) ? batch.failures : batch.failures?.first ?? [];
          for (const failure of failures) {
            text.append(element('p', 'trace-event-note', `候选 ${failure.candidate_index} · ${failure.stage} · ${failure.code ?? failure.status ?? failure.error}`));
          }
          if (Number.isFinite(batch.failures?.count) && batch.failures.count > failures.length) {
            text.append(element('p', 'trace-event-note', `失败明细共 ${batch.failures.count} 条，实时摘要显示前 ${failures.length} 条，完整记录见实验原始数据。`));
          }
        }
      }
      if (event.kind === 'planning_attempt_failed') {
        text.append(element('p', 'trace-event-note', `${event.data?.arm ?? '—'} 臂本次规划无解，尚未执行运动。`));
      }

      if (event.data?.error) {
        text.append(element('p', 'trace-event-error', `${event.data.skill ? `${skillName(event.data.skill)} · ` : ''}${event.data.error}`));
      }
      summary.append(number, text, element('span', 'trace-chevron', '⌄'));
      card.append(summary);
      const content = element('div', 'trace-content');
      content.append(element('code', '', [event.kind, event.title].filter(Boolean).join(' · ')));
      if (stageLabel) {
        content.append(element('p', 'trace-value-note', `该阶段由 Skill「${stageSkill}」执行。`));
        addJson(content, '阶段数据', event.data ?? null);
      } else if (isJev) {
        addJson(content, '输入状态', data.state);
        addJson(content, '问题', data.questions);
        addJson(content, '结构化输出', data.output);
        addJson(content, '历史模型返回的概率与置信度', data.provider_details);
        content.append(element('p', 'trace-value-note', `置信度：${confidenceLabel(data.confidence)} · 耗时：${data.duration_s === null ? '未提供' : `${data.duration_s.toFixed(3)} 秒`}`));
        addJson(content, '完整事件数据（含错误与用量）', event.data);
      } else {
        addJson(content, '事件数据', ikBatch || ikSkill ? summarizeIkCandidateIds(event.data ?? null) : event.data ?? null);
      }
      if (event.time !== undefined) content.append(element('p', 'trace-value-note', `事件时间：${event.time}`));
      card.append(content);
      return card;
    });
    container.replaceChildren(...cards);
    signature = nextSignature;
    if (nearBottom) container.scrollTop = container.scrollHeight;
  };
}
