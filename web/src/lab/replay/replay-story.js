import { buildObjectTimeline, SCENE_PHASE } from '../graph/execution-graph.js';
import { memoryEntities } from '../../task/task-ledger.js';
import { SKILL_LABELS } from './replay-labels.js';
import { archiveEntityName } from './replay-objects.js';

export function collisionStages(events) {
  const completed = new Map(events.filter(event => event.kind === 'skill_complete'
    && event.invocation_id && event.data?.status === 'success' && SCENE_PHASE.includes(event.title))
    .map(event => [event.invocation_id, event.data.result]));
  const starts = new Map();
  let node = null;
  const stages = [];
  for (const event of events) {
    if (event.kind === 'policy_node_started') node = event.data;
    if (event.kind === 'skill_start' && event.invocation_id && SCENE_PHASE.includes(event.title)) {
      starts.set(event.invocation_id, {...event.data.arguments, policy_node: node});
    }
    if (event.kind !== 'collision_scene_archived' || !event.data?.snapshot_artifact || event.data.status !== 'available') continue;
    const result = completed.get(event.invocation_id);
    if (!result?.scene_token || result.scene_token !== event.data.scene_token
        || result.observation_id !== event.data.observation_id || result.coverage?.objects_complete === false) continue;
    // Old recordings already contain exact build arguments; do not guess from colors or timing.
    const args = starts.get(event.invocation_id);
    const context = event.data.stage_context ?? args ?? {};
    const selected = context.selected_instance_id
      ?? (context.bind_target || context.exclusion_state === 'selected' ? event.data.target_id : null);
    stages.push({...event, data: {...event.data, stage_context: {...context, selected_instance_id: selected}}});
  }
  return stages;
}

const PURPOSES = {
  description_instance: '初始描述绑定', physical_instance: '额外物体确认',
  object_held: '夹持检查', held_object_is_target: '持物目标身份',
  scene_identity_and_roles: '识别物体并匹配任务目标', update_object_memory: '更新物体记忆',
  locate_and_assign_instances: '定位物体并确认身份', current_camera_boxes: '在三路图像中框出物体',
  route_task: '任务路由', task_route: '任务路由', initial_scene: '固化图首帧定位',
  compile_task: '在线编排与定位', evaluate_graph_condition: '检查分支条件', verify_task_visual_conditions: '检查额外视觉要求',
  verify_unpack_input: '检查拆包前的位置', verify_placement_location: '验放', unpack_return_hands: '检查回位前的夹爪状态',
  current_instance_correspondence: '跨相机掩码对应', instance_temporal: '跨时刻实例对应',
  instance_archive: '历史档案身份恢复', instance_novelty: '新实例确认',
  initialize_objects: '登记初始实例与 Graph', associate_objects: '关联当前观测与时间记忆',
  associate_completed_objects: '核对已放置物体的身份',
  verify_release_result: '确认放置与松爪', verify_unpacking: '确认拆包产物',
  judge_predicate: '单个视觉条件', verify_placement: '放置效果核验', propose_object_poses: '生成放置位姿', verify_placement_conditions: '放置与附加视觉条件', verify_grasp_held: '腕图验握',
  verify_right_bin_drop: '确认目的地投放',
  verify_bin_drop: '确认物体入盒', semantic_judgments: '核验任务条件', task_completion: '核验最终完成条件',
};
const STATUS_NAMES = { complete: '完成', failed: '失败', warning: '需关注', incomplete: '未记录结束', recorded: '已记录', cancelled: '已取消' };
const PHASES = {
  observe: ['观测', 'observe_scene', 'observe', 'bind_objects'],
  capture: ['回位采集三路 RGBD', 'capture_return_rgbd'],
  map: SCENE_PHASE,
  grasp: ['抓取', 'identify_target', 'identify_destination', 'choose_arm', 'build_scene', 'generate_grasps', 'filter_grasp_poses', 'evaluate_arms', 'plan_grasp', 'plan_grasp_and_place', 'execute_approach', 'execute_grasp', 'close_gripper', 'execute_lift', 'verify_grasp'],
  place: ['放置', 'plan_place', 'execute_place', 'verify_release', 'verify_placement', 'verify_place', 'observe_result'],
  unpack: ['拆包', 'prepare_unpack', 'vla_unpack', 'verify_unpack'],
  return: ['回观测位', 'move_to_observe'],
  system: ['任务记录'],
};

export function baseTrajectoryTimings(events) {
  function seconds(segment, start, end) {
    const a = segment[start], b = segment[end];
    return Number.isFinite(a) && Number.isFinite(b) && b >= a ? (b - a) / 1e6 : null;
  }
  const timings = [];
  for (const event of events) {
    if (!['execution_stage_complete', 'execution_stage_error'].includes(event.kind)) continue;
    const result = event.data?.result ?? event.data?.details;
    const segments = (result?.execution ?? result)?.segments_timing;
    if (!Array.isArray(segments)) continue;
    for (const segment of segments) {
      if (segment?.kind !== 'trajectory') continue;
      timings.push({
        eventId: event.id, segment: segment.segment_index + 1,
        before: seconds(segment, 'started_mono_us', 'accepted_mono_us'),
        validation: seconds(segment, 'validation_started_mono_us', 'validation_finished_mono_us'),
        overlap: segment.validation_started_mono_us < segment.started_mono_us,
        command: seconds(segment, 'controller_command_started_mono_us', 'controller_command_finished_mono_us'),
        arrival: seconds(segment, 'accepted_mono_us', 'completed_mono_us'),
      });
    }
  }
  return timings;
}

const operations = {global: '组装场景', select: '仅绑定目标', reuse: '沿用已核对场景'};
const reasons = {
  initial_measurement: '首次测量', new_instance_measurement: '新曝光',
  publication_invalid_or_incomplete: '原场景已失效或覆盖不完整', scene_binding_changed: '用途或目标改变',
  fresh_rgbd_without_measurement: '回位同步采集',
  target_requires_measurement: '目标缺少本帧图层', target_measured_in_observation_map: '目标已在本帧测得',
  same_measurement_layers_and_binding: '测量、覆盖和绑定一致',
  position_invalidated: '原位置失效', tracking_lost: '跟踪丢失', unmeasured: '尚未测量',
  head_fragment: '头部仅见局部', visible_without_measurement: '已关联，缺少有效测量', unseen: '本帧未见',
};

export function sceneCallSummary(events) {
  const end = events.find(event => ['skill_complete', 'skill_error'].includes(event.kind) && event.title === 'update_scene');
  if (!end) return '';
  const decision = events.find(event => event.kind === 'collision_scene_decision' && event.invocation_id === end.invocation_id)?.data;
  const result = end.data?.result;
  if (end.kind === 'skill_error' || end.data?.status !== 'success') {
    const details = result?.details;
    const missing = Object.entries(details?.reasons ?? {}).map(([id, reason]) => {
      const observation = details.measurement_evidence?.[id]?.reason;
      return ['ID ' + id, reasons[reason] ?? reason, reasons[observation]].filter(Boolean).join(' · ');
    });
    return ['场景未通过', ...missing, !missing.length && result?.reason].filter(Boolean).join(' · ');
  }
  if (!decision) return '';
  const version = decision.database_revision;
  const source = decision.source_database_revision ?? result?.database_revision;
  const versions = source != null && version != null && source !== version ? `构建 v${source}，核对 v${version}` : '';
  return [operations[decision.operation], reasons[decision.reason] ?? decision.reason,
    decision.target_id && 'ID ' + decision.target_id, versions].filter(Boolean).join(' · ');
}

export function modelCallInfo(event) {
  const data = event.data ?? event;
  const type = data.endpoint?.endsWith('/responses') ? 'Responses'
    : data.endpoint?.endsWith('/decisions') ? 'Decisions' : '模型调用';
  const questionName = (data.request?.questions ?? data.questions)?.[0]?.name;
  let purpose = PURPOSES[questionName] ?? PURPOSES[data.purpose] ?? data.purpose ?? '用途未归档';
  if (type === 'Decisions' && data.purpose === 'initialize_objects') purpose = '核对分割提议与实例记忆';
  if (type === 'Responses' && ['locate_and_assign_instances', 'scene_identity_and_roles'].includes(data.purpose)) {
    purpose = data.model_call?.needs?.includes('station_review') ? '核对 A 位与下一件'
      : SKILL_LABELS[data.model_call?.skill] ?? purpose;
  }
  if (type === 'Responses' && data.missing_required_subjects?.length) purpose = '首帧未看到任务物体';
  return { type, purpose, elapsed: data.elapsed_s,
    failed: Boolean(data.error) || (Number.isFinite(data.http_status) && data.http_status >= 400) };
}

export function responseLink(document, runId, event, {prefix, reused} = {}) {
  const {purpose, elapsed, failed} = modelCallInfo(event);
  const link = document.createElement('a');
  link.href = '#replay?' + new URLSearchParams({view: 'observations', run: runId,
    observation: event.data.observation_id ?? 'request-' + event.id, call: event.id});
  link.textContent = reused ? '复用' + purpose + '结果 #' + event.id
    : [prefix, purpose, '#' + event.id, Number.isFinite(elapsed) && elapsed.toFixed(2) + ' 秒',
    failed && '请求失败'].filter(Boolean).join(' · ');
  return link;
}

export function buildReplayStages(graph) {
  const ownership = new Map();
  for (const group of buildObjectTimeline(graph)) {
    for (const stage of group.stages) for (const node of stage.nodes) ownership.set(node.id, group);
  }
  const stages = [];
  for (const node of graph.nodes) {
    const source = node.events.find(event => ['skill_start', 'skill_complete', 'skill_error'].includes(event.kind));
    const skill = source?.data?.skill ?? source?.title;
    const phase = Object.entries(PHASES).find(([, names]) => names.slice(1).includes(skill))?.[0]
      ?? (source ? `skill:${skill}` : null);
    const group = ownership.get(node.id);
    let stage = stages.at(-1);
    // Unscoped bookkeeping stays with its chronological stage, never with a guessed target.
    const targetId = group?.targetId ?? null;
    if (!stage || (phase && (phase !== stage.phase || (targetId && stage.targetId && targetId !== stage.targetId)))) {
      stage = { id: `story:${node.id}`, phase: phase ?? 'system', title: PHASES[phase ?? 'system']?.[0] ?? node.title,
        targetId, displayId: group?.displayId ?? null, nodes: [], events: [], models: [] };
      stages.push(stage);
    }
    if (!stage.targetId && targetId) { stage.targetId = targetId; stage.displayId = group.displayId; }
    stage.nodes.push(node);
    stage.events.push(...node.events);
    stage.models.push(...node.events.filter(event => event.kind === 'vision_model_call'));
  }
  // Initial run metadata precedes the first skill; fold it into the first actual stage.
  if (stages[0]?.phase === 'system' && stages.length > 1) {
    const first = stages.shift();
    stages[0].nodes.unshift(...first.nodes);
    stages[0].events.unshift(...first.events);
    stages[0].models.unshift(...first.models);
  }
  for (const stage of stages) {
    if (stage.phase === 'unpack') {
      const visual = stage.events.findLast(event => event.kind === 'unpack_visual_result')?.data;
      if (visual) {
        const titles = { PASS: '拆包视觉验收通过', FAIL: '拆包未完成', REOBSERVE: '拆包需要补观测',
          UNPACKED: '拆包视觉验收通过', NOT_UNPACKED: '拆包未完成', UNKNOWN: '拆包视觉证据不足' };
        stage.title = titles[visual.verdict] ?? stage.title;
      }
    }
    if (stage.phase === 'grasp') {
      const progress = graph.events.findLast(event => event.data?.task_progress)?.data.task_progress;
      const entities = new Map(memoryEntities(progress).map(item => [item.id, item]));
      const targetIds = [...new Set(stage.events.map(event => event.target_id ?? event.data?.target_id).filter(id => entities.get(id)?.kind === 'object'))];
      if (targetIds.length === 1) stage.title = `抓取 #${targetIds[0]} ${archiveEntityName(entities.get(targetIds[0]))}`;
    }
    const times = stage.events.map(event => event.t_s).filter(Number.isFinite);
    stage.startTime = times.length ? Math.min(...times) : null;
    stage.endTime = times.length ? Math.max(...times) : null;
    stage.duration = times.length ? stage.endTime - stage.startTime : null;
    stage.status = ['failed', 'warning', 'incomplete', 'cancelled'].find(status => stage.nodes.some(node => node.status === status))
      ?? (stage.nodes.some(node => node.status === 'complete') ? 'complete' : 'recorded');
  }
  return stages;
}

// The checkpoint records the database. Its invocation tells us how the evidence was obtained.
function observationSnapshotTitle(data, observation, measuredFrames) {
  if (data.evidence_source === 'head_depth_collision_update' || observation?.headDepth) return '头部深度 · 回位避障';
  if (observation?.cached) return '复用已有观测结果';
  if (!observation?.measured || !observation.frame) return SKILL_LABELS.observe_scene;
  const repeated = measuredFrames.has(observation.frame);
  measuredFrames.add(observation.frame);
  if (repeated) return '同帧重新测量';
  if (observation.scope === 'next_input') return '下一件定位 · 场景测量';
  return '场景测量';
}

export function objectsSnapshots(events = [], stages = []) {
  const snapshots = [];
  const recovery = new Set(stages.filter(row => row.kind === 'recovery').map(row => row.id));
  const observations = new Map();
  const measuredFrames = new Set();
  for (const event of events) {
    const data = event.data ?? {};
    const invocation = event.invocation_id;
    if (invocation && event.kind === 'skill_start' && event.title === 'observe_scene') {
      observations.set(invocation, {scope: data.arguments?.analysis_scope});
    }
    const observation = observations.get(invocation);
    if (observation) {
      if (['observation_acquired', 'observation_reused', 'observation_recorded'].includes(event.kind) && data.observation_id) {
        observation.frame = data.observation_id;
      }
      if (event.kind === 'observation_analysis_reused') observation.cached = true;
      if (event.kind === 'algorithm_complete' && event.title === 'observe') observation.measured = true;
      if (event.kind === 'return_geometry_scope' && data.source === 'head_depth_collision_update') observation.headDepth = true;
    }
    const source = data.temporal_memory ?? data.task_progress;
    if (!source?.entities || typeof source.entities !== 'object') continue;
    const checkpoint = event.kind === 'run_end' ? '任务结束' : data.checkpoint === 'observe_scene'
      ? observationSnapshotTitle(data, observation, measuredFrames)
      : SKILL_LABELS[data.checkpoint] ?? data.checkpoint ?? '时间记忆快照';
    const title = recovery.has(invocation) && event.kind !== 'run_end' ? checkpoint + '（恢复）' : checkpoint;
    snapshots.push({event, progress: source, provenance: 'snapshot', title});
  }
  return snapshots;
}

const QUESTION_NAMES = { task_route: '任务路由', placement: '放置效果', place_result: '放置结果', workpiece_still_held: '工件仍被夹持',
  description_instance: '初始描述绑定', physical_instance: '额外物体确认',
  object_held: '夹持检查', held_object_is_target: '持物目标身份',
  unpack_result: '处理产物核验', current_item_added: '本次投放结果' };

const VIEW_LABELS = {complete_top: '完整俯视', complete_oblique: '完整斜视', partial: '局部', uncertain: '不确定'};

function groupedBoxes(views, category) {
  return Object.entries(views).flatMap(([camera, view]) => {
    if (view == null) return [];
    const [quality, bbox] = Array.isArray(view) ? [null, view]
      : 'bbox' in view ? [view.visibility, view.bbox] : Object.entries(view)[0];
    return bbox ? [{camera, bbox, category: [category, VIEW_LABELS[quality]].filter(Boolean).join(' · ')}] : [];
  });
}

function currentCameraBoxes(output, request = {}) {
  if (!output || typeof output !== 'object' || Array.isArray(output)) return null;
  const parts = (request.input ?? []).flatMap(message => message.content ?? [])
    .filter(part => part.type === 'input_text').map(part => part.text);
  let categoryOrder = {};
  let categories = {};
  for (const text of parts) {
    try {
      const state = JSON.parse(text);
      categoryOrder = state?.category_order_per_camera ?? categoryOrder;
      categories = state?.categories ?? categories;
    }
    catch { /* Prose instructions carry no category ordering. */ }
  }
  function usesThousandths(schema) {
    return schema && typeof schema === 'object' && (schema.type === 'integer' && schema.maximum === 1000
      || Object.values(schema).some(usesThousandths));
  }
  const scale = usesThousandths(request.text?.format?.schema) || parts.some(text => /0\.\.1000 scale/i.test(text)) ? 1000 : 1;
  let detections = output.detections;
  if (Array.isArray(output.groups)) {
    detections = output.groups.flatMap(group => groupedBoxes(group.views, categories[group.category]?.phrase)
      .map(row => ({...row, group: group.group, history:group.history})));
  }
  if (!Array.isArray(detections)) {
    const views = Object.entries(output);
    if (views.length !== 3 || views.some(([camera]) => !['1','2','3'].includes(camera))) return null;
    detections = [];
    for (const [camera, labels] of views) {
      if (!labels || typeof labels !== 'object') return null;
      if (Array.isArray(labels) && (!Array.isArray(categoryOrder[camera]) || categoryOrder[camera].length !== labels.length)) return null;
      for (const [key, boxes] of Object.entries(labels)) {
        const category = Array.isArray(labels) ? categoryOrder[camera][key] : key;
        if (!Array.isArray(boxes)) return null;
        for (const bbox of boxes) detections.push({camera, category, bbox});
      }
    }
  }
  const valid = detections.every(row => row && ['1','2','3'].includes(row.camera) && typeof row.category === 'string'
    && Array.isArray(row.bbox) && row.bbox.length === 4 && row.bbox.every(n => Number.isFinite(n) && n >= 0 && n <= scale)
    && row.bbox[0] < row.bbox[2] && row.bbox[1] < row.bbox[3]);
  if (!valid) return null;
  return scale === 1 ? detections : detections.map(row => ({...row, rawBox: row.bbox, bbox: row.bbox.map(n => n / scale)}));
}

export function modelResult(archive) {
  const answers = Array.isArray(archive.response?.answers) ? archive.response.answers : [];
  const questions = archive.request?.questions ?? [];
  const result = { answers: answers.map(answer => {
    const question = questions.find(item => item.name === answer.name);
    const choice = question?.choices?.find(item => item.value === answer.choice);
    return { ...answer, check: archive.diagnostic_checks?.find(item => item.name === answer.name),
    choiceProbability: answer.probabilities?.find(item => item.value === answer.choice)?.probability,
    optionProbabilities: (question?.choices ?? []).map(option => ({...option,
      probability: answer.probabilities?.find(item => item.value === option.value)?.probability})),
    title: QUESTION_NAMES[answer.name] ?? (/^identity_/.test(answer.name)
      ? `分割提议 ${answer.name.slice(9)} · 身份判断` : answer.name),
    instructions: Array.isArray(question?.instructions)
      ? question.instructions.filter(part => part.type === 'input_text').map(part => part.text).join('\n')
      : question?.instructions ?? '完整问题未归档',
    choiceLabel: [answer.choice, choice?.description].filter(Boolean).join(' · ') };
  }), cameraBoxes: null, objects: archive.graph_proposal ?? null, missingSubjects: archive.missing_required_subjects ?? [] };
  if (['current_camera_boxes', 'locate_and_assign_instances'].includes(archive.purpose) && archive.endpoint?.endsWith('/responses')) {
    const text = (archive.response?.output ?? []).flatMap(message => message.content ?? [])
      .filter(part => part.type === 'output_text').map(part => part.text).join('');
    try {
      const answer = JSON.parse(text);
      const scene = answer.scene ?? answer;
      const output = scene.result ?? scene;
      const {source_empty: sourceEmpty, ...views} = output === 'EMPTY_CONFIRMED'
        ? {source_state: 'EMPTY_CONFIRMED', groups: []} : output;
      result.cameraBoxes = currentCameraBoxes(views, archive.request);
      if (typeof sourceEmpty === 'boolean') result.sourceEmpty = sourceEmpty;
      if (archive.purpose === 'locate_and_assign_instances') {
        result.objects = answer;
        result.scene = views;
      }
    }
    catch { /* A failed or incomplete call still has an audit record. */ }
    return result;
  }
  if (archive.endpoint?.endsWith('/responses') && !result.missingSubjects.length) {
    for (const message of archive.response?.output ?? []) {
      if (message.type !== 'message') continue;
      for (const part of message.content ?? []) {
        if (part.type !== 'output_text') continue;
        try {
          const output = JSON.parse(part.text);
          const proposal = output?.result ?? output;
          if (Array.isArray(proposal?.missing_required_subjects)) result.missingSubjects = proposal.missing_required_subjects;
          else if (proposal && typeof proposal === 'object') {
            result.objects ??= proposal;
          }
        } catch { /* Raw response remains available. */ }
      }
    }
  }
  // Use the same task-bound inventory as the proposal panel. The original response stays in the archive.
  const inventory = result.objects?.scene_inventory;
  if (archive.endpoint?.endsWith('/responses') && Array.isArray(inventory)) {
    const boxes = inventory.flatMap(item => item.views ? groupedBoxes(item.views, item.description) : !item.bbox ? [] : [{
      camera: String(item.camera_id), bbox: item.bbox,
      category: [item.proposal_id, item.description ?? item.scene_quote].filter(Boolean).join(' · '),
      quote: item.scene_quote,
    }]);
    if (boxes.length) result.cameraBoxes = currentCameraBoxes({detections: boxes}, inventory[0].views ? archive.request : undefined);
    else if (!inventory.length) result.cameraBoxes = [];
  }
  return result;
}

function dom(container) {
  return (tag, text = '', className = '') => {
    const item = container.ownerDocument.createElement(tag);
    item.textContent = text;
    item.className = className;
    return item;
  };
}

export function renderReplayStages(container, graph, onSelect) {
  const element = dom(container);
  container.replaceChildren();
  const stages = buildReplayStages(graph);
  const buttons = [];
  function activate(button, stage, event = null) {
    for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
    onSelect(stage, event);
  }
  for (const [index, stage] of stages.entries()) {
    const card = element('section', '', `workflow-stage status-${stage.status}`);
    const button = element('button', '', 'workflow-step');
    button.setAttribute('aria-pressed', 'false');
    button.dataset.stage = stage.id;
    button.append(element('span', String(index + 1).padStart(2, '0'), 'step-number'));
    const content = element('span', '', 'step-content');
    content.append(element('strong', stage.title), element('span', [
      stage.targetId ? `实体 ${stage.displayId ? `#${stage.displayId}` : stage.targetId}` : '共享步骤', STATUS_NAMES[stage.status],
      Number.isFinite(stage.duration) ? `${stage.duration.toFixed(1)} 秒` : '',
    ].filter(Boolean).join(' · '), 'muted'));
    button.append(content);
    button.addEventListener('click', () => activate(button, stage));
    buttons.push(button);
    card.append(button);
    if (stage.models.length) {
      const models = element('div', '', 'workflow-models');
      for (const event of stage.models) {
        const info = modelCallInfo(event);
        const call = element('button', '', `model-call ${info.type.toLowerCase()}`);
        call.setAttribute('aria-pressed', 'false');
        call.dataset.event = String(event.id);
        call.setAttribute('title', info.purpose);
        call.setAttribute('aria-label', `${info.type} · ${info.purpose}`);
        call.append(element('strong', info.type),
          element('span', `${info.failed ? '调用失败 · ' : ''}${Number.isFinite(info.elapsed) ? `${info.elapsed.toFixed(2)} 秒` : '耗时未归档'}`, 'muted'));
        call.addEventListener('click', () => activate(call, stage, event));
        buttons.push(call);
        models.append(call);
      }
      card.append(models);
    }
    container.append(card);
  }
  if (!stages.length) container.append(element('p', '本次实验未记录执行步骤。', 'muted'));
  return stages;
}
