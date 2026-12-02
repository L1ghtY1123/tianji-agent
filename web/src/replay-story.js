import { buildObjectTimeline } from './execution-graph.js';
import { memoryEntities } from './task-ledger.js';
import { SKILL_LABELS } from './replay-labels.js';
import { archiveEntityName } from './replay-objects.js';

const PURPOSES = {
  description_instance: '初始描述绑定', physical_instance: '额外物体确认',
  object_held: '夹持检查', held_object_is_target: '持物目标身份',
  scene_identity_and_roles: '跨视角分组、原件和任务角色判定',
  locate_and_assign_instances: '当前框、实例身份与任务角色',
  current_camera_boxes: '当前三相机框选', compile_task: '理解任务并生成总编排', revise_graph: '根据新事件修订总编排',
  current_instance_correspondence: '跨相机掩码对应', instance_temporal: '跨时刻实例对应',
  instance_archive: '历史档案身份恢复', instance_novelty: '新实例确认',
  initialize_objects: '登记初始实例与任务图', associate_objects: '关联当前观测与时间记忆',
  associate_completed_objects: '核对已放置物体的身份',
  verify_release_result: '确认放置与松爪', verify_unpacking: '确认拆包产物',
  verify_right_bin_drop: '确认目的地投放',
  verify_bin_drop: '确认物体入盒', semantic_judgments: '核验任务条件', task_completion: '核验最终完成条件',
};
const STATUS_NAMES = { complete: '完成', failed: '失败', warning: '需关注', incomplete: '未记录结束', recorded: '已记录', cancelled: '已取消' };
const PHASES = {
  observe: ['观测与时间记忆', 'observe_scene', 'observe', 'bind_objects'],
  grasp: ['抓取物体', 'identify_target', 'identify_destination', 'choose_arm', 'build_scene', 'generate_grasps', 'evaluate_arms', 'plan_grasp', 'plan_grasp_and_place', 'execute_approach', 'execute_grasp', 'close_gripper', 'execute_lift', 'verify_grasp'],
  place: ['物体放置', 'plan_place', 'execute_place', 'verify_release', 'verify_placement', 'verify_place', 'observe_result'],
  unpack: ['VLA 拆包', 'prepare_unpack', 'vla_unpack', 'verify_unpack'],
  return: ['返回观测位姿', 'move_to_observe'],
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

export function modelCallInfo(event) {
  const data = event.data ?? event;
  const type = data.endpoint?.endsWith('/responses') ? 'Responses'
    : data.endpoint?.endsWith('/decisions') ? 'Decisions' : '模型调用';
  const questionName = (data.request?.questions ?? data.questions)?.[0]?.name;
  let purpose = PURPOSES[questionName] ?? PURPOSES[data.purpose] ?? data.purpose ?? '用途未归档';
  if (type === 'Decisions' && data.purpose === 'initialize_objects') purpose = '核对分割提议与实例记忆';
  if (type === 'Responses' && data.missing_required_subjects?.length) purpose = '首帧必需物体可见性';
  return { type, purpose, elapsed: data.elapsed_s,
    failed: Boolean(data.error) || (Number.isFinite(data.http_status) && data.http_status >= 400) };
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
      stage = { id: `story:${node.id}`, phase: phase ?? 'system', title: PHASES[phase ?? 'system']?.[0] ?? skill,
        targetId, displayId: group?.displayId ?? null, nodes: [], events: [], models: [] };
      stages.push(stage);
    }
    if (!stage.targetId && targetId) { stage.targetId = targetId; stage.displayId = group.displayId; }
    stage.nodes.push(node);
    stage.events.push(...node.events);
    stage.models.push(...node.events.filter(event => event.kind === 'visual_decisions_call'));
  }
  // Initial run metadata precedes the first skill; fold it into the first actual stage.
  if (stages[0]?.phase === 'system' && stages.length > 1) {
    const first = stages.shift();
    stages[0].nodes.unshift(...first.nodes);
    stages[0].events.unshift(...first.events);
    stages[0].models.unshift(...first.models);
  }
  for (const stage of stages) {
    if (stage.phase === 'unpack' && stage.nodes.some(node => node.events.some(event => event.title === 'vla_unpack'))) stage.title = 'VLA 拆包（仿真）';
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

// Read committed memory snapshots and the entity fields archived by earlier runs.
export function objectsSnapshots(events = []) {
  const snapshots = [];
  for (const event of events) {
    const source = event.data?.temporal_memory ?? event.data?.task_progress;
    if (!source?.entities || typeof source.entities !== 'object') continue;
    snapshots.push({event, progress: source, provenance: 'snapshot',
      title: event.kind === 'run_end' ? '任务结束' : SKILL_LABELS[event.data?.checkpoint] ?? event.data?.checkpoint ?? '时间记忆快照'});
  }
  return snapshots;
}

const QUESTION_NAMES = { place_result: '放置结果', workpiece_still_held: '工件仍被夹持',
  description_instance: '初始描述绑定', physical_instance: '额外物体确认',
  object_held: '夹持检查', held_object_is_target: '持物目标身份',
  unpack_result: '处理产物核验', current_item_added: '本次投放结果' };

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
    detections = output.groups.flatMap(group => Object.entries(group.views)
      .filter(([, bbox]) => bbox !== null)
      .map(([camera, bbox]) => ({camera, category: categories[group.category]?.phrase, bbox, group: group.group})));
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
      const {source_empty: sourceEmpty, ...views} = JSON.parse(text);
      result.cameraBoxes = currentCameraBoxes(views, archive.request);
      if (typeof sourceEmpty === 'boolean') result.sourceEmpty = sourceEmpty;
      if (archive.purpose === 'locate_and_assign_instances') {
        result.objects = views;
        if (['HAS_MATCH', 'EMPTY_CONFIRMED'].includes(views.source_state)) result.sourceEmpty = views.source_state === 'EMPTY_CONFIRMED';
      }
    }
    catch { /* A failed or incomplete call still has an audit record. */ }
    return result;
  }
  let returnedInventory;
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
            returnedInventory = proposal.scene_inventory;
            result.objects ??= proposal;
          }
        } catch { /* Raw response remains available. */ }
      }
    }
  }
  const inventory = returnedInventory ?? result.objects?.scene_inventory;
  if (archive.endpoint?.endsWith('/responses') && Array.isArray(inventory)) {
    const boxes = inventory.filter(item => item?.bbox != null).map(item => ({
      camera: String(item.camera_id), bbox: item.bbox,
      category: [item.proposal_id, item.description ?? item.scene_quote].filter(Boolean).join(' · '),
    }));
    if (boxes.length) result.cameraBoxes = currentCameraBoxes({detections: boxes});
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
