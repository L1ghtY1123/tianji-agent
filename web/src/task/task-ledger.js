const STATUS_NAMES = { active: '已登记，可继续跟踪', lost:'已记录跟踪中断', deferred:'暂缓执行', observed: '已观测', selected: '已选择', consumed: '已消耗', removed: '已移除', completed: '已完成' };
const PLACEMENT_NAMES = { visually_confirmed: '视觉确认', unmeasured: '未测量落点', execution_assumed: '由到位释放及空爪回执确认', direct_success: '直接确认成功', inferred_success: '推测成功', failure: '失败', unknown: '证据不足' };

export function isTaskLedger(progress) {
  return Boolean(progress && Array.isArray(progress.selected_input_ids) && progress.transformations
    && typeof progress.transformations === 'object');
}

export function memoryTransformations(progress) {
  const records = progress?.transformations ?? {};
  return Array.isArray(records) ? records : Object.values(records);
}

export function memoryEntities(progress) {
  const catalog = progress?.entities ?? progress?.all_entities ?? progress?.objects ?? [];
  return (Array.isArray(catalog) ? catalog : Object.values(catalog))
    .filter(entity => entity.source !== 'configured_demo_region');
}

export function renderTaskObjects(container, progress, bindings = null) {
  const element = (tag, text = '') => {
    const node = container.ownerDocument.createElement(tag);
    node.textContent = text;
    return node;
  };
  const section = (title, rows, folded = false) => {
    const node = element(folded ? 'details' : 'section');
    node.className = 'process-objects-section';
    node.append(element(folded ? 'summary' : 'h3', `${title}（${rows.length}）`));
    const list = element('ul');
    for (const text of rows) list.append(element('li', text));
    node.append(list);
    container.append(node);
  };
  const retired = new Set(progress.retired_entity_ids ?? []);
  const objects = new Map((progress.objects ?? []).map(item => [item.id, item]));
  const entities = memoryEntities(progress);
  section('已登记的物体', entities.map(entity => {
    const task = objects.get(entity.id) ?? {};
    const item = {...task, ...entity};
    let text = `${item.id ? `ID ${item.id} ` : ''}${item.description ?? item.name ?? item.kind ?? '实体'}`
      + ` · 档案 ${STATUS_NAMES[entity.status] ?? entity.status ?? '未记录'}`;
    if (entity.visibility === 'visible') text += ' · 本次观测已确认此 ID';
    if (entity.visibility === 'unseen') text += ' · 本次观测未确认此 ID';
    if (task.status && task.status !== entity.status) text += ` · 任务进度 ${STATUS_NAMES[task.status] ?? task.status}`;
    if (item.current_region) text += ` · 上次登记的区域 ${item.current_region}`;
    const verdict = task.placement_review ?? item.visual_release?.placement_observation;
    const placement = item.transfers?.at(-1)?.placement_outcome ?? item.surface_release?.placement_outcome
      ?? item.container_entry?.placement_outcome ?? item.visual_release?.assessment?.placement_outcome
      ?? item.destination_visual_evidence?.placement_outcome;
    if (item.transfers?.at(-1)?.verification_basis === 'demo_opening') text += ' · A 点到位张爪，落点未观测';
    else if (verdict) text += ' · 放置' + ({yes:'已确认', no:'未达成', unknown:'待核验'}[verdict.status] ?? verdict.status)
      + ' · ' + (verdict.source === 'openai_decisions' ? 'Decisions' : 'Responses');
    else if (item.transport_status === 'released') text += ' · 已开爪，放置待核验';
    else if (placement) text += ` · 交付依据 ${PLACEMENT_NAMES[placement] ?? placement}`;
    if (retired.has(item.id)) text += ' · 已退役';
    if (item.processing_history?.length) text += ` · 处理记录 ${item.processing_history.join(' → ')}`;
    for (const transfer of item.transfers ?? []) {
      text += ` · 转移至 ${transfer.destination_id ?? transfer.region_id ?? '区域未记录'}`;
      if (transfer.arm) text += ` / ${transfer.arm}臂`;
    }
    return text;
  }));
  section('输入与产物关联', memoryTransformations(progress).map(item =>
    `${item.input_entity_id} → ${item.output_entity_id} · 技能 ${item.skill} · 记录 ${item.id}`));
  const tasks = { ...(bindings?.object_tasks ?? {}), ...(progress.object_tasks ?? {}) };
  if (Object.keys(tasks).length) section('每件物体的任务要求', Object.entries(tasks).map(([id, task]) =>
    `输入 ID ${id} · 来源 ${task.source_ref ?? '未指定'} · 最终目的地 ${task.destination_ref ?? '未指定'}`
    + ` · 处理 ${task.processing?.join(' → ') || '直接搬运'}`
    + ` · 完成条件 ${task.completion_conditions?.join('；') || '未记录'}`));
  if (progress.initial_entities) {
    section('初始实体档案', memoryEntities({ entities: progress.initial_entities }).map(item =>
      `${item.description ?? item.name ?? item.kind ?? '实体'} · ID ${item.id}`));
  }
  if (bindings) renderTaskBindings(container, bindings);
}

export function renderTaskBindings(container, bindings) {
  const document = container.ownerDocument;
  const details = document.createElement('details');
  const title = document.createElement('summary');
  title.textContent = '任务引用与本次已选输入';
  const content = document.createElement('pre');
  content.className = 'candidate-detail';
  content.textContent = JSON.stringify(bindings, null, 2);
  details.append(title, content);
  container.append(details);
}
