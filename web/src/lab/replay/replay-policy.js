import { modelResult } from './replay-story.js';
import { renderTaskBindings } from '../../task/task-ledger.js';
import { renderExecutableGraph, executableGraphSvg, fitGraphCanvas } from '../graph/replay-graph.js';

function element(container, tag, text = '', className = '') {
  const node = container.ownerDocument.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

// Display the archived control structure. Never infer a plan from executed skills.
export function renderPolicyGraph(container, graph, executionEvents = null, skills = {}, view = {}) {
  container.replaceChildren();
  if (graph?.version === 2 && Array.isArray(graph.nodes) && Array.isArray(graph.edges)) {
    renderExecutableGraph(container, graph, executionEvents, skills, view.scopeId, {}, view.templates);
    return;
  }
  container.append(element(container, 'p',
    '未归档当前任务图格式；请查看原始编排数据。', 'muted'));
}

export function archivedTemplateDeclarations(archive, previous = {}) {
  const text = (archive?.response?.output ?? []).filter(item => item.type === 'message')
    .flatMap(item => item.content ?? []).filter(part => part.type === 'output_text').map(part => part.text).join('');
  let raw;
  try { raw = JSON.parse(text); } catch { return {}; }
  raw = raw.result ?? raw;
  const templates = raw.root !== undefined || raw.remove_subgraph_ids !== undefined ? {...previous} : {};
  for (const id of raw.remove_subgraph_ids ?? []) delete templates[id];
  for (const scope of raw.graph?.subgraphs ?? raw.subgraphs ?? []) {
    if (scope.template) templates[scope.id] = {template:scope.template, arguments:scope.arguments};
    else delete templates[scope.id];
  }
  return templates;
}

export function preferredPolicyVersion(versions) {
  return versions.findLast(version => version.event.kind === 'skill_program' && version.graph)
    ?? versions.findLast(version => version.proposed && version.graph && !version.error && !version.validationErrors)
    ?? versions.findLast(version => version.proposed && version.graph)
    ?? versions.at(-1);
}

export function createReplayPolicy(container, { request, fileUrl, selection = () => ({}), onVersion = () => {} }) {
  let revision = 0;
  let currentRun = null;
  let selectedId = null;
  let explicitVersionSelection = false;
  const cache = new Map();
  let displayedGraph = null;
  let scale = 1;
  function clear() {
    revision += 1;
    currentRun = selectedId = null;
    explicitVersionSelection = false;
    cache.clear();
    displayedGraph = null;
    container.replaceChildren();
  }
  async function show(runId, events) {
    if (currentRun !== runId) clear();
    currentRun = runId;
    const restored = selection();
    if (restored.version) { selectedId = restored.version; explicitVersionSelection = true; }
    const previousGraphId = displayedGraph?.id;
    const visibleScopes = [...container.querySelectorAll('.graph-scope:not([hidden])')];
    const previousScope = visibleScopes.length > 1 ? 'all' : visibleScopes[0]?.dataset.scopeId;
    const operation = ++revision;
    const runEnd = events.findLast(event => event.kind === 'run_end');
    const accepted = events.filter(event => ['skill_program', 'terminal_recovery_started'].includes(event.kind));
    let skills = {};
    const catalogEvent = events.find(event => event.kind === 'skill_catalog');
    if (catalogEvent) {
      try {
        let catalog = catalogEvent.data;
        if (catalogEvent.artifact) {
          const url = fileUrl(runId, catalogEvent.artifact);
          if (!cache.has(url)) cache.set(url, request(url).catch(failure => { cache.delete(url); throw failure; }));
          catalog = await cache.get(url);
        }
        skills = catalog?.skills ?? {};
      } catch { /* Keep graph accessible if an old contract artifact is unavailable. */ }
    }
    const rejected = events.filter(event => ['skill_error', 'algorithm_error'].includes(event.kind)
      && event.data?.details?.rejected_proposal);
    const responses = events.filter(event => event.kind === 'vision_model_call'
      && event.data?.endpoint?.endsWith('/responses'));
    const evidenceLabels = {current_camera_boxes: '三相机框选', scene_identity_and_roles: '实例或初始数量核验',
      locate_and_assign_instances: '当前实例、任务角色及空间证据', update_object_memory: '物体记忆更新',
      evaluate_graph_condition: '当前分支条件', verify_task_visual_conditions: '额外视觉验收', propose_object_poses: '物体放置位姿', verify_placement_conditions: '放置与附加视觉条件', verify_unpack_input: '放置与拆包输入核验', verify_placement_location: '放置位置验收', verify_unpacking: '加工结果核验', unpack_return_hands: '回位前夹爪状态'};
    const evidenceCalls = responses.filter(event => Object.hasOwn(evidenceLabels, event.data.purpose));
    const proposals = responses.filter(event => event.data.purpose === 'compile_task');
    const sources = [...(proposals.length ? proposals : rejected.slice(0, 1)), ...accepted];
    container.replaceChildren(element(container, 'p', sources.length ? '正在读取归档编排…' : '此实验尚未归档 Responses 编排。', 'muted'));
    const versions = await Promise.all(sources.map(async (event, index) => {
      const proposed = !['skill_program', 'terminal_recovery_started'].includes(event.kind);
      const path = proposed ? event.data?.artifact ?? event.artifact : event.artifact;
      let graph;
      let bindings;
      let error;
      let original;
      let templateArchive;
      let templates = {};
      let validationErrors = event.data?.validation_errors;
      try {
        let value = event.data;
        if (path) {
          const url = fileUrl(runId, path);
          if (!cache.has(url)) cache.set(url, request(url).catch(failure => { cache.delete(url); throw failure; }));
          value = await cache.get(url);
        }
        let output = proposed ? value?.details?.rejected_proposal ?? modelResult(value).objects : null;
        if (proposed && !output && event.data?.request_hash) {
          const failure = rejected.find(row => row.data.details.request_hash === event.data.request_hash);
          if (failure) {
            let details = failure.data.details;
            if (failure.artifact) {
              const url = fileUrl(runId, failure.artifact);
              if (!cache.has(url)) cache.set(url, request(url).catch(error => { cache.delete(url); throw error; }));
              details = (await cache.get(url)).details;
            }
            output = details?.rejected_proposal;
          }
        }
        original = proposed ? output : value;
        templateArchive = value;
        templates = archivedTemplateDeclarations(value);
        graph = proposed ? output?.policy_graph ?? output?.graph : value?.policy_graph ?? value?.graph ?? (value?.nodes ? value : null);
        bindings = proposed ? output?.task_bindings : value?.task_bindings;
        validationErrors ??= value?.validation_errors ?? value?.details?.validation_errors;
      } catch (failure) { error = failure.message; }
      const end = index + 1 < sources.length ? events.indexOf(sources[index + 1]) : events.length;
      const execution = proposed ? null : events.slice(events.indexOf(event), end);
      if (execution && runEnd && end < events.length && !execution.includes(runEnd)) {
        // The final task outcome applies to all executed versions. Its active node belongs to the last version.
        execution.push({...runEnd, data: {...runEnd.data, active_policy_node: null}});
      }
      const result = validationErrors ? '校验未通过' : event.data?.error ? '编排失败' : '已校验编排';
      return { event, path, graph, bindings, original, error, proposed, validationErrors, templates, templateArchive,
        execution,
        title: `${event.kind === 'terminal_recovery_started' ? '失败回位流程' : proposed ? `开局 Responses · ${result}` : '任务图'} · 事件 #${event.id}` };
    }));
    if (operation !== revision || !versions.length) return;
    // Execution graphs retain the declaration labels from their archived model
    // version. Never expand historical templates using today's library.
    let declarations = {};
    for (const version of versions) {
      if (version.proposed) {
        declarations = archivedTemplateDeclarations(version.templateArchive, declarations);
        version.templates = declarations;
      } else if (version.event.kind === 'skill_program') version.templates = declarations;
    }
    container.replaceChildren();
    const executionStart = events.findIndex(event => event.kind === 'policy_node_started');
    const start = executionStart < 0 ? '' : ` · 首个执行节点在事件 #${events[executionStart].id}`;
    container.append(element(container, 'p',
      `开局编排 ${proposals.length} 次 · 独立视觉取证 ${evidenceCalls.length} 次${start}`, 'graph-view-note'));
    for (const call of evidenceCalls) {
      const params = new URLSearchParams({view: 'observations', run: runId,
        observation: call.data.observation_id ?? `request-${call.id}`, call: String(call.id)});
      const link = element(container, 'a', `查看 Responses ${evidenceLabels[call.data.purpose]} · 事件 #${call.id}`);
      link.href = '#replay?' + params;
      container.append(link);
    }
    const select = element(container, 'select');
    select.setAttribute('aria-label', '任务图版本');
    for (const version of versions) {
      const option = element(container, 'option', version.title);
      option.value = String(version.event.id);
      select.append(option);
    }
    if (!explicitVersionSelection || !versions.some(version => String(version.event.id) === selectedId)) {
      selectedId = String(preferredPolicyVersion(versions).event.id);
    }
    select.value = selectedId;
    const content = element(container, 'div');
    function render() {
      selectedId = select.value;
      const version = versions.find(item => String(item.event.id) === selectedId);
      content.replaceChildren();
      displayedGraph = version.graph;
      if (version.bindings) {
        const details = element(container, 'details');
        details.append(element(container, 'summary', '实例引用与任务要求'));
        renderTaskBindings(details, version.bindings); content.append(details);
      }
      if (version.error) content.append(element(container, 'p', `编排读取失败：${version.error}`, 'inline-warning'));
      if (version.validationErrors) {
        const validation = element(container, 'details');
        validation.append(element(container, 'summary', '图校验错误'),
          element(container, 'pre', JSON.stringify(version.validationErrors, null, 2), 'candidate-detail'));
        content.append(validation);
      }
      const tree = element(container, 'div', '', 'policy-tree');
      content.append(tree);
      if (version.proposed && versions.some(item => item.event.kind === 'terminal_recovery_started'))
        content.prepend(element(container, 'p', '任务未进入这份编排的执行；以下保留归档的完整任务图。失败回位流程可在版本列表单独查看。', 'graph-view-note'));
      renderPolicyGraph(tree, version.graph, version.execution, skills, {
        templates:version.templates, scopeId:selection().scope ?? (version.graph?.id === previousGraphId ? previousScope : undefined)});
      if (version.original) {
        const raw = element(container, 'details');
        raw.append(element(container, 'summary', '原始编排 JSON'),
          element(container, 'pre', JSON.stringify(version.original, null, 2), 'candidate-detail'));
        content.append(raw);
      }
    }
    select.addEventListener('change', () => { explicitVersionSelection = true; onVersion(select.value); render(); });
    container.append(select, content);
    render();
  }
  function resize(mode) {
    if (displayedGraph?.version !== 2) return;
    for (const canvas of container.querySelectorAll('.graph-scope:not([hidden]) .policy-canvas'))
      fitGraphCanvas(canvas, mode === 'fit' ? null : scale);
  }
  return { show, clear, graph: () => displayedGraph, svg: () => executableGraphSvg(container),
    zoom(factor) {
      const canvas = container.querySelector('.graph-scope:not([hidden]) .policy-canvas');
      scale = Math.min(2, Math.max(.1, Number(canvas?.dataset.scale ?? 1) * factor)); resize();
    },
    fit() { resize('fit'); }, reset() { scale = 1; resize(); } };
}
