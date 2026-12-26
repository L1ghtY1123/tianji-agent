import { modelResult, responseLink } from './replay-story.js';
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
  if (graph?.version === 2 && Array.isArray(graph.subgraphs) && [graph, ...graph.subgraphs].every(scope =>
      Array.isArray(scope?.nodes) && Array.isArray(scope.edges) && scope.edges.every(edge => edge.source))) {
    renderExecutableGraph(container, graph, executionEvents, skills, view.scopeId, view.templates);
    return;
  }
  container.append(element(container, 'p',
    '本次实验未保存当前格式的 Graph，请查看原始编排数据。', 'muted'));
}

export function modelDeclaration(archive) {
  const text = (archive?.response?.output ?? []).filter(item => item.type === 'message')
    .flatMap(item => item.content ?? []).filter(part => part.type === 'output_text').map(part => part.text).join('');
  let raw;
  try { raw = JSON.parse(text); } catch { return {}; }
  return raw?.result ?? raw ?? {};
}

// Read the actual response. graph_proposal may already include expanded nodes and edges.
export function appendModelGraph(container, graph, open = false) {
  if (!graph) return;
  const details = element(container, 'details');
  const label = graph.template ? '根模板 ' + graph.template
    : Array.isArray(graph.nodes) && Array.isArray(graph.edges)
      ? graph.nodes.length + ' 个主图节点 · ' + graph.edges.length + ' 组路由' : '原始数据';
  details.open = open;
  details.append(element(container, 'summary', 'Responses 原始 Graph · ' + label),
    element(container, 'pre', JSON.stringify(graph, null, 2), 'candidate-detail'));
  container.append(details);
}

function archivedTemplateDeclarations(raw, previous = {}) {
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
    const proposals = responses.filter(event => event.data.purpose === 'compile_task');
    const grounding = responses.find(event => event.data.purpose === 'initial_scene');
    const route = events.find(event => event.kind === 'task_route');
    const decision = events.find(event => event.kind === 'vision_model_call' && event.data.purpose === 'route_task');
    const sources = grounding ? accepted : [...(proposals.length ? proposals : rejected.slice(0, 1)), ...accepted];
    container.replaceChildren(element(container, 'p', sources.length ? '正在读取归档 Graph…' : '此实验尚未生成可执行的 Graph。', 'muted'));
    if (!sources.length) {
      for (const event of [decision, grounding].filter(Boolean))
        container.append(responseLink(container.ownerDocument, runId, event));
    }
    const versions = await Promise.all(sources.map(async (event, index) => {
      const proposed = !['skill_program', 'terminal_recovery_started'].includes(event.kind);
      const path = proposed ? event.data?.artifact ?? event.artifact : event.artifact;
      let graph;
      let bindings;
      let error;
      let original;
      let declaration = {};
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
        if (proposed) declaration = modelDeclaration(value);
        graph = proposed ? output?.policy_graph ?? output?.graph : value?.policy_graph ?? value?.graph ?? (value?.nodes ? value : null);
        bindings = proposed ? output?.task_bindings : value?.task_bindings;
        validationErrors ??= value?.validation_errors ?? value?.details?.validation_errors;
      } catch (failure) { error = failure.message; }
      const end = index + 1 < sources.length ? events.indexOf(sources[index + 1]) : events.length;
      const execution = proposed ? null : events.slice(events.indexOf(event), end);
      // Routing and the first triplet precede execution, and are not Graph nodes.
      if (event.kind === 'skill_program') {
        const initial = grounding ?? proposals.findLast(call => call.id < event.id);
        execution.unshift(...[decision, route, initial].filter(call => call && call.id < event.id));
      }
      if (execution && runEnd && end < events.length && !execution.includes(runEnd)) {
        // The final task outcome applies to all executed versions. Its active node belongs to the last version.
        execution.push({...runEnd, data: {...runEnd.data, active_policy_node: null}});
      }
      const result = validationErrors ? '编排校验失败' : event.data?.error ? '编排失败' : '编排已校验';
      return { event, path, graph, bindings, original, error, proposed, validationErrors, templates, declaration,
        execution,
        title: `${event.kind === 'terminal_recovery_started' ? '失败回位流程' : proposed ? result : 'Agent 执行'} · #${event.id}` };
    }));
    if (operation !== revision || !versions.length) return;
    // Execution graphs retain the declaration labels from their archived model
    // version. Never expand historical templates using today's library.
    let declarations = {};
    let authored;
    for (const version of versions) {
      if (version.proposed) {
        authored = version.declaration.graph;
        declarations = archivedTemplateDeclarations(version.declaration, declarations);
        version.templates = declarations;
      } else if (version.event.kind === 'skill_program') version.templates = declarations;
      if (version.proposed || version.event.kind === 'skill_program') version.authored = authored;
    }
    container.replaceChildren();
    const modelCalls = element(container, 'details', '', 'graph-model-calls');
    const initial = grounding ? '固化图首帧定位 1 次' : `在线编排 ${proposals.length} 次`;
    modelCalls.append(element(container, 'summary', `Responses · ${initial} · 执行期间 ${responses.length - proposals.length - Number(Boolean(grounding))} 次`));
    for (const call of responses) modelCalls.append(responseLink(container.ownerDocument, runId, call));
    const select = element(container, 'select', '', 'graph-version');
    select.setAttribute('aria-label', 'Graph 版本');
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
        validation.append(element(container, 'summary', 'Graph 校验错误'),
          element(container, 'pre', JSON.stringify(version.validationErrors, null, 2), 'candidate-detail'));
        content.append(validation);
      }
      appendModelGraph(content, version.authored, version.proposed);
      const tree = element(container, 'div', '', 'policy-tree');
      tree.dataset.runId = runId;
      content.prepend(tree);
      if (version.proposed && versions.some(item => item.event.kind === 'terminal_recovery_started'))
        content.prepend(element(container, 'p', '本次任务未执行这份编排。以下为归档的完整 Graph。失败回位流程可在版本列表单独查看。', 'graph-view-note'));
      renderPolicyGraph(tree, version.graph, version.execution, skills, {
        templates:version.templates, scopeId:selection().scope ?? (version.graph?.id === previousGraphId ? previousScope : null) ?? 'all'});
      if (version.original) {
        const raw = element(container, 'details');
        raw.append(element(container, 'summary', version.proposed ? '编译记录 JSON' : 'Agent 执行记录 · JSON'),
          element(container, 'pre', JSON.stringify(version.original, null, 2), 'candidate-detail'));
        content.append(raw);
      }
    }
    select.addEventListener('change', () => { explicitVersionSelection = true; onVersion(select.value); render(); });
    container.append(select, content, modelCalls);
    render();
  }
  function resize(mode) {
    if (displayedGraph?.version !== 2) return;
    for (const canvas of container.querySelectorAll('.graph-scope:not([hidden]) .policy-canvas'))
      fitGraphCanvas(canvas, mode === 'fit' ? 'fit' : scale);
  }
  return { show, clear, graph: () => displayedGraph, svg: () => executableGraphSvg(container),
    zoom(factor) {
      const canvas = container.querySelector('.graph-scope:not([hidden]) .policy-canvas');
      scale = Math.min(2, Math.max(.1, Number(canvas?.dataset.scale ?? 1) * factor)); resize();
    },
    fit() { resize('fit'); }, reset() { scale = 1; resize(); } };
}
