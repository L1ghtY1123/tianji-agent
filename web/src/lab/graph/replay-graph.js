import { SUCCESS_STATUSES } from '../../shared/failure-report.js';
import { failureSourceLabel } from '../../shared/api.js';
import { scopeName, skillName, templateId } from '../../task/action-names.js';
import { archivedEntityLabels, displayEntityName, factSummary, sourceLabel, stationLabel } from '../replay/replay-labels.js';
import { responseLink } from '../replay/replay-story.js';
import { graphEvidence, scopeVisits, policyView, statusLabel, statusColor, recoveryEpisodes, runtimeRecoveryEpisodes } from './replay-graph-evidence.js';
import { layoutGraph } from './replay-graph-layout.js';
import { graphPanels, graphLayers, projectLayer } from './replay-graph-views.js';
import { recoveryName, recoveryReason, recoveryResult, recoveryView } from '../replay/replay-recovery.js';

const outcomeLabel = value => ({success: '成功', failure: '失败', unknown: '缺证',
  empty: '无余件', yes: '成立', no: '不成立'})[value] ?? value;
export function fitGraphCanvas(canvas, scale = null) {
  const svg = canvas.querySelector('svg');
  if (!svg || !canvas.clientWidth) return;
  const [, , width, height] = svg.getAttribute('viewBox').split(' ').map(Number);
  const fit = Math.min(1.25, canvas.clientWidth / width);
  const factor = scale === 'fit' ? fit : scale ?? Math.max(.74, fit);
  svg.setAttribute('width', width * factor); svg.setAttribute('height', height * factor);
  canvas.dataset.scale = String(factor);
  canvas.scrollTop = canvas.scrollLeft = 0;
}

function shortLabel(text, limit) {
  let result = '', units = 0;
  for (const char of String(text ?? '')) {
    units += char.charCodeAt(0) > 255 ? 2 : 1;
    if (units > limit) return result.slice(0, -1) + '…';
    result += char;
  }
  return result;
}

const nodeTypes = {skill: 'Skill', subgraph: 'Subgraph', router: 'Router', end: '终点', checkpoint: '回执'};
function visitSeconds(visit) {
  if (!Number.isFinite(visit.start) || !Number.isFinite(visit.end) || visit.end < visit.start) return '—';
  const elapsed = visit.end - visit.start;
  return elapsed < 0.01 ? '<0.01' : elapsed.toFixed(2);
}

export function renderExecutableGraph(container, graph, events = null, skills = {}, selectedScope = graph.id, templates = {}) {
  container.replaceChildren();
  const document = container.ownerDocument;
  const html = (tag, text = '', className = '') => {
    const result = document.createElement(tag); result.textContent = text; result.className = className; return result;
  };
  const svgElement = (tag, attributes = {}, text = '') => {
    const result = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) result.setAttribute(key, String(value));
    result.textContent = text; return result;
  };
  const evidence = graphEvidence(events, graph);
  const names = archivedEntityLabels(events ?? []);
  const scopes = [graph, ...graph.subgraphs];
  const templateFor = scope => templateId(scope.template_id ?? templates[scope.id]?.template);
  const scopeTitles = new Map(scopes.map(scope => [scope.id, scopeName(scope, templateFor(scope))]));
  if (evidence.route?.choice === graph.id) scopeTitles.set(graph.id, evidence.route.name);
  const panels = graphPanels(graph, scopeTitles);
  const layers = graphLayers(graph, evidence, panels);
  const panelsByLayer = new Map();
  function changeLayers(pick, direction = 0) {
    const affected = new Set();
    for (const layer of layers) {
      const index = pick(layer);
      if (index < 0 || index === layer.index) continue;
      layer.index = index;
      for (const update of panelsByLayer.get(layer)) affected.add(update);
    }
    for (const update of affected) update(direction);
  }
  // Select by event interval. A sibling Subgraph can run later in the same
  // pass, and two different nodes can call the same Subgraph.
  function selectInterval(start, end, direction) {
    const overlaps = page => page.startEventId <= end && start <= page.endEventId;
    const loop = layers.find(layer => layer.kind === 'loop' && layer.pages.some(overlaps));
    const round = loop?.pages.find(overlaps);
    changeLayers(layer => {
      const index = layer.pages.findIndex(overlaps);
      if (index >= 0 || !round || layer.kind === 'loop') return index;
      return layer.pages.findIndex(page => page.startEventId >= round.startEventId && page.startEventId <= round.endEventId);
    }, direction);
  }
  function selectVisit(visit) {
    selectInterval(visit.eventId, visit.endEventId ?? visit.eventId, 0);
  }
  function turn(layer, step) {
    const page = layer.pages[(layer.index + step + layer.pages.length) % layer.pages.length];
    selectInterval(page.startEventId, page.endEventId, step);
  }
  function openChild(id, visit) {
    // Drilling into the incoming path must not turn the parent back a page.
    if (visit) changeLayers(layer => layer.kind === 'call' ? layer.pages.findIndex(page =>
      page.startEventId >= visit.eventId && page.startEventId <= (visit.endEventId ?? visit.eventId)) : -1);
    showScope(id);
    container.querySelector('.graph-overview').scrollIntoView({block: 'nearest'});
  }
  const labels = new Map();
  const definitionsById = new Map(scopes.map(scope => [scope.id, scope]));
  function numberScope(scope) {
    if (!scope || labels.has(scope.id)) return;
    labels.set(scope.id, scope === graph ? 'Graph' : 'Subgraph ' + labels.size);
    for (const node of scope.nodes) {
      if (node.type === 'subgraph') numberScope(definitionsById.get(node.subgraph_id));
    }
  }
  for (const scope of scopes) numberScope(scope);
  const scopeOrder = [...labels.keys()];
  panels.sort((a, b) => scopeOrder.indexOf(a.scopeId) - scopeOrder.indexOf(b.scopeId));
  const caption = panel => (panel.category === 'recovery' ? '恢复 · ' : '') + labels.get(panel.scopeId)
    + ' · ' + scopeTitles.get(panel.scopeId);
  function actionName(node, scope) {
    if (node.type === 'skill') return skillName(node.skill, {arguments: node.arguments, template_id: templateFor(scope)});
    if (node.type === 'subgraph') return scopeTitles.get(node.subgraph_id) ?? node.subgraph_id;
    if (node.type === 'router') return node.rule === 'observation_pose' ? '在观测位？' : node.choices?.length ? '选择分支' : '视觉判断';
    if (node.status === 'success') return scope === graph ? '完成' : '返回';
    return node.status === 'failure' ? '失败' : '缺证';
  }
  const runtime = runtimeRecoveryEpisodes(events, evidence, graph.id);
  const forVisits = visits => runtime.filter(item => !item.nested && visits.includes(item.caller));
  const scopeSelect = html('select');
  scopeSelect.setAttribute('aria-label', '选择 Graph 层级');
  function showScope(id) {
    selectedScope = id;
    container.dispatchEvent(new CustomEvent('replay-scope', {bubbles:true, detail:id}));
    for (const section of container.querySelectorAll('.graph-scope')) section.hidden = id !== 'all' && section.dataset.scopeId !== id;
    scopeSelect.value = id;
    const diagrams = [...container.querySelectorAll('.graph-scope:not([hidden]) .policy-canvas > svg')];
    const width = Math.max(890, ...diagrams.map(svg => Number(svg.dataset.contentWidth)));
    for (const svg of diagrams) {
      svg.viewBox.baseVal.width = width;
      const canvas = svg.parentElement;
      requestAnimationFrame(() => fitGraphCanvas(canvas));
    }
  }
  function openRecovery(id) {
    showScope(id);
    [...container.querySelectorAll('.graph-scope')].find(section => section.dataset.scopeId === id)
      ?.scrollIntoView({block: 'start'});
  }
  if (selectedScope !== 'all' && ![...panels, ...runtime].some(panel => panel.id === selectedScope)) selectedScope = graph.id;
  const final = evidence.runEnd;
  const navigation = html('div', '', 'graph-overview');
  const addOption = (id, title) => {
    const option = html('option', title);
    option.value = id;
    scopeSelect.append(option);
  };
  addOption('all', '全部层级');
  for (const panel of panels) addOption(panel.id, caption(panel));
  for (const item of runtime) addOption(item.id, recoveryName(item.entry.data.kind) + ' ' + item.number);
  scopeSelect.addEventListener('change', () => showScope(scopeSelect.value));
  if (panels.length + runtime.length > 1) navigation.append(scopeSelect);
  const legend = svgElement('svg', {class: 'graph-key', width: 508, height: 26, viewBox: '0 0 508 26',
    'aria-label': '节点类型与转移路径', 'font-size': 15, fill: 'var(--secondary,#c7d7e7)'});
  const keys = [[nodeTypes.skill, 'var(--link,#75baff)', 1], [nodeTypes.subgraph, 'var(--purple,#b79afc)', 68], ['判断', 'var(--graph-condition,#7ededc)', 178],
    ['已走', 'var(--mint,#58d6a9)', 245], ['失败', 'var(--danger,#ff808c)', 312], ['缺证', 'var(--warning,#ffc575)', 379], ['未走', 'var(--muted,#92a6bc)', 446]];
  for (const [i, [name, color, x]] of keys.entries()) {
    const key = svgElement('g', {transform: `translate(${x} 0)`});
    const symbol = {stroke: color, 'stroke-width': 2, fill: color, 'fill-opacity': .15};
    if (i < 2) key.append(svgElement('rect', {...symbol, x: 1, y: 8, width: 16, height: 10, rx: 2}));
    else if (i === 2) key.append(svgElement('path', {...symbol, d: 'M0 13 L9 6 L18 13 L9 20 Z'}));
    else key.append(svgElement('path', {...symbol, d: 'M0 13 H20', 'stroke-width': 3,
      'stroke-dasharray': name === '未走' ? '5 3' : 'none'}));
    key.append(svgElement('text', {x: 25, y: 18}, name));
    legend.append(key);
  }
  navigation.append(legend);
  const summary = html('details', '', 'graph-summary');
  const result = final ? (SUCCESS_STATUSES.has(final.status) ? '任务成功' : '任务未完成') : events?.length ? '执行记录' : '编排预览';
  summary.append(html('summary', result + (runtime.length ? ' · 恢复 ' + runtime.length + ' 次' : '')));
  const count = field => scopes.reduce((sum, scope) => sum + scope[field].length, 0);
  summary.append(html('p', `${count('nodes')} 个节点 · ${count('edges')} 条边 · ${graph.subgraphs.length} 个 Subgraph`));
  if (final?.error) summary.append(html('p', [failureSourceLabel(final.failure_source), final.error].filter(Boolean).join(' · ')));
  const recoveries = recoveryEpisodes(graph, evidence, panels);
  const recoverySummary = html('section', '', 'graph-recovery-summary');
  if (recoveries.length) recoverySummary.append(html('h3', `图内失败分支 · ${recoveries.length} 次`));
  const definitions = new Map(scopes.flatMap(scope => scope.nodes.map(node => [`${scope.id}:${node.id}`, node])));
  function visitButton(visit, prefix = '') {
    const node = definitions.get(`${visit.scopeId}:${visit.nodeId}`);
    const panel = node && panels.find(item => item.scopeId === visit.scopeId && item.nodes.some(value => value.id === visit.nodeId));
    const label = node ? actionName(node, definitionsById.get(visit.scopeId)) : `归档事件 #${visit.eventId}`;
    const button = html('button', prefix + label, 'graph-visit-node');
    button.disabled = !panel;
    button.title = `第 ${visit.order} 次节点调用 · ${statusLabel(visit.status)}`;
    button.addEventListener('click', () => {
      if (!panel) return;
      selectVisit(visit);
      showScope(panel.id);
      const section = container.querySelector('.graph-scope:not([hidden])');
      section?.scrollIntoView({block: 'start', behavior: 'smooth'});
      const target = [...(section?.querySelectorAll('[data-node-id]') ?? [])].find(item => item.dataset.nodeId === visit.nodeId);
      target?.focus({preventScroll: true});
      target?.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    });
    return button;
  }
  for (const [number, episode] of recoveries.entries()) {
    const card = html('article', '', 'graph-recovery-card');
    card.setAttribute('data-recovery-number', String(number + 1));
    const object = episode.trigger.targetId ?? episode.trigger.inputId;
    card.append(html('strong', `恢复 ${number + 1}${object ? ` · 物体 ${object}` : ''} · ${episode.status === 'returned' ? '已返回主线' : episode.status === 'stopped' ? '未返回主线，已停止' : '恢复中'}`));
    card.append(visitButton(episode.trigger, '触发：'));
    if (episode.trigger.reason) card.append(html('p', episode.trigger.reason, 'graph-recovery-reason'));
    const steps = html('div', '', 'graph-recovery-steps');
    for (const visit of episode.steps) {
      const node = definitions.get(`${visit.scopeId}:${visit.nodeId}`);
      if (node.type === 'end') continue;
      const step = html('div');
      step.append(html('span', '→', 'graph-recovery-arrow'), visitButton(visit,
        node.type === 'subgraph' ? '进入 Subgraph · ' : node.type === 'router' ? '选择分支 · ' : ''));
      if (node.type === 'router' && visit.edge) step.append(html('small', `选择${outcomeLabel(visit.edge.on)}`));
      steps.append(step);
    }
    card.append(steps);
    if (episode.returnVisit) card.append(visitButton(episode.returnVisit, '返回后：'));
    if (episode.returnVisit?.status === 'failure') card.append(html('p', '恢复路径已执行并返回；返回后的节点失败。', 'graph-recovery-reason'));
    recoverySummary.append(card);
  }
  if (recoveries.length) summary.append(recoverySummary);
  navigation.append(summary);
  container.append(navigation);

  function createPanel(id, title, count) {
    const section = html('section', '', 'graph-scope');
    section.dataset.scopeId = id;
    const heading = html('div', '', 'graph-heading');
    const records = html('details', '', 'graph-records');
    records.append(html('summary', `节点记录 · ${count}`));
    heading.append(html('h3', title), records);
    const selection = html('details', '', 'graph-node-inspector');
    selection.setAttribute('aria-live', 'polite');
    selection.hidden = true;
    const selectionTitle = html('summary', '节点详情'), information = html('div');
    selection.append(selectionTitle, information);
    section.append(heading);
    return {section, heading, records, selection, selectionTitle, information};
  }

  const runId = container.dataset.runId;
  const responses = id => evidence.responses.get(id) ?? [];
  function appendRequests(row, invocationId, end, original = false) {
    for (const {call, reused} of responses(invocationId)) {
      const prefix = original ? '原请求' : call.t_s > end ? '异步 Responses' : 'Responses';
      row.append(' · ', responseLink(document, runId, call, {prefix, reused}));
    }
  }

  function nodeNotes(node, visit) {
    const notes = [], {step} = node;
    if (node.history && node.type === 'subgraph') notes.push({text: labels.get(node.subgraph_id)});
    if (visit && ['skill', 'subgraph'].includes(node.type)) {
      const time = visitSeconds(visit);
      if (time !== '—') notes.push({text: time + ' 秒'});
    } else if (Number.isFinite(step?.end?.data.duration_s)) {
      notes.push({text: step.end.data.duration_s.toFixed(2) + ' 秒'});
    }
    const invocation = visit?.invocationId ?? step?.event.invocation_id;
    const measurement = evidence.measurements.get(invocation);
    if (measurement) notes.push({text: measurement});
    for (const {call, reused} of responses(invocation)) {
      const source = {verify_placement: '复用验放', verify_unpack: '复用验拆包'}[call.data.model_call?.skill] ?? '复用结果';
      const label = reused ? source : node.event?.kind === 'recovery_enter' ? '原请求' : 'Responses';
      notes.push({text: label + ' #' + call.id, color: reused ? 'var(--secondary,#c1cfe1)' : 'var(--mint,#82ece2)'});
    }
    if (visit) {
      if (visit.station) notes.push({text: {REMOVED: 'A 位已清空', PRESENT: 'A 位被占用', UNKNOWN: 'A 位缺证'}[visit.station.state]});
      if (forVisits([visit]).length) notes.push({text: '含恢复', color: 'var(--warning,#ffc575)'});
      if (['failure', 'unknown', 'interrupted', 'running'].includes(visit.status))
        notes.push({text: statusLabel(visit.status), color: statusColor(visit.status)});
    } else if (node.note) notes.push({text: node.note});
    return notes;
  }

  function flowLayout(view) {
    for (const node of view.nodes) {
      const visits = node.history?.length ? node.history : [node.visit];
      node.noteCount = Math.max(...visits.map(visit => nodeNotes(node, visit).length));
    }
    return layoutGraph(view);
  }

  function drawStack(svg, layer, frame) {
    const {x, y, width, height, depth} = frame;
    const count = layer.pages.length, loop = layer.kind === 'loop';
    const stack = svgElement('g', {'data-stack': layer.kind, role: 'group', style: 'cursor:pointer'});
    const face = svgElement('g', {class: 'graph-sheet'});
    const accent = loop ? 'var(--mint,#6edbc7)' : 'var(--purple,#bca6ff)';
    const edge = loop ? '#428c89' : '#7965ae';
    for (let i = count - 1; i > 0; i--) {
      const offset = i * depth / (count - 1);
      stack.append(svgElement('rect', {x: x + offset, y: y + offset, width, height, rx: 11,
        fill: loop ? 'var(--selected,#173540)' : 'var(--purple-bg,#282641)', stroke: edge, 'stroke-width': 1.4, 'data-sheet-back': i}));
    }
    face.append(svgElement('rect', {x, y, width, height, rx: 11, fill: 'var(--raised,#132639)', stroke: edge, 'stroke-width': 1.5}));
    const label = svgElement('text', {x: x + width - 82, y: y + 26, fill: accent, 'font-size': 15,
      'font-weight': 600, 'text-anchor': 'end', 'aria-live': 'polite'});
    stack.append(face, label);
    for (const step of [-1, 1]) {
      const name = loop ? (step < 0 ? '上一轮' : '下一轮') : (step < 0 ? '上一次调用' : '下一次调用');
      const button = svgElement('g', {role: 'button', tabindex: 0, 'aria-label': name, 'data-turn': step,
        transform: `translate(${x + width - (step < 0 ? 56 : 22)} ${y + 21})`});
      button.append(svgElement('title', {}, name),
        svgElement('rect', {x: -14, y: -14, width: 28, height: 28, rx: 6, stroke: edge, fill: 'var(--raised,#102032)'}),
        svgElement('path', {d: 'M-2 -5 L3 0 L-2 5', transform: 'scale(' + step + ' 1)', fill: 'none',
          stroke: accent, 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'}));
      stack.append(button);
    }
    stack.addEventListener('click', event => {
      if (event.target.closest('[data-node-id],.graph-edge')) return;
      turn(layer, Number(event.target.closest('[data-turn]')?.dataset.turn ?? 1));
    });
    stack.addEventListener('keydown', event => {
      const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1
        : ['Enter', ' '].includes(event.key) && Number(event.target.closest('[data-turn]')?.dataset.turn);
      if (step) { event.preventDefault(); turn(layer, step); }
    });
    svg.append(stack);
    function showPage(direction) {
      const page = layer.index + 1;
      if (stack.dataset.page === String(page)) return;
      stack.dataset.page = page;
      label.textContent = (loop ? '循环 ' : '调用 ') + page + ' / ' + count;
      stack.setAttribute('aria-label', label.textContent);
      if (!direction || stack.closest('[hidden]') || document.defaultView.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      // The outgoing sheet is visual only. The live nodes and keyboard focus stay in place.
      const previous = face.cloneNode(true);
      previous.setAttribute('aria-hidden', 'true');
      previous.setAttribute('pointer-events', 'none');
      previous.querySelectorAll('[tabindex]').forEach(item => item.removeAttribute('tabindex'));
      face.after(previous);
      const back = 'translate(10px, 10px) scale(.985)', raised = 'translate(-8px, -14px) scale(1.04)';
      const timing = {duration: 340, easing: 'cubic-bezier(.2,.7,.25,1)'};
      previous.animate([{opacity: 1}, {opacity: 0, transform: direction > 0 ? raised : back}], timing)
        .onfinish = () => previous.remove();
      face.animate([{opacity: .35, transform: direction > 0 ? back : raised}, {opacity: 1, transform: 'none'}], timing);
    }
    return {face, showPage};
  }

  function drawFlow({ui, index, view, layout, byId, nodeName, choose}) {
    const {section, selection} = ui;
    const {positions, width, height, routes} = layout;
    const scroll = html('div', '', 'policy-canvas');
    const svg = svgElement('svg', {viewBox: `0 0 ${width} ${height}`, 'data-content-width': width, width, height,
      role: 'group', 'aria-label': ui.heading.querySelector('h3').textContent});
    let pinnedNode = null;
    function focusEdges(id) {
      svg.classList.toggle('has-edge-focus', Boolean(id));
      for (const group of svg.querySelectorAll('.graph-edge')) {
        const related = group.dataset.source === id || group.dataset.target === id;
        group.classList.toggle('edge-focused', related);
      }
    }
    const defs = svgElement('defs');
    svg.append(defs);
    const arrows = new Map();
    const arrow = color => {
      if (!arrows.has(color)) {
        const id = 'edge-' + index + '-' + arrows.size;
        const marker = svgElement('marker', {id, markerWidth: 9, markerHeight: 9, refX: 8, refY: 4.5,
          orient: 'auto', markerUnits: 'userSpaceOnUse'});
        marker.append(svgElement('path', {d: 'M0 0 L9 4.5 L0 9 Z', fill: color}));
        defs.append(marker);
        arrows.set(color, 'url(#' + id + ')');
      }
      return arrows.get(color);
    };
    const stacks = new Map(), updates = [];
    for (const [layer, frame] of layout.frames) stacks.set(layer, drawStack(svg, layer, frame));
    function surface(id, target = id) {
      for (const [layer, {face}] of stacks) if (layer.ids.has(id) && layer.ids.has(target)) return face;
      return svg;
    }

    const connections = html('div', '', 'graph-boundaries');
    // Keep the path selected on this sheet above shared exits.
    for (const edge of view.edges) {
      const route = routes.get(edge.id), target = byId.get(edge.target);
      if (!target) continue;
      const condition = outcomeLabel(edge.on);
      if (!route) {
        const jump = html('button', `${nodeName(byId.get(edge.source))} · ${condition} → ${nodeName(target)}`, 'graph-visit-node');
        jump.addEventListener('click', () => choose(target));
        connections.append(jump);
        continue;
      }
      const outcome = route.exit ? target.status : edge.on;
      const group = svgElement('g', {class: 'graph-edge', 'data-source': edge.source, 'data-target': edge.target});
      const line = svgElement('path', {d: route.d, fill: 'none', 'stroke-linejoin': 'round'});
      const path = nodeName(byId.get(edge.source)) + ' → ' + nodeName(target);
      if (edge.authoredId != null) line.dataset.edgeId = edge.authoredId;
      line.append(svgElement('title', {}, edge.authoredId == null ? path + ' · 实际顺序'
        : `${path} · ${condition} · 累计通过 ${edge.traversals} 次 · 上限 ${edge.max_traversals} 次`));
      group.append(line);
      if (edge.on && !route.exit && edge.on !== 'success') {
        const label = ({yes: '是', no: '否', empty: route.long ? '无余件' : '空'})[edge.on] ?? shortLabel(condition, 8);
        group.append(svgElement('text', {x: route.x, y: route.y, 'font-size': 14, 'text-anchor': 'middle',
          'paint-order': 'stroke', stroke: 'var(--graph-bg,#101d2b)', 'stroke-width': 4}, label));
      }
      const plane = surface(edge.source, edge.target);
      plane.append(group);
      updates.push(() => {
        const used = edge.used ?? edge.traversals > 0;
        const color = outcome === 'failure' ? (used ? 'var(--danger,#ff808c)' : '#945465')
          : outcome === 'unknown' ? (used ? 'var(--warning,#ffd07b)' : '#92744d') : (used ? 'var(--mint,#58d6a9)' : '#73899e');
        group.setAttribute('display', edge.hidden ? 'none' : 'inline');
        group.setAttribute('fill', used ? color : 'var(--muted,#b2c4d6)');
        line.setAttribute('stroke', color);
        line.setAttribute('stroke-width', used ? 2.8 : 1.3);
        line.setAttribute('stroke-dasharray', used ? 'none' : '5 5');
        line.setAttribute('marker-end', arrow(color));
        line.dataset.traversals = edge.used == null ? edge.traversals : Number(used);
        if (used) plane.insertBefore(group, plane.querySelector(':scope > [data-node-id]'));
      });
    }
    function paintNode(node, group) {
      const p = positions.get(node.id);
      const {x: left, y: top, height} = p;
      const {visit} = node;
      const notes = nodeNotes(node, visit);
      const status = node.history ? visit?.status ?? 'pending' : node.status;
      const active = !node.history || visit?.eventId != null;
      const end = node.type === 'end', check = node.type === 'router' || node.type === 'checkpoint';
      const success = node.status === 'success' || node.status === 'empty';
      const [accent, background] = end
        ? success ? ['var(--mint,#5addaa)','var(--selected,#113932)'] : node.status === 'failure' ? ['var(--danger,#ff8691)','var(--danger-bg,#402531)'] : ['var(--warning,#ffc575)','var(--warning-bg,#3a3024)']
        : node.type === 'subgraph' ? ['var(--purple,#b79afc)','var(--purple-bg,#30284d)'] : check ? ['var(--graph-condition,#7ededc)','var(--selected,#173939)'] : ['var(--link,#75baff)','var(--link-bg,#162f4c)'];
      const failed = ['failure', 'unknown', 'interrupted'].includes(status);
      const border = failed ? statusColor(status) : accent;
      group.dataset.nodeStatus = status;
      if (visit?.eventId != null) group.dataset.visitId = visit.eventId;
      else delete group.dataset.visitId;
      const detail = [nodeName(node), nodeTypes[node.type], node.skill,
        !active && node.history.length ? '其他层已执行' : statusLabel(status),
        node.event && '事件 #' + node.event.id, ...notes.map(note => note.text)].filter(Boolean).join(' · ');
      group.setAttribute('aria-label', detail);
      group.replaceChildren(svgElement('title', {}, detail));
      const x = left + p.width / 2, y = top + height / 2;
      const fill = failed && !end ? (status === 'failure' ? 'var(--danger-bg,#39262f)' : 'var(--warning-bg,#3a3024)') : background;
      const shape = {fill: active ? fill : 'var(--inset,#142232)',
        stroke: border, 'stroke-width': failed ? 3 : 1.8, 'stroke-opacity': active || !events ? 1 : .6,
        'stroke-dasharray': active || !events ? 'none' : '5 3'};
      const bottom = top + height;
      group.append(check
        ? svgElement('polygon', {...shape, points: `${left},${y} ${x},${top - 3} ${left + p.width},${y} ${x},${bottom + 3}`})
        : svgElement('rect', {...shape, x: left, y: top, width: p.width, height: bottom - top, rx: end ? height / 2 : 8}));
      const text = (value, baseline, size, fill, weight = 500) => {
        const label = svgElement('text', {x, y: baseline, 'text-anchor': 'middle', 'font-size': size, 'font-weight': weight, fill}, value);
        group.append(label);
      };
      const ink = active || !events ? 'var(--ink,#f2f8ff)' : 'var(--muted,#b0c1d1)';
      const name = nodeName(node);
      if (end) {
        const prefix = success ? (active ? '✓ ' : '') : node.status === 'failure' ? '× ' : '? ';
        text(prefix + name, y + 6, name.length > 3 ? 15 : 17, accent, 600);
      } else if (check) {
        const label = node.rule === 'observation_pose' ? '在位？' : name;
        text(label, y + 5, label.length > 3 ? 15 : 16, ink, 600);
      } else {
        const baseline = y + 5 - 9 * notes.length;
        text(shortLabel(name, 12), baseline, name.length > 5 ? 16 : 18, ink, 600);
        for (const [i, note] of notes.entries())
          text(note.text, baseline + (i + 1) * 18, 13, note.color ?? (failed ? border : accent));
      }
    }
    for (const node of view.nodes) {
      const child = node.child ?? definitionsById.get(node.subgraph_id);
      const group = svgElement('g', {tabindex: 0, role: 'button', style: 'cursor:pointer',
        'data-node-id': node.id, 'data-node-number': positions.get(node.id).number});
      if (node.event) group.dataset.recoveryEvent = node.id;
      updates.push(() => paintNode(node, group));
      group.addEventListener('pointerenter', () => focusEdges(node.id));
      group.addEventListener('pointerleave', () => focusEdges(pinnedNode));
      group.addEventListener('focus', () => focusEdges(node.id));
      group.addEventListener('blur', () => focusEdges(pinnedNode));
      const activate = () => {
        if (!node.visit && node.history?.length) selectVisit(node.history.at(-1));
        const visit = node.visit;
        if (child) { openChild(child.id, visit); return; }
        pinnedNode = node.id;
        focusEdges(node.id);
        choose(byId.get(node.id), view.layers?.length ? visit : null);
        selection.scrollTop = 0;
        selection.scrollIntoView({block: 'nearest'});
      };
      group.addEventListener('click', event => { event.stopPropagation(); activate(); });
      group.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); activate();}
      });
      surface(node.id).append(group);
    }
    function refresh(direction) {
      for (const stack of stacks.values()) stack.showPage(direction);
      if (stacks.size) projectLayer(view);
      for (const update of updates) update();
      selection.hidden = true;
      selection.open = false;
      pinnedNode = null;
      focusEdges(null);
    }
    for (const layer of stacks.keys()) {
      if (!panelsByLayer.has(layer)) panelsByLayer.set(layer, []);
      panelsByLayer.get(layer).push(refresh);
    }
    refresh(0);
    if (connections.childElementCount) section.append(connections);
    scroll.append(svg); section.append(scroll);
    let drag = null;
    scroll.addEventListener('pointerdown', event => {
      if (event.button !== 0 || event.target.closest('[data-node-id],[data-turn]')) return;
      pinnedNode = null; focusEdges(null);
      drag = {x: event.clientX, y: event.clientY, left: scroll.scrollLeft, top: scroll.scrollTop};
    });
    scroll.addEventListener('pointermove', event => {
      if (!drag || !event.buttons) return;
      // Leave a click on a sheet intact until the gesture becomes a pan.
      const dx = drag.x - event.clientX, dy = drag.y - event.clientY;
      if (!scroll.hasPointerCapture(event.pointerId)) {
        if (Math.hypot(dx, dy) < 4) return;
        scroll.setPointerCapture(event.pointerId);
      }
      scroll.scrollLeft = drag.left + dx;
      scroll.scrollTop = drag.top + dy;
    });
    scroll.addEventListener('pointerup', () => { drag = null; });
    scroll.addEventListener('pointercancel', () => { drag = null; });
    section.append(selection);
    container.append(section);
  }

  for (const [index, panel] of panels.entries()) {
    const scope = definitionsById.get(panel.scopeId);
    const nodeName = node => actionName(node, scope);
    const fullView = policyView(scope, evidence);
    const ids = new Set(panel.nodes.map(node => node.id));
    const view = {...fullView, entry: panel.entry, entries: panel.entries, category: panel.category,
      layers: layers.filter(layer => layer.scopeId === scope.id),
      nodes: fullView.nodes.filter(node => ids.has(node.id)),
      edges: fullView.edges.filter(edge => ids.has(edge.source)).map(edge => ({...edge,
        normal: edge.normal || panel.category !== 'recovery' && !['failure', 'unknown'].includes(edge.on)}))};
    const layout = flowLayout(view);
    const {positions} = layout;
    const visits = scopeVisits(evidence, scope.id).filter(visit => ids.has(visit.nodeId));
    const byId = new Map(scope.nodes.map(node => [node.id, node]));
    const ui = createPanel(panel.id, caption(panel), visits.length);
    const {heading, records, selection, selectionTitle, information} = ui;
    if (panel.id === graph.id) {
      for (const [call, prefix] of [[evidence.decision, 'Decisions'], [evidence.initial, 'Responses']]) {
        if (!call) continue;
        const link = responseLink(document, runId, call, {prefix});
        link.className = 'graph-compile';
        records.before(link);
      }
    }
    if (templateFor(scope)) {
      const detail = html('details');
      detail.append(html('summary', '固定 Subgraph 与输入'), html('p', templateFor(scope)));
      if (templates[scope.id]) detail.append(html('pre', JSON.stringify(templates[scope.id].arguments, null, 2)));
      records.append(detail);
    }
    if (scope.input_id) {
      const owner = html('details', '', 'graph-owner');
      owner.append(html('summary', '物体任务与技术标识'), html('p',
        `来源 ${displayEntityName(scope.task?.source_ref, names, '未指定')} → 目的地 ${displayEntityName(scope.task?.destination_ref, names, '未指定')} · 处理 ${scope.task?.processing?.join('、') || '搬运'} · 永久编号 ${scope.input_id}`)); records.append(owner);
    }

    function navigateToNode(node) {
      const destination = panels.find(item => item.scopeId === scope.id && item.nodes.some(value => value.id === node.id));
      if (!destination) return;
      showScope(destination.id);
      const element = [...container.querySelectorAll('.graph-scope:not([hidden]) [data-node-id]')].find(item => item.dataset.nodeId === node.id);
      element?.scrollIntoView({block: 'center', behavior: 'smooth'}); element?.focus({preventScroll: true});
    }
    function choose(node, selectedVisit = null) {
      if (!positions.has(node.id)) { navigateToNode(node); return; }
      selection.hidden = false; selection.open = true; information.replaceChildren();
      const history = view.nodes.find(item => item.id === node.id)?.history ?? [];
      const shown = selectedVisit ? [selectedVisit] : history;
      selectionTitle.textContent = `节点 ${positions.get(node.id).number} · ${nodeName(node)}`;
      const counts = ['failure', 'unknown'].map(status => history.filter(visit => visit.status === status).length);
      information.append(html('p', [nodeTypes[node.type], node.skill, '累计调用 ' + history.length + ' 次',
        !selectedVisit && history.length && '最近一次' + statusLabel(history.at(-1).status),
        counts[0] && '累计失败 ' + counts[0] + ' 次', counts[1] && '累计缺证 ' + counts[1] + ' 次'].filter(Boolean).join(' · ')));
      for (const visit of shown) {
        const time = visitSeconds(visit);
        const row = html('p', '第 ' + (history.indexOf(visit) + 1) + ' 次 · ' + statusLabel(visit.status)
          + (time === '—' ? '' : ' · 节点 ' + time + ' 秒') + (forVisits([visit]).length ? '（含恢复）' : ''));
        appendRequests(row, visit.invocationId, visit.end);
        const source = sourceLabel(visit.census);
        const station = stationLabel(visit.station?.id, visit.station);
        if (source) row.append(' · ', source);
        if (station) row.append(' · ', station);
        information.append(row);
      }
      if (scope === graph && graph.recovery_routes && ['skill', 'subgraph'].includes(node.type)) {
        const allowed = graph.recovery_routes.filter(route => route.sources.includes(node.id));
        information.append(html('p', '允许的恢复 · ' + (allowed.map(route => recoveryName(route.kind)).join('、') || '无')));
      }
      for (const recovery of forVisits(shown)) {
        const attempt = history.indexOf(recovery.caller) + 1;
        const result = recoveryResult(recovery);
        const button = html('button', ['第 ' + attempt + ' 次调用', recoveryName(recovery.entry.data.kind) + ' ' + recovery.number,
          recoveryReason(recovery), result && '恢复后' + result].filter(Boolean).join(' · '), 'graph-visit-node');
        button.addEventListener('click', () => openRecovery(recovery.id));
        const link = html('p');
        link.append(button);
        for (const step of recovery.steps) {
          if (step.type === 'skill') appendRequests(link, step.event.invocation_id, step.end?.t_s);
        }
        information.append(link);
      }
      const latest = shown.at(-1);
      if (latest?.completion && node.type !== 'skill') {
        const proof = html('details');
        proof.append(html('summary', '完成依据'), html('pre', JSON.stringify(latest.completion, null, 2)));
        information.append(proof);
      }
      if (latest?.edge) {
        const target = byId.get(latest.edge.target);
        information.append(html('p', `${selectedVisit ? '本次' : '最近一次'}去向　${outcomeLabel(latest.edge.on)} → ${target ? nodeName(target) : latest.edge.target}`));
      }
      if (node.type === 'subgraph') {
        const open = html('button', `进入：${scopeTitles.get(node.subgraph_id) ?? node.subgraph_id}`, 'button');
        open.addEventListener('click', () => openChild(node.subgraph_id, latest));
        information.append(open);
      }
      if (node.type === 'router') information.append(html('p', node.rule === 'observation_pose'
        ? '核对本次动作后的双臂关节和双爪开度反馈' : `判断问题：${node.condition}`));
      const contract = skills[node.skill];
      if (contract?.preconditions) {
        const started = latest?.invocationId && events.find(event => event.kind === 'skill_start'
          && event.invocation_id === latest.invocationId);
        const done = started && events.find(event => ['skill_complete', 'skill_error'].includes(event.kind)
          && event.invocation_id === started.invocation_id && event.title === node.skill);
        information.append(html('p', '前置条件　' + factSummary(contract.preconditions, started?.data.preconditions)),
          html('p', '预期效果　' + factSummary(started?.data.expected_effects ?? contract.expected_effects, done?.data.expected_effects, started?.data.verify_by ?? contract.verify_by)));
        const detail = html('details');
        const trigger = started?.data.trigger;
        const end = {returned: '程序已返回', not_started: '前置检查未通过', cancelled: '执行取消',
          timeout: '执行超时', exception: '执行异常'}[done?.data.termination];
        if (trigger && end) {
          const origin = trigger.source === 'recovery' ? recoveryName(trigger.kind) : 'Graph';
          const stage = forVisits([latest]).length ? '恢复前的 Skill' : '触发来源';
          information.append(html('p', `${stage} · ${origin} · ${end}`));
        }
        detail.append(html('summary', 'Skill 契约'), html('p', contract.call_when));
        const facts = done?.data.provided_facts;
        if (facts && done.data.status === 'success') {
          detail.append(html('p', '成功返回　' + factSummary(contract.outputs)));
          const bindings = Object.entries(contract.result_bindings ?? {}).map(([name, key]) => name + ' ← ' + key);
          if (bindings.length) detail.append(html('p', 'Graph 变量　' + bindings.join('、')));
        }
        if (facts && Object.keys(facts).length) {
          detail.append(html('p', '本次图状态　' + factSummary(Object.keys(facts), facts)));
        }
        detail.append(html('pre', JSON.stringify(contract, null, 2), 'candidate-detail'));
        information.append(detail);
      } else if (contract) {
        for (const [label, value] of [['用途', contract.capability ?? contract.description], ['输入', contract.inputs], ['输出', contract.outputs]]) {
          information.append(html('p', label + '　' + (Array.isArray(value) ? value.join(', ') : value ?? '未归档')));
        }
      } else if (node.type === 'skill') information.append(html('p', '本次实验未归档 Skill 契约。'));
      const edges = scope.edges.filter(edge => edge.target === node.id || edge.source === node.id);
      information.append(html('p', `关联路径 · ${edges.length} 条`));
      const list = html('ul', '', 'graph-edge-list');
      for (const edge of edges) {
        const count = fullView.edges.find(item => item.authoredId === edge.id)?.traversals ?? 0;
        list.append(html('li', `${nodeName(byId.get(edge.source))} → ${nodeName(byId.get(edge.target))} · ${outcomeLabel(edge.on)} · ${count ? `累计通过 ${count} 次` : '未走过'} · 上限 ${edge.max_traversals} 次`));
      }
      information.append(list);
      const raw = html('details'); raw.append(html('summary', '原始节点参数与每次执行证据'), html('pre', JSON.stringify({ node, edges, visits: history }, null, 2), 'candidate-detail')); information.append(raw);
    }

    drawFlow({ui, index, view, layout, byId, nodeName, choose});
    const trace = html('details', '', 'graph-execution');
    trace.append(html('summary', `实际执行顺序 · 调用 ${visits.length} 次`));
    const table = html('table', '', 'graph-visit-table'); const header = html('tr');
    for (const label of ['次序 / 开始时刻', '执行动作', '单次用时（秒）', '物体编号', '结果', '实际下一步']) header.append(html('th', label));
    const head = html('thead'); head.append(header); const body = html('tbody'); table.append(head, body);
    for (const visit of visits) {
      const node = byId.get(visit.nodeId); const row = html('tr'); row.setAttribute('data-visit-order', String(visit.order));
      row.append(html('td', `#${visit.order} · ${Number(visit.start ?? 0).toFixed(2)} 秒`));
      const cell = html('td'); const button = html('button', node ? nodeName(node) : visit.nodeId, 'graph-visit-node');
      button.addEventListener('click', () => { if (node) { selectVisit(visit); choose(node, visit); selection.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } }); cell.append(button); row.append(cell);
      row.append(html('td', visitSeconds(visit)), html('td', visit.targetId ?? visit.inputId ?? '未绑定'));
      const result = html('td', statusLabel(visit.status)); result.style.color = statusColor(visit.status);
      if (visit.reason || visit.outcome) { const detail = html('details'); detail.append(html('summary', '来源 / 原因'), html('p', visit.reason ?? '')); if (visit.outcome) detail.append(html('pre', JSON.stringify(visit.outcome, null, 2))); result.append(detail); }
      row.append(result, html('td', visit.edge ? `${outcomeLabel(visit.edge.on)} → ${byId.has(visit.edge.target) ? nodeName(byId.get(visit.edge.target)) : visit.edge.target}` : visit.status === 'running' ? '等待结果' : node?.type === 'end' ? '结束 / 返回调用方' : '未记录转移')); body.append(row);
    }
    const tableScroll = html('div', '', 'graph-table-scroll'); tableScroll.append(table); trace.append(tableScroll); records.append(trace);
    const complete = html('details', '', 'graph-complete');
    complete.append(html('summary', `完整 Graph · ${scope.nodes.length} 个节点 · ${scope.edges.length} 条路径`));
    const picker = html('select'); picker.setAttribute('aria-label', caption(panel) + '完整节点列表'); picker.append(html('option', '选择节点…'));
    for (const [order, node] of scope.nodes.entries()) {
      const option = html('option', `${order + 1} · ${nodeName(node)}`); option.value = node.id; picker.append(option);
    }
    picker.addEventListener('change', () => { if (byId.has(picker.value)) choose(byId.get(picker.value)); });
    complete.append(picker); records.append(complete);
  }

  for (const item of runtime) {
    const {entry, exit, caller, next} = item;
    const view = recoveryView(item, runtime, Boolean(final));
    const layout = flowLayout(view);
    const byId = new Map(view.nodes.map(node => [node.id, node]));
    const elapsed = exit?.t_s - entry.t_s;
    const duration = Number.isFinite(elapsed) && elapsed >= 0 ? elapsed.toFixed(2) + ' 秒' : '';
    const reason = recoveryReason(item);
    const title = [recoveryName(entry.data.kind) + ' ' + item.number, duration, reason].filter(Boolean).join(' · ');
    const ui = createPanel(item.id, title, view.nodes.length);
    const {records, selection, selectionTitle, information} = ui;
    const stamp = event => '事件 #' + event.id + (Number.isFinite(event.t_s) ? ' · ' + event.t_s.toFixed(2) + ' 秒' : '');
    const parent = runtime.find(episode => episode.id === item.parentId);
    const reference = html('div', '', 'actions');
    if (parent) {
      const button = html('button', '上级恢复 ' + parent.number, 'graph-visit-node');
      button.addEventListener('click', () => openRecovery(parent.id));
      reference.append(button);
    }
    if (caller) reference.append(visitButton(caller, '触发节点 · '));
    if (next) reference.append(visitButton(next, '后续节点 · '));
    records.append(reference);
    function choose(node) {
      const {event, step} = node;
      selection.hidden = false; selection.open = true;
      selectionTitle.textContent = [`节点 ${layout.positions.get(node.id).number}`, node.title, node.skill,
        stamp(step?.event ?? event)].filter(Boolean).join(' · ');
      information.replaceChildren();
      if (event === entry && reason) information.append(html('p', reason));
      if (event === exit && next) information.append(visitButton(next, '查看后续节点 · '));
      if (node.type === 'checkpoint') information.append(html('p', event.title));
      if (step?.end) {
        const row = html('p', [statusLabel(node.status), '结束于 ' + stamp(step.end),
          Number.isFinite(step.end.data.duration_s) && 'Skill 用时 ' + step.end.data.duration_s.toFixed(2) + ' 秒'].filter(Boolean).join(' · '));
        information.append(row);
      }
      if (event === entry && step) information.append(html('p', '进入恢复 · ' + stamp(entry)));
      if (responses(step?.event.invocation_id).length) {
        const row = html('p', '感知与验收');
        appendRequests(row, step.event.invocation_id, step.end?.t_s, event === entry);
        information.append(row);
      }
      if (step?.reused) information.append(html('p', '复用已有观测 · ' + stamp(step.reused)));
      for (const capture of step?.captures ?? []) information.append(html('p', '重新采集三路图像 · ' + stamp(capture)));
      const source = sourceLabel(step?.census?.data);
      const target = entry.data.target_id;
      const station = stationLabel(target, step?.stationReview?.[target]);
      if (source) information.append(html('p', source + ' · ' + stamp(step.census)));
      if (station) information.append(html('p', station));
      if (event === entry && caller) {
        const back = html('p'); back.append(visitButton(caller, '查看触发节点 · ')); information.append(back);
      }
      const raw = html('details');
      raw.append(html('summary', '原始事件与执行证据'),
        html('pre', JSON.stringify({event, step}, null, 2), 'candidate-detail'));
      information.append(raw);
    }
    const log = html('ol', '', 'graph-edge-list');
    for (const node of view.nodes) {
      const row = html('li');
      const link = html('button', [node.title, statusLabel(node.status), stamp(node.event)].join(' · '), 'graph-visit-node');
      link.addEventListener('click', () => {
        if (node.child) { openRecovery(node.child.id); return; }
        choose(node);
        selection.scrollIntoView({block: 'nearest'});
      });
      row.append(link);
      log.append(row);
    }
    records.append(log);
    drawFlow({ui, index: panels.length + item.number, view, layout, byId, nodeName: node => node.title, choose});
  }
  showScope(selectedScope);
}

// SVG/PNG exports the selected presentation view, including its boundary connectors.
export function executableGraphSvg(container) {
  const svgs = [...container.querySelectorAll('.graph-scope:not([hidden]) .policy-canvas > svg')];
  if (!svgs.length) throw new Error('当前实验没有可导出的 Graph');
  const document = container.ownerDocument;
  const root = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); root.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const sizes = svgs.map(svg => svg.getAttribute('viewBox').split(' ').map(Number));
  const width = Math.max(...sizes.map(size => size[2])); const height = sizes.reduce((sum, size) => sum + size[3] + 58, 46);
  root.setAttribute('font-family', 'Segoe UI, Microsoft YaHei, sans-serif');
  root.setAttribute('width', width); root.setAttribute('height', height); root.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const background = document.createElementNS(root.namespaceURI, 'rect');
  for (const [key, value] of Object.entries({ width: '100%', height: '100%', fill: '#101d2b' })) background.setAttribute(key, value); root.append(background);
  function label(text, y, color = '#ecf5ff') {
    const item = document.createElementNS(root.namespaceURI, 'text');
    for (const [key, value] of Object.entries({ x: 16, y, fill: color, 'font-size': 18, 'font-weight': 600 })) item.setAttribute(key, value);
    item.textContent = text; root.append(item);
  }
  const legend = container.querySelector('.graph-key').cloneNode(true);
  legend.setAttribute('x', 16);
  legend.setAttribute('y', 8);
  legend.setAttribute('width', legend.viewBox.baseVal.width * 1.25);
  legend.setAttribute('height', 32.5);
  root.append(legend);
  let y = 46;
  svgs.forEach((svg, index) => {
    const scope = svg.closest('.graph-scope');
    const border = document.createElementNS(root.namespaceURI, 'rect');
    for (const [key, value] of Object.entries({x: 3, y, width: sizes[index][2] - 6,
      height: sizes[index][3] + 39, rx: 10, stroke: '#40566c', fill: 'none'})) border.setAttribute(key, value);
    root.append(border);
    const compile = Array.from(scope.querySelectorAll('.graph-compile'), link => link.textContent).join(' · ');
    label([scope.querySelector('h3').textContent, compile].filter(Boolean).join(' · '), y + 27);
    const copy = svg.cloneNode(true); copy.setAttribute('y', y + 36); copy.setAttribute('width', sizes[index][2]); copy.setAttribute('height', sizes[index][3]);
    copy.classList.remove('has-edge-focus');
    for (const element of copy.querySelectorAll('[data-turn],.graph-sheet[aria-hidden]')) element.remove();
    for (const edge of copy.querySelectorAll('.edge-focused')) edge.classList.remove('edge-focused');
    root.append(copy); y += sizes[index][3] + 58;
  });
  return root.outerHTML;
}
