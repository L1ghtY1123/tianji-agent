import { skillName, SKILL_LABELS } from '../../task/action-names.js';
import { statusColor, statusLabel } from '../graph/replay-graph-evidence.js';
import { layoutGraph, NODE_WIDTH } from '../graph/replay-graph-layout.js';

const kinds = {observation: 'Rescan', planning: 'Replan Grasp', empty_grasp: 'Regrasp',
  place_planning: 'Replan Placement', placement: 'Retry Placement', drop: 'Drop Recovery'};
const checks = {recovery_motion_map: 'Map Return', recovery_at_observation_pose: 'Check View',
  recovery_gripper_feedback: 'Check Grippers', recovery_capture: 'Rescan'};
export const recoveryName = kind => kinds[kind] ?? kind ?? 'Recovery';

export function recoveryResult(item, ended) {
  if (!item.exit) return ended ? '未记录返回' : '恢复中';
  const status = item.exit.data.status;
  return ({success: '原步骤已通过', empty: '已确认无余件', failure: '恢复失败', unknown: '返回证据不足'})[status] ?? status;
}

function skillStepStatus(step, closed) {
  if (step.fault) return 'unknown';
  if (step.outcome) return step.outcome.data.status;
  if (!step.end) return closed ? 'interrupted' : 'running';
  const result = step.end.data?.result;
  if (['empty', 'unknown', 'failure'].includes(result?.status)) return result.status;
  if (result?.success === false || result?.ok === false) return 'failure';
  if (step.end.data?.status === 'success') return 'success';
  return 'recorded';
}

export function renderRecoveryScope(item, {episodes, ended, html, svgElement, labelLines, visitButton, openScope}) {
  const {entry, exit} = item, fault = entry.data;
  const byId = new Map(episodes.map(episode => [episode.id, episode]));
  const parent = byId.get(item.parentId);
  const title = recoveryName(fault.kind), outcome = recoveryResult(item, ended);
  const section = html('section', '', 'graph-scope graph-runtime-recovery');
  section.dataset.scopeId = item.id;
  const elapsed = exit?.t_s - entry.t_s;
  const duration = Number.isFinite(elapsed) && elapsed >= 0 ? ' · ' + elapsed.toFixed(2) + ' 秒' : '';
  section.append(html('h3', `恢复 ${item.number} · ${title} · ${outcome}${duration}`));
  const time = event => Number.isFinite(event?.t_s) ? event.t_s.toFixed(2) + ' 秒' : '';
  const stamp = event => `#${event.id} · ${time(event)}`;
  const target = fault.target_id != null ? '物体 #' + fault.target_id : '尚未绑定物体';
  section.append(html('p', [target, fault.destination_id && '目的地 ' + fault.destination_id,
    fault.observation_id && '观测 ' + fault.observation_id, skillName(fault.skill), fault.reason, '进入 ' + stamp(entry),
    exit && '返回 ' + stamp(exit)].filter(Boolean).join(' · '), 'graph-view-note'));
  const controls = html('div', '', 'actions');
  function scopeButton(label, id) {
    const button = html('button', label, 'button');
    button.addEventListener('click', () => openScope(id));
    return button;
  }
  if (parent) controls.append(scopeButton('上级调用 · ' + recoveryName(parent.entry.data.kind), parent.id));
  if (item.caller) controls.append(visitButton(item.caller, '定位主线调用 · '));
  if (item.next) controls.append(visitButton(item.next, '定位恢复后执行的节点 · '));
  section.append(controls);

  const rows = [{event: entry, title, note: SKILL_LABELS[fault.skill] ?? fault.skill, status: 'unknown'}];
  for (const step of item.steps) {
    const {event} = step;
    if (step.type === 'child') {
      const child = byId.get(step.childId);
      rows.push({event, child, title: recoveryName(child.entry.data.kind), note: '嵌套调用 · ' + recoveryResult(child, ended || exit),
        status: child.exit?.data.status ?? (ended || exit ? 'interrupted' : 'running')});
    } else if (step.type === 'checkpoint') {
      rows.push({event, title: checks[event.kind] ?? event.title, note: '动作或观测回执', status: 'success'});
    } else {
      const status = skillStepStatus(step, ended || exit);
      const note = step.fault ? '触发嵌套恢复' : status === 'recorded' ? '技能返回' : statusLabel(status);
      rows.push({event, title: skillName(event.title, event.data), note, status, step});
    }
  }
  if (exit) {
    const to = exit.data.return_to;
    rows.push({event: exit, title: ['failure', 'unknown'].includes(exit.data.status) ? 'Stop' : to === 'graph' ? 'Resume Task' : 'Resume Recovery',
      note: outcome, status: exit.data.status, parent: to !== 'graph' && parent});
  }
  // These connectors show the order of archived events inside one call.
  const nodes = rows.map(row => ({id: String(row.event.id)}));
  const edges = nodes.slice(1).map((node, index) => ({id: 'to-' + node.id, source: nodes[index].id, target: node.id, normal: true}));
  const layout = layoutGraph({nodes, edges, entry: nodes[0].id, category: 'recovery'});
  const canvas = html('div', '', 'policy-canvas');
  const svg = svgElement('svg', {viewBox: `0 0 ${layout.width} ${layout.height}`, role: 'group', 'aria-label': title + '实际调用图'});
  svg.append(svgElement('text', {x: 32, y: 40, fill: '#c2d6e2', 'font-size': 20}, '本次恢复的技能调用与实测回执'));
  const markerId = 'runtime-arrow-' + entry.id, defs = svgElement('defs');
  const marker = svgElement('marker', {id: markerId, markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: 'auto'});
  marker.append(svgElement('path', {d: 'M 0 0 L 8 4 L 0 8 Z', fill: '#90adbf'})); defs.append(marker); svg.append(defs);
  for (const {d} of layout.routes.values()) svg.append(svgElement('path', {d, fill: 'none', stroke: '#90adbf',
    'stroke-width': 2, 'marker-end': `url(#${markerId})`}));
  const inspector = html('div', '', 'graph-runtime-evidence');
  inspector.setAttribute('aria-live', 'polite');
  function inspect(row) {
    const e = row.event, data = e.data ?? {};
    inspector.replaceChildren(html('strong', row.title + ' · ' + stamp(e)));
    if (row.step) {
      const step = row.step;
      inspector.append(html('p', [e.title, e.invocation_id, row.note, step.end && '返回 ' + stamp(step.end),
        step.fault?.data?.reason ?? step.outcome?.data?.outcome_reason].filter(Boolean).join(' · ')));
      if (Object.keys(data.arguments ?? {}).length) inspector.append(html('code', JSON.stringify(data.arguments)));
      for (const capture of step.captures ?? []) inspector.append(html('p',
        '同一次调用采集三图 · ' + stamp(capture) + ' · ' + capture.data.observation_id));
    } else {
      inspector.append(html('p', [e.title, data.outcome_reason ?? data.reason,
        row.child ? '父调用 ' + title : '', data.node_id, data.observation_id].filter(Boolean).join(' · ')));
    }
    if (row.child) inspector.append(scopeButton('进入嵌套子图 · ' + row.title, row.child.id));
    if (row.parent) inspector.append(scopeButton('返回上级子图 · ' + recoveryName(row.parent.entry.data.kind), row.parent.id));
    if (row.event === exit && item.next) inspector.append(visitButton(item.next, '查看下一次主线执行 · '));
  }
  for (const row of rows) {
    const id = String(row.event.id);
    const pos = layout.positions.get(id);
    const color = row.status === 'recorded' ? '#77bfbc' : statusColor(row.status);
    const group = svgElement('g', {tabindex: 0, role: 'button', 'data-recovery-event': id,
      'aria-label': row.title + ' · ' + stamp(row.event)});
    group.append(svgElement('title', {}, row.title + ' · ' + row.note + ' · ' + stamp(row.event)));
    group.append(svgElement('rect', {x: pos.x, y: pos.y, width: NODE_WIDTH, height: pos.height, rx: 9,
      stroke: color, 'stroke-width': 2, fill: row.child ? '#3b3248' : '#192b3b'}));
    const text = (line, y, fill, size) => group.append(svgElement('text', {x: pos.x + 14, y: pos.y + y,
      fill, 'font-size': size}, line));
    labelLines(pos.number + '  ' + row.title).filter(Boolean).forEach((line, i) => text(line, 31 + 24 * i, '#ecf5ff', 22));
    text(row.note, 82, color, 18); text(stamp(row.event), 113, '#b5c8d9', 17);
    const activate = () => row.child ? openScope(row.child.id) : inspect(row);
    group.addEventListener('click', activate);
    group.addEventListener('keydown', event => {
      if (['Enter', ' '].includes(event.key)) { event.preventDefault(); activate(); }
    });
    svg.append(group);
  }
  canvas.append(svg); section.append(canvas, inspector);
  inspect(rows[0]);
  return section;
}

