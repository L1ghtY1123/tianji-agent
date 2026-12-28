import { skillName } from '../../task/action-names.js';
import { modelCallInfo } from './replay-story.js';

export const stamp = time => Number.isFinite(time) ? time.toFixed(2) + ' s' : '—';
const seconds = value => value < 0.001 ? '<0.001' : value.toFixed(value < 0.1 ? 3 : 2);

export function runSeconds(events) {
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const end = events.findLast(e => e.kind === 'run_end')?.t_s;
  return Number.isFinite(start) && Number.isFinite(end) && end >= start ? end - start : null;
}

// The video follows event timestamps. Skill timers can also include work before skill_start was logged.
export function replayStages(events) {
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const first = events.find(e => e.kind === 'skill_start')?.t_s;
  const stages = [], active = new Map(), counts = new Map();
  if (Number.isFinite(start) && first > start) {
    stages.push({label:'启动与编排', start, end:first, time:first - start, kind:'startup'});
  }
  for (const event of events) {
    const {kind, title, invocation_id: id, data = {}} = event;
    if (kind === 'skill_start' && id) active.set(id, event);
    if (kind !== 'skill_complete' && kind !== 'skill_error') continue;
    const entry = active.get(id);
    if (!entry || (title !== entry.title && !Number.isFinite(data.duration_s))) continue;
    active.delete(id);
    const time = data.duration_s ?? event.t_s - entry.t_s;
    if (!Number.isFinite(time) || time < 0) continue;
    const label = skillName(entry.title, entry.data);
    const number = (counts.get(label) ?? 0) + 1;
    counts.set(label, number);
    stages.push({label, number, time, start:entry.t_s, end:event.t_s, id,
      kind:entry.data?.trigger?.source === 'recovery' ? 'recovery' : 'skill',
      result:kind === 'skill_error' ? 'failure' : data.status});
  }
  for (const row of stages) {
    if (counts.get(row.label) > 1) row.label += ' · ' + row.number;
    if (row.kind === 'recovery') row.label += '（恢复）';
  }
  return stages.sort((a,b) => a.start - b.start);
}

export function renderTimings(panel, {events, stages, observations}, el, onSeek, onCall) {
  const total = runSeconds(events);
  const rows = [...stages];
  // Concurrent model requests never enter the skill totals.
  const remainder = total - rows.reduce((sum, row) => sum + row.time, 0);
  if (rows.length && total != null && remainder >= 0.001) rows.push({label:'其余时间', time:remainder, kind:'rest'});
  const layout = el('div', 'timing-layout');
  const skills = el('section'), calls = el('section', 'request-times');
  layout.append(skills, calls);
  panel.replaceChildren(layout);
  const heading = el('div', 'section-heading');
  heading.append(el('h3', '', total == null ? '已记录的调用' : '任务用时  ' + stamp(total)));
  const order = el('select');
  order.setAttribute('aria-label', '排列环节');
  for (const value of ['耗时从长到短', '按执行顺序']) order.append(el('option', '', value));
  if (rows.length) heading.append(order);
  skills.append(heading);
  const table = el('table', 'timing-stages');
  const header = table.createTHead().insertRow();
  for (const name of ['环节', '开始 (s)', '用时 (s)', '占比']) header.append(el('th', '', name));
  const body = table.createTBody();
  const max = Math.max(0, ...rows.map(row => row.time));
  function draw() {
    const sorted = order.selectedIndex === 0 ? [...rows].sort((a,b) => b.time - a.time) : rows;
    body.replaceChildren();
    for (const row of sorted) {
      const tr = body.insertRow();
      tr.className = row.kind;
      const name = el('th');
      name.scope = 'row';
      if (Number.isFinite(row.start)) {
        const jump = el('button', 'text-action', row.label);
        jump.title = '定位视频  ' + stamp(row.start) + ' – ' + stamp(row.end);
        jump.onclick = () => onSeek(row.start);
        name.append(jump);
      } else name.textContent = row.label;
      const cell = el('td');
      const duration = el('div', 'timing-duration');
      const track = el('span', 'timing-track');
      const bar = el('span', 'timing-bar');
      bar.style.width = (max ? 100 * row.time / max : 0) + '%';
      track.append(bar);
      duration.append(track, el('span', '', row.time ? seconds(row.time) : '0'));
      cell.append(duration);
      const share = total > 0 ? 100 * row.time / total : null;
      const percent = share == null ? '—' : share > 0 && share < 0.1 ? '<0.1%' : share.toFixed(1) + '%';
      tr.append(name, el('td', '', Number.isFinite(row.start) ? row.start.toFixed(2) : '—'), cell, el('td', '', percent));
    }
  }
  if (rows.length) {
    order.onchange = draw;
    draw();
    skills.append(table);
    const note = el('details', 'timing-note');
    note.append(el('summary', '', '计时口径'), el('p', '', '总时长按任务开始到结束计算。开始列取事件时间，用时取技能自身计时，缺失时取首尾事件间隔。启动与编排截至首个技能，剩余时间含调度、收尾和未完整计时的部分。'));
    skills.append(note);
    if (total != null && remainder < -0.01) skills.append(el('p', 'inline-warning', '各环节计时之和超过任务时长，单项占比不可累加。'));
  } else skills.append(el('p', 'muted', '没有可配对的技能记录。'));
  const requests = observations.flatMap(frame => frame.calls).sort((a,b) => a.id - b.id);
  if (!requests.length) { calls.remove(); return; }
  calls.append(el('h3', '', '模型请求'), el('p', 'muted', '与任务计时重叠，不另行累加'));
  for (const event of requests) {
    const {type, purpose, elapsed, failed} = modelCallInfo(event);
    const link = el('button', 'call-row');
    const stage = stages.find(row => row.id && row.id === event.invocation_id);
    const name = stage?.kind === 'recovery' ? purpose + '（恢复）' : purpose;
    const start = event.data.request_start_s;
    const meta = [type, Number.isFinite(start) && stamp(start) + ' 发起', failed && '请求失败'].filter(Boolean);
    link.append(el('span', '', name), el('strong', '', stamp(elapsed)), el('small', '', meta.join(' · ')));
    link.onclick = () => onCall(event);
    calls.append(link);
  }
}
