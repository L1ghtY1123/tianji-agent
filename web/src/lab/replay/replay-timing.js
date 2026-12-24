import { skillName } from '../../task/action-names.js';

const seconds = value => value < 0.001 ? '<0.001' : value.toFixed(value < 0.1 ? 3 : 2);

export function runSeconds(events) {
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const end = events.findLast(e => e.kind === 'run_end')?.t_s;
  return Number.isFinite(start) && Number.isFinite(end) && end >= start ? end - start : null;
}

export function modelTimes(calls, provider) {
  const times = calls.filter(call => call.type === provider).map(call => Number.isFinite(call.elapsed) ? seconds(call.elapsed) : '—');
  return times.length ? times.length + ' 次 · ' + times.join(' / ') + ' 秒' : '0 次';
}

// Count foreground time once. Concurrent model work belongs to the critical path only while it blocks it.
export function renderTimings(panel, events, el) {
  const total = runSeconds(events);
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const first = events.find(e => e.kind === 'skill_start')?.t_s;
  const stages = [], counts = new Map(), active = new Map();
  function add(label, time) {
    if (!Number.isFinite(time) || time < 0) return;
    const number = (counts.get(label) ?? 0) + 1;
    counts.set(label, number);
    stages.push({label, number, time});
  }
  if (Number.isFinite(start) && Number.isFinite(first)) add('启动与编排', first - start);
  for (const event of events) {
    const {kind, title, invocation_id: id, data = {}} = event;
    if (kind === 'skill_start' && id) active.set(id, event);
    if (kind !== 'skill_complete' && kind !== 'skill_error') continue;
    const entry = active.get(id);
    if (!entry || (title !== entry.title && !Number.isFinite(data.duration_s))) continue;
    const label = skillName(entry.title, entry.data);
    add(entry.data.trigger?.source === 'recovery' ? label + '（恢复）' : label, data.duration_s ?? event.t_s - entry.t_s);
    active.delete(id);
  }
  if (!stages.length) {
    panel.replaceChildren(el('p', 'muted', '没有完整的 Skill 耗时记录。'));
    return;
  }
  const rest = total - stages.reduce((sum, row) => sum + row.time, 0);
  if (rest >= 0.01) stages.push({label: '其余时间', time: rest});
  stages.sort((a, b) => b.time - a.time);
  const table = el('table', 'timing-stages');
  const header = table.createTHead().insertRow();
  for (const title of ['环节', '第几次', '单次用时（秒）', '占比']) header.append(el('th', '', title));
  const body = table.createTBody();
  for (const {label, number, time} of stages) {
    const row = body.insertRow();
    const heading = el('th', '', label);
    heading.scope = 'row';
    const bar = el('span', 'timing-bar');
    bar.style.width = (stages[0].time ? 100 * time / stages[0].time : 0) + '%';
    const cell = el('td');
    const duration = el('div', 'timing-duration');
    const track = el('span', 'timing-track');
    track.setAttribute('aria-hidden', 'true');
    track.append(bar);
    duration.append(track, el('span', '', seconds(time)));
    cell.append(duration);
    row.append(heading, el('td', '', number ?? '—'), cell,
      el('td', '', total > 0 ? (100 * time / total).toFixed(1) + '%' : '—'));
  }
  panel.replaceChildren(table);
}
