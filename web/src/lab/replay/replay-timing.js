import { skillName } from '../../task/action-names.js';

const seconds = value => value < 0.001 ? '<0.001' : value.toFixed(value < 0.1 ? 3 : 2);

export function runSeconds(events) {
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const end = events.findLast(e => e.kind === 'run_end')?.t_s;
  return Number.isFinite(start) && Number.isFinite(end) && end >= start ? end - start : null;
}

export function modelTotal(calls, provider) {
  const selected = calls.filter(call => call.type === provider);
  const count = selected.length;
  if (!count || selected.some(call => !Number.isFinite(call.elapsed))) return count + ' 次';
  return count + ' 次 · ' + seconds(selected.reduce((sum, call) => sum + call.elapsed, 0)) + ' 秒';
}

// Count foreground time once. Concurrent model work belongs to the critical path only while it blocks it.
export function renderTimings(panel, events, el) {
  const total = runSeconds(events);
  const start = events.find(e => e.kind === 'run_start')?.t_s;
  const first = events.find(e => e.kind === 'skill_start')?.t_s;
  const rows = new Map(), active = new Map();
  function add(label, seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return;
    const row = rows.get(label) ?? { label, calls: 0, time: 0 };
    row.calls++;
    row.time += seconds;
    rows.set(label, row);
  }
  if (Number.isFinite(start) && Number.isFinite(first)) add(skillName('compile_task'), first - start);
  for (const event of events) {
    const {kind, title, invocation_id: id, data = {}} = event;
    if (kind === 'skill_start' && id) active.set(id, event);
    if (kind !== 'skill_complete' && kind !== 'skill_error') continue;
    const entry = active.get(id);
    if (!entry || (title !== entry.title && !Number.isFinite(data.duration_s))) continue;
    add(skillName(entry.title, entry.data), data.duration_s ?? event.t_s - entry.t_s);
    active.delete(id);
  }
  if (!rows.size) {
    panel.replaceChildren(el('p', 'muted', '没有完整的技能计时记录。'));
    return;
  }
  const stages = [...rows.values()];
  const rest = total - stages.reduce((sum, row) => sum + row.time, 0);
  if (rest >= 0.01) stages.push({label: '其余时间', time: rest});
  stages.sort((a, b) => b.time - a.time);
  const table = el('table', 'timing-stages');
  const header = table.createTHead().insertRow();
  for (const title of ['环节', '次数', '累计用时（秒）', '占比']) header.append(el('th', '', title));
  const body = table.createTBody();
  for (const {label, calls, time} of stages) {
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
    row.append(heading, el('td', '', calls ?? '—'), cell,
      el('td', '', total > 0 ? (100 * time / total).toFixed(1) + '%' : '—'));
  }
  panel.replaceChildren(table);
}
