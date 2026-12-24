import { failureSummary } from '../shared/failure-report.js';

// Conclusions come from recorded reports or raw failures, never a reconstructed workflow.
export function runConclusion(run = {}, events = []) {
  if (['running', 'idle', 'succeeded'].includes(run.status) && !run.failure_report) return '';
  return failureSummary(run, events);
}

export function recoverySummary(events) {
  const last = events.findLast(e => e.kind === 'recovery_enter' || e.kind === 'recovery_return');
  const parent = last?.data?.parent_fault_invocation_id;
  const frame = last?.kind === 'recovery_enter' ? last.data : parent && events.findLast(
    e => e.kind === 'recovery_enter' && e.data?.fault_invocation_id === parent)?.data;
  if (!frame) return '';
  const action = { observation: '正在补观测', planning: '正在重新规划抓取', empty_grasp: '正在恢复空抓',
    place_planning: '正在重新规划放置', placement: '正在恢复放置' }[frame.kind] ?? '正在恢复';
  const reason = frame.reason?.split(':')[0] === 'gripper_grasp_empty' ? '验握确认空爪' : frame.reason;
  return [action, reason].filter(Boolean).join(' · ');
}
