import { skillName } from '../../task/action-names.js';
import { censusEvidence, statusLabel } from '../graph/replay-graph-evidence.js';
import { sourceLabel } from './replay-labels.js';

const kinds = {observation: '观测恢复', planning: '抓取重规划', empty_grasp: '空抓恢复',
  place_planning: '放置重规划', placement: '放置恢复', drop: '掉落恢复'};
const checks = {recovery_motion_map: '回位建图', recovery_at_observation_pose: '核对位置',
  recovery_view_ready: '观测就绪', recovery_gripper_feedback: '核对开爪', recovery_capture: '重新采集'};
export const recoveryName = kind => kinds[kind] ?? '失败恢复';

export function recoveryReason(item) {
  const {reason, target_id: target, observation_gap: gap} = item.entry.data;
  const census = censusEvidence(item.trigger?.end);
  if (census?.missing_previous_ids?.length || census?.source_state === 'NOT_COVERED') return sourceLabel(census);
  const subject = target == null ? '上一件' : '物体 #' + target + ' ';
  const cause = {
    delivery_station_clearance_unconfirmed: '尚未确认' + subject + '已从 A 位取走',
    collection_inventory_incomplete: '来源区的物体清单不完整',
    source_visibility_unconfirmed: '未能看清来源区',
    remaining_input_unlocalized: '未定位到剩余物体',
    planning_no_valid_candidate: '没有可行的抓取轨迹',
    bin_pose_floor_and_rim_unobservable: '未能确认盒底和盒沿的位置',
    placement_unobservable: '未看清放置结果',
  }[reason?.split(':')[0]];
  return cause ?? ({visibility: '目标不可见', identity: '物体身份待确认', object_geometry: '物体几何信息不足',
    support_geometry: '支撑几何信息不足', scene_coverage: '场景覆盖不足',
    inventory: '余件信息不足', skill_result: '动作结果待确认'})[gap];
}

export function recoveryResult(item) {
  const status = item.exit?.data.status;
  if (!status) return;
  if (item.entry.data.kind === 'observation') {
    const step = item.steps.findLast(row => row.event.title === item.entry.data.skill);
    const state = step?.stationReview?.[item.entry.data.target_id]?.state;
    if (status === 'failure' && state === 'PRESENT') return '确认 A 位仍被占用，已停止';
    if (status === 'empty') return '确认已无余件';
    const survey = sourceLabel(step?.census?.data);
    if (status === 'success' && (state === 'REMOVED' || survey))
      return [state === 'REMOVED' && '确认 A 位已清空', survey].filter(Boolean).join('，');
  }
  return statusLabel(status);
}

function stepStatus(step, closed) {
  if (step.outcome) return step.outcome.data.status;
  if (step.fault) return 'unknown';
  if (!step.end) return closed ? 'interrupted' : 'running';
  const {result, status} = step.end.data;
  if (['empty', 'unknown', 'failure'].includes(result?.status)) return result.status;
  if (step.end.kind === 'skill_error' || result?.success === false || result?.ok === false) return 'failure';
  return status ?? 'recorded';
}

// Runtime recovery has an ordered trace, not an authored policy. Only connect recorded events.
export function recoveryView(item, episodes, ended) {
  const {entry, exit, trigger} = item;
  const closed = Boolean(exit || ended);
  const status = trigger?.end ? stepStatus(trigger, true) : 'recorded';
  const nodes = [{type: 'skill', event: entry, skill: entry.data.skill, title: skillName(entry.data.skill), step: trigger, status,
    note: status === 'recorded' ? '触发恢复' : statusLabel(status)}];
  for (const step of item.steps) {
    const {event} = step;
    if (step.type === 'child') {
      const child = episodes.find(episode => episode.id === step.childId);
      nodes.push({type: 'subgraph', event, child, title: recoveryName(event.data.kind), note: '恢复 ' + child.number,
        status: child.exit?.data.status ?? (closed ? 'interrupted' : 'running')});
    } else if (step.type === 'checkpoint') {
      nodes.push({type: 'checkpoint', event, title: checks[event.kind], status: event.data.status ?? 'recorded'});
    } else {
      const status = stepStatus(step, closed);
      const remaining = step.census?.data.source_match_count;
      let note = statusLabel(status);
      if (step.fault) note = '触发嵌套恢复';
      else if (status === 'success' && step.reused) note = '复用已有观测';
      else if (status === 'success' && Number.isInteger(remaining)) {
        const removed = step.stationReview?.[entry.data.target_id]?.state === 'REMOVED';
        note = (removed ? '已取走 · ' : '') + '余 ' + remaining + ' 件';
      }
      else if (status === 'success' && Number.isFinite(step.end?.data.duration_s)) note = '';
      nodes.push({type: 'skill', event, step, status, skill: event.title, title: skillName(event.title, event.data), note});
    }
  }
  if (exit) {
    const {status, return_to: to} = exit.data;
    const title = ({failure: '恢复失败', unknown: '仍缺证', empty: '无余件'})[status]
      ?? (to === 'graph' ? '返回主图' : '返回上级');
    nodes.push({type: 'end', event: exit, title, status});
  }
  for (const node of nodes) node.id = String(node.event.id);
  const edges = nodes.slice(1).map((node, index) => ({id: 'to-' + node.id, source: nodes[index].id,
    target: node.id, normal: true, traversals: 1}));
  return {nodes, edges, entry: nodes[0].id};
}
