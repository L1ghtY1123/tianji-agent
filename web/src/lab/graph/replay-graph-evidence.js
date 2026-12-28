import { summaryItems } from '../../shared/api.js';

// Archived execution evidence is separate from graph topology. A possible edge
// is never an execution; each visit to a repeated node remains a separate row.
// An incomplete inventory raises before collection_census is emitted. The error carries the same evidence.
export function censusEvidence(event) {
  if (event?.kind === 'collection_census') return event.data;
  if (event?.kind === 'skill_error' && ['check_remaining_inputs', 'observe_scene'].includes(event.title)
      && event.data.result?.error_code === 'collection_inventory_incomplete') return event.data.result.details;
}

function stationEvidence(event) {
  const proof = event.kind === 'delivery_station_review' ? event.data
    : event.kind === 'skill_error' ? event.data.result?.details : null;
  if (proof?.station_state) return {id: proof.entity_id ?? proof.target_id, state: proof.station_state, camera: proof.camera_id};
}

export function graphEvidence(events, graph = null) {
  const evidence = { nodes: new Map(), edges: new Map(), visits: [], calls: new Map(), responses: new Map(), measurements: new Map(), runEnd: null };
  const scopes = graph ? [graph, ...graph.subgraphs] : [];
  const definitions = new Map(scopes.flatMap(scope =>
    scope.nodes.map(node => [`${scope.id}:${node.id}`, node])));
  const edgeDefinitions = new Map(scopes.flatMap(scope =>
    scope.edges.map(edge => [`${scope.id}:${edge.id}`, edge])));
  const active = new Map(), requests = new Map(), invocations = new Map();
  function recordResponse(invocationId, call, reused) {
    if (!invocationId) return;
    const uses = evidence.responses.get(invocationId) ?? [];
    if (!uses.some(use => use.call === call)) uses.push({call, reused});
    evidence.responses.set(invocationId, uses);
  }
  for (const event of events ?? []) {
    const data = event.data ?? {};
    if (event.kind === 'run_end') evidence.runEnd = data;
    if (graph && data.graph_id && data.graph_id !== graph.id) continue;
    // Placement requests can finish several skills later. Use the issuing invocation, never the completion time.
    if (event.kind === 'skill_start' && data.trigger?.source === 'graph') {
      const visit = active.get(`${data.trigger.subgraph_id}:${data.trigger.node_id}`);
      if (visit?.status === 'running' && event.invocation_id) {
        visit.invocationId = event.invocation_id;
        invocations.set(event.invocation_id, visit);
      }
    }
    if (event.kind === 'task_route') evidence.route = data;
    if (event.kind === 'vision_model_call' && data.purpose === 'route_task') evidence.decision = event;
    if (event.kind === 'vision_model_call' && data.endpoint?.endsWith('/responses')) {
      if (data.purpose === 'compile_task' || data.purpose === 'initial_scene') evidence.initial = event;
      else recordResponse(event.invocation_id, event, false);
      if (data.request_hash) requests.set(data.request_hash, event);
    }
    const visit = invocations.get(event.invocation_id);
    const census = censusEvidence(event);
    const station = stationEvidence(event);
    if (visit && census) visit.census = census;
    if (visit && station) visit.station = station;
    if (event.kind === 'algorithm_complete' && event.title === 'observe' && event.invocation_id) {
      const result = data.result;
      const objects = summaryItems(result?.objects);
      const types = [objects.some(o => o.cad) && 'CAD', objects.some(o => o.obb) && 'OBB'].filter(Boolean);
      const sam = summaryItems(result?.sam3_queries).some(q => q.component === 'sam3');
      const label = [sam && 'SAM3', types.join(' / ')].filter(Boolean).join(' · ');
      if (label) evidence.measurements.set(event.invocation_id, label);
    }
    const proof = event.kind === 'scene_responses_reused' ? data : census ?? (station && (data.result?.details ?? data));
    if (proof?.observation_id) {
      const call = requests.get(proof.request_hash);
      if (call && call.data.observation_id === proof.observation_id && call.invocation_id !== event.invocation_id)
        recordResponse(event.invocation_id, call, true);
    }
    const key = `${data.subgraph_id}:${data.node_id}`;
    if (event.kind === 'policy_node_started') {
      if (graph && !definitions.has(key)) continue;
      const visit = { order: evidence.visits.length + 1, nodeId: data.node_id, scopeId: data.subgraph_id,
        start: event.t_s, eventId: event.id, targetId: event.target_id, inputId: data.input_id, status: 'running' };
      evidence.visits.push(visit);
      const history = evidence.nodes.get(key) ?? [];
      history.push(visit); evidence.nodes.set(key, history); active.set(key, visit);
    }
    if (event.kind === 'policy_node' && active.has(key)) {
      Object.assign(active.get(key), { status: data.status, reason: data.reason, judgment: data.judgment,
        targetId: event.target_id ?? active.get(key).targetId, outcome: data.outcome_evidence, completion: data.completion,
        end: event.t_s, endEventId: event.id });
    }
    if (event.kind === 'policy_edge') {
      const edgeKey = `${data.subgraph_id}:${data.edge_id}`;
      const edge = edgeDefinitions.get(edgeKey);
      if (graph && (!edge || edge.source !== data.source || edge.target !== data.target)) continue;
      const history = evidence.edges.get(edgeKey) ?? [];
      history.push(event); evidence.edges.set(edgeKey, history);
      const visit = active.get(`${data.subgraph_id}:${data.source}`);
      if (visit) visit.edge = data;
    }
    if (event.kind === 'run_end' && data.status === 'needs_attention' && data.error && data.active_policy_node) {
      const node = data.active_policy_node;
      const visit = active.get(`${node.subgraph_id}:${node.node_id}`);
      // Older runs can stop on an exception before emitting policy_node. The
      // archived active node identifies the failed call; it supplies no edge.
      if (visit?.status === 'running') Object.assign(visit, {status: 'failure', reason: data.error,
        end: event.t_s, outcome: {producer: 'run_end_error', reason: data.error,
          details: {error_code: data.error_code}}});
    }
  }
  if ((events ?? []).some(event => event.kind === 'run_end')) {
    for (const visit of evidence.visits) if (visit.status === 'running') visit.status = 'interrupted';
  }
  if (graph) {
    for (const scope of graph.subgraphs) {
      const calls = evidence.visits.filter(visit => definitions.get(`${visit.scopeId}:${visit.nodeId}`)?.subgraph_id === scope.id)
        .map((visit, index) => ({id: String(visit.eventId), number: index + 1,
          startEventId: visit.eventId, endEventId: visit.endEventId ?? Infinity,
          status: visit.status, caller: `${visit.scopeId}/${visit.nodeId}`}));
      evidence.calls.set(scope.id, calls);
      for (const visit of scopeVisits(evidence, scope.id)) {
        visit.scopeCallId = calls.find(call => visit.eventId > call.startEventId && visit.eventId < call.endEventId)?.id;
      }
    }
  }
  return evidence;
}

export function scopeVisits(evidence, scopeId, call = null) {
  return evidence.visits.filter(visit => visit.scopeId === scopeId && (!call || visit.scopeCallId === call.id));
}

export function recoveryEpisodes(graph, evidence, panels) {
  const definitions = new Map([graph, ...graph.subgraphs].flatMap(scope =>
    scope.nodes.map(node => [`${scope.id}:${node.id}`, node])));
  const recovery = new Set(panels.filter(panel => panel.category === 'recovery').flatMap(panel =>
    panel.nodes.map(node => `${panel.scopeId}:${node.id}`)));
  const edges = [...evidence.edges.values()].flat().sort((a, b) => a.id - b.id);
  const episodes = [];
  for (const trigger of evidence.visits) {
    if (!['failure', 'unknown'].includes(trigger.status) || !trigger.edge
        || recovery.has(`${trigger.scopeId}:${trigger.nodeId}`)
        || definitions.get(`${trigger.scopeId}:${trigger.edge.target}`)?.type === 'end') continue;
    if (!recovery.has(`${trigger.scopeId}:${trigger.edge.target}`)) {
      const returnVisit = evidence.visits.find(visit => visit.eventId > trigger.endEventId
        && visit.scopeId === trigger.scopeId && visit.nodeId === trigger.edge.target);
      episodes.push({trigger, steps: [], returnVisit, returnEdge: trigger.edge, status: 'returned'});
      continue;
    }
    const call = evidence.calls.get(trigger.scopeId)?.find(item => item.id === trigger.scopeCallId);
    const following = edges.filter(event => event.id > trigger.eventId && event.id < (call?.endEventId ?? Infinity)
      && event.data.subgraph_id === trigger.scopeId);
    const returned = following.find(event => recovery.has(`${trigger.scopeId}:${event.data.source}`)
      && !recovery.has(`${trigger.scopeId}:${event.data.target}`)
      && definitions.get(`${trigger.scopeId}:${event.data.target}`)?.type !== 'end');
    const stop = returned?.id ?? call?.endEventId ?? Infinity;
    const steps = evidence.visits.filter(visit => visit.eventId > trigger.eventId && visit.eventId < stop);
    const returnVisit = returned && evidence.visits.find(visit => visit.eventId > returned.id
      && visit.scopeId === trigger.scopeId && visit.nodeId === returned.data.target);
    episodes.push({trigger, steps, returnVisit, returnEdge: returned?.data,
      status: returned ? 'returned' : evidence.runEnd || Number.isFinite(stop) ? 'stopped' : 'running'});
  }
  return episodes;
}

// Runtime interrupts have their own call/return records inside a policy visit.
export function runtimeRecoveryEpisodes(events, evidence, graphId) {
  const visits = new Map(evidence?.visits.map(visit => [visit.eventId, visit]));
  const open = [];
  const episodes = [];
  const skillCalls = new Map();
  let caller = null;
  for (const event of events ?? []) {
    const d = event.data ?? {};
    if (graphId && d.graph_id && d.graph_id !== graphId) continue;
    if (event.kind === 'policy_node_started') {
      caller = visits.get(event.id) ?? null;
      continue;
    }
    if (event.kind === 'policy_node') {
      if (caller?.nodeId === d.node_id && caller.scopeId === d.subgraph_id) caller = null;
      continue;
    }
    if (event.kind === 'recovery_enter') {
      const nested = Boolean(d.parent_fault_invocation_id || d.parent || d.depth > 1);
      const parent = nested && open.findLast(item => d.parent_fault_invocation_id
        ? item.entry.data.fault_invocation_id === d.parent_fault_invocation_id
        : item.entry.data.kind === d.parent && (!d.depth || item.entry.data.depth === d.depth - 1));
      if (!nested) open.length = 0;
      const item = {id: 'recovery@' + event.id, number: episodes.length + 1, entry: event,
        parentId: parent?.id, nested, caller: parent?.caller ?? caller,
        trigger: skillCalls.get(d.fault_invocation_id), steps: []};
      if (parent) {
        if (item.trigger && !item.trigger.end) item.trigger.fault = event;
        parent.steps.push({type: 'child', event, childId: item.id});
      }
      open.push(item); episodes.push(item);
      continue;
    }
    if (event.kind === 'recovery_return') {
      // The event envelope can name the last retried skill. The payload names the interrupted call.
      const index = open.findLastIndex(item => {
        const start = item.entry.data;
        return start.kind === d.kind && start.skill === d.skill
          && (!d.fault_invocation_id || start.fault_invocation_id === d.fault_invocation_id)
          && (d.depth == null || start.depth === d.depth);
      });
      if (index >= 0) {
        const item = open[index];
        item.exit = event;
        const lastStep = skillCalls.get(event.invocation_id);
        if (['unknown', 'failure'].includes(d.status) && lastStep && !lastStep.end && item.steps.includes(lastStep)) {
          lastStep.outcome = event;
        }
        open.length = index;
      }
      continue;
    }
    const item = open.at(-1);
    const step = skillCalls.get(event.invocation_id);
    if (event.kind === 'skill_start') {
      const call = {type: 'skill', event};
      item?.steps.push(call);
      if (event.invocation_id) skillCalls.set(event.invocation_id, call);
    } else if (['skill_complete', 'skill_error'].includes(event.kind)) {
      if (step && step.event.title === event.title) {
        step.end = event;
        const station = stationEvidence(event);
        if (station) step.stationReview = {[station.id]: station};
      }
    } else if (step && event.kind === 'collection_census') {
      step.census = event;
    } else if (step && event.kind === 'delivery_station_review') {
      const station = stationEvidence(event);
      if (station) step.stationReview = {[station.id]: station};
    } else if (step?.census && event.kind === 'task_grounding_evidence') {
      const assignment = d.evidence?.assignments;
      if (assignment?.request_hash && assignment.request_hash === step.census.data.request_hash
          && assignment.observation_id === step.census.data.observation_id) step.stationReview = assignment.station_review;
    } else if (step && event.kind === 'observation_reused') {
      step.reused = event;
    } else if (item && ['recovery_motion_map', 'recovery_at_observation_pose', 'recovery_gripper_feedback',
      'recovery_view_ready', 'recovery_capture'].includes(event.kind)) {
      if (event.kind === 'recovery_capture' && step && !step.end && item.steps.includes(step)) {
        (step.captures ??= []).push(event);
      } else {
        item.steps.push({type: 'checkpoint', event});
      }
    }
  }
  for (const item of episodes) {
    if (!item.exit || item.nested || item.exit.data.return_to !== 'graph'
        || !['success', 'empty'].includes(item.exit.data.status) || !item.caller) continue;
    const target = item.caller.edge?.target;
    const boundary = item.caller.endEventId;
    if (target == null || boundary == null) continue;
    const next = evidence.visits.find(visit => visit.eventId > boundary && visit.scopeId === item.caller.scopeId);
    if (next?.nodeId === target && next.scopeCallId === item.caller.scopeCallId) item.next = next;
  }
  return episodes;
}


export function policyView(scope, evidence) {
  const nodes = scope.nodes.map(node => {
    const history = evidence.nodes.get(`${scope.id}:${node.id}`) ?? [];
    return {...node, authoredId: node.id, history, visit: history.at(-1)};
  });
  const normal = new Set(['success', 'empty', 'yes', 'no']);
  const edges = scope.edges.map(edge => ({...edge, authoredId: edge.id, normal: normal.has(edge.on),
    traversals: evidence.edges.get(`${scope.id}:${edge.id}`)?.length ?? 0}));
  return {...scope, nodes, edges};
}

export const statusLabel = status => ({ success: '成功', failure: '本次失败', unknown: '证据不足',
  running: '执行中', yes: '是', no: '否', empty: '无余件', recorded: '已记录',
  interrupted: '中断 · 无结果', pending: '未执行' })[status] ?? status;
export const statusColor = status => ({ success: 'var(--mint,#62d4ab)', failure: 'var(--danger,#ff7c83)', unknown: 'var(--warning,#f3bf55)',
  running: 'var(--link,#71bfff)', yes: 'var(--mint,#62d4ab)', no: 'var(--purple,#c6b6eb)', empty: 'var(--link,#87c6e8)', interrupted: 'var(--warning,#f3bf55)' })[status] ?? 'var(--muted,#7c96ac)';
