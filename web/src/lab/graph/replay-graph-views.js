import { scopeVisits } from './replay-graph-evidence.js';

// Presentation partitions only. The authored scopes, nodes and edges remain unchanged.
function normalNodes(scope) {
  const nodes = new Map(scope.nodes.map(node => [node.id, node]));
  const reached = new Set(), pending = [scope.entry];
  while (pending.length) {
    const id = pending.pop();
    if (!nodes.has(id) || reached.has(id)) continue;
    reached.add(id);
    for (const edge of scope.edges) {
      if (edge.source === id && (!['failure', 'unknown'].includes(edge.on) || nodes.get(edge.target)?.type === 'end')) {
        pending.push(edge.target);
      }
    }
  }
  return reached;
}

export function graphPanels(graph, titles = new Map()) {
  const scopes = [graph, ...graph.subgraphs];
  const definitions = new Map(scopes.map(scope => [scope.id, scope]));
  const normal = new Map(scopes.map(scope => [scope.id, normalNodes(scope)]));
  const uses = new Map(), pending = [{id: graph.id, recovery: false}], seen = new Set();
  while (pending.length) {
    const use = pending.pop(), key = `${use.id}:${use.recovery}`;
    if (seen.has(key) || !definitions.has(use.id)) continue;
    seen.add(key);
    const modes = uses.get(use.id) ?? new Set(); modes.add(use.recovery); uses.set(use.id, modes);
    for (const node of definitions.get(use.id).nodes) if (node.type === 'subgraph') {
      pending.push({id: node.subgraph_id, recovery: use.recovery || !normal.get(use.id).has(node.id)});
    }
  }
  const panels = [];
  for (const scope of scopes) {
    const recoveryOnly = uses.get(scope.id)?.has(true) && !uses.get(scope.id)?.has(false);
    const groups = recoveryOnly ? [{ids: new Set(scope.nodes.map(node => node.id)), recovery: true, whole: true}]
      : [{ids: normal.get(scope.id), recovery: false, whole: false},
         {ids: new Set(scope.nodes.filter(node => !normal.get(scope.id).has(node.id)).map(node => node.id)), recovery: true, whole: false}];
    for (const group of groups) {
      if (!group.ids.size) continue;
      const nodes = scope.nodes.filter(node => group.ids.has(node.id));
      const incoming = [...new Set(scope.edges.filter(edge => group.ids.has(edge.target) && !group.ids.has(edge.source)).map(edge => edge.target))];
      incoming.sort((a, b) => Number(nodes.find(node => node.id === a)?.type === 'end') - Number(nodes.find(node => node.id === b)?.type === 'end'));
      const entries = group.ids.has(scope.entry) ? [scope.entry] : incoming.length ? incoming : [nodes[0].id];
      panels.push({id: group.recovery && !group.whole ? `${scope.id}::recovery` : scope.id,
        scopeId: scope.id, entry: entries[0], entries, nodes, edges: scope.edges.filter(edge => group.ids.has(edge.source)),
        category: group.recovery ? 'recovery' : scope.id === graph.id ? 'root' : 'task',
        title: (group.recovery ? '恢复 · ' : '') + (titles.get(scope.id) ?? scope.id),
        wholeScope: group.whole, sharedWithRecovery: !group.recovery && uses.get(scope.id)?.has(true)});
    }
  }
  return panels;
}

// A loop sheet covers nodes shared by the passes. Work between them (for example,
// mapping the next pick) is the exit of one pass and the input of the next.
function loopLayers(panel, visits) {
  const starts = new Map(), root = new Set(panel.nodes.map(node => node.id));
  for (const [i, visit] of visits.entries()) {
    if (!root.has(visit.nodeId)) continue;
    if (!starts.has(visit.nodeId)) starts.set(visit.nodeId, []);
    starts.get(visit.nodeId).push(i);
  }
  const loops = [];
  let cursor = 0;
  for (const [entry, indices] of starts) {
    if (indices.length < 2 || indices[0] < cursor) continue;
    const ids = new Set([entry]);
    for (let n = 1; ; n++) {
      const id = visits[indices[0] + n]?.nodeId;
      if (!root.has(id) || ids.has(id) || !indices.every(i =>
        visits[i + n]?.nodeId === id && visits[i + n - 1].edge?.target === id)) break;
      ids.add(id);
    }
    const pages = indices.map((start, i) => {
      const body = visits.slice(start, start + ids.size);
      const entryEdge = visits[start - 1]?.edge;
      const edges = new Set(body.map(visit => visit.edge?.edge_id));
      if (entryEdge?.target === entry) edges.add(entryEdge.edge_id);
      return {visits: body, edges, startEventId: body[0].eventId,
        endEventId: body.at(-1).endEventId ?? Infinity,
        before: visits.slice(i ? indices[i - 1] + ids.size : 0, start),
        after: visits.slice(start + ids.size, indices[i + 1])};
    });
    cursor = indices.at(-1) + ids.size;
    loops.push({scopeId: panel.scopeId, ids, pages, index: 0, kind: 'loop'});
  }
  for (const [i, loop] of loops.entries()) {
    if (!i) loop.pages[0].startEventId = visits[0].eventId;
    const nextStart = loops[i + 1]?.pages[0].startEventId ?? Infinity;
    for (const page of loop.pages) {
      const last = page.after.findLast(visit => visit.eventId < nextStart);
      if (last) page.endEventId = last.endEventId ?? Infinity;
    }
  }
  return loops;
}

export function graphLayers(graph, evidence, panels) {
  const layers = loopLayers(panels.find(panel => panel.category === 'root'), scopeVisits(evidence, graph.id));
  for (const scope of graph.subgraphs) {
    const calls = evidence.calls.get(scope.id);
    if (calls.length < 2) continue;
    const pages = calls.map(call => {
      const visits = scopeVisits(evidence, scope.id, call);
      return {...call, visits, edges: new Set(visits.map(visit => visit.edge?.edge_id))};
    });
    layers.push({scopeId: scope.id, ids: new Set(scope.nodes.map(node => node.id)), pages, index: 0, kind: 'call'});
  }
  return layers;
}

// Keep the authored graph and full history for inspection. Only the current
// invocation (or the recorded approach, loop and departure) drives the drawing.
export function projectLayer(view) {
  const pages = view.layers.map(layer => layer.pages[layer.index]);
  const current = new Map();
  for (const page of pages) for (const visit of page.visits) current.set(visit.nodeId, visit);
  for (const node of view.nodes) {
    const own = view.layers.some(layer => layer.ids.has(node.id));
    node.visit = own ? current.get(node.id) : node.history.findLast(visit =>
      pages.every(page => page.before.includes(visit) || page.after.includes(visit)));
    if (node.visit) current.set(node.id, node.visit);
  }
  for (const edge of view.edges) {
    const owner = view.layers.find(layer => layer.ids.has(edge.source) || layer.ids.has(edge.target));
    edge.used = owner ? owner.pages[owner.index].edges.has(edge.id)
      : current.get(edge.source)?.edge?.edge_id === edge.id;
    edge.hidden = owner?.kind === 'loop' && edge.normal && !edge.used;
  }
}
