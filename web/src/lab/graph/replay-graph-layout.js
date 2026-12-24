// Follow the archived edges from the entry. A branch that ends immediately
// (e.g. already at the view pose) must not displace the rest of the route.
export const NODE_WIDTH = 118;
const STEP = 150, ROW_GAP = 62, HEIGHT = 54;
const INSET = 14, HEADER = 44;
const depth = layer => Math.min(24, 10 * (layer.pages.length - 1));
const COLUMNS = 8;
const EXITS = ['failure', 'unknown'];

export function layoutGraph(scope) {
  const nodes = new Map(scope.nodes.map(node => [node.id, node]));
  const exits = scope.nodes.filter(node => node.type === 'end' && EXITS.includes(node.status))
    .sort((a, b) => EXITS.indexOf(a.status) - EXITS.indexOf(b.status));
  const seen = new Set(exits.map(node => node.id)), order = [];
  const pending = [...(scope.entries ?? [scope.entry])].reverse();
  const priority = edge => nodes.get(edge.target)?.type === 'end' ? 2 : edge.on === 'success' ? 0 : 1;
  while (pending.length) {
    const id = pending.pop();
    if (seen.has(id) || !nodes.has(id)) continue;
    seen.add(id);
    order.push(nodes.get(id));
    const next = scope.edges.filter(edge => edge.source === id && edge.normal);
    for (const edge of next.sort((a, b) => priority(b) - priority(a))) pending.push(edge.target);
  }
  order.push(...scope.nodes.filter(node => !seen.has(node.id)));

  const layers = scope.layers ?? [];
  const whole = layers.find(layer => layer.kind === 'call');
  const loops = layers.filter(layer => layer.kind === 'loop');
  const positions = new Map(), routes = new Map(), frames = new Map();
  const rows = [];
  let row, number = 0;
  for (const node of order) {
    if (positions.has(node.id)) continue;
    const loop = loops.find(layer => layer.ids.has(node.id));
    const block = loop ? [...loop.ids].map(id => nodes.get(id)) : [node];
    // Keep a loop together. In transfer scopes start grasp and placement on new lines.
    if (!row || row.columns + block.length > COLUMNS || (order.length > COLUMNS && row.columns >= 3 &&
        ['generate_grasps', 'plan_place', 'verify_task_completion'].includes(node.skill))) {
      row = {columns: 0, x: 16, height: HEIGHT, depth: 0};
      rows.push(row);
    }
    if (loop) {
      row.x += INSET;
      row.depth = Math.max(row.depth, depth(loop));
      frames.set(loop, {x: row.x - INSET, width: (block.length - 1) * STEP + NODE_WIDTH + 2 * INSET,
        depth: depth(loop)});
    }
    for (const item of block) {
      row.height = Math.max(row.height, HEIGHT + 18 * (item.noteCount - 1));
      positions.set(item.id, {number: ++number, row: rows.length - 1, x: row.x, width: NODE_WIDTH});
      row.x += STEP;
      row.columns++;
    }
    if (loop) row.x += INSET + depth(loop);
  }
  let y = whole ? HEADER + 12 : 24;
  for (const line of rows) {
    line.top = y;
    line.y = y + (line.depth ? HEADER : 0);
    line.bottom = line.y + line.height + (line.depth ? INSET + line.depth : 0);
    y = line.bottom + ROW_GAP;
  }
  for (const p of positions.values()) {
    p.y = rows[p.row].y;
    p.height = rows[p.row].height;
  }
  for (const [loop, frame] of frames) {
    const line = rows[positions.get(loop.ids.values().next().value).row];
    frame.y = line.top;
    frame.height = HEADER + line.height + INSET;
  }
  const exitX = Math.max(STEP + 16, ...rows.map(line => line.x)) + 18;
  const height = Math.max(y - ROW_GAP + 32, exits.length * 42 + 24);
  const width = exits.length ? exitX + 106 : exitX - 30;
  if (whole) frames.set(whole, {x: 3, y: 4, width: width - 6, height: height - 8, depth: depth(whole)});
  for (const [index, node] of exits.entries()) {
    positions.set(node.id, {number: number + index + 1, exit: index, x: exitX,
      y: (height - exits.length * 42) / 2 + index * 42 + 4, width: 90, height: 34});
  }
  for (const edge of scope.edges) {
    const a = positions.get(edge.source), b = positions.get(edge.target);
    if (!a || !b) continue; // Cross-panel edges are links to the other panel.
    const sx = a.x + a.width, sy = a.y + a.height / 2, ty = b.y + b.height / 2;
    const tx = b.x + b.width / 2;
    if (b.exit != null) {
      // Bundled exits keep each source addressable without a fan of crossing diagonals.
      const x = a.x + a.width / 2 + (b.exit ? -7 : 7);
      const y = rows[a.row].bottom + 10 + b.exit * 11, trunk = exitX - 30 + b.exit * 13;
      routes.set(edge.id, {d: `M${x} ${a.y + a.height} V${y} H${trunk} V${ty} H${b.x - 2}`, exit: true});
    } else if (a.row === b.row && b.number === a.number + 1) {
      routes.set(edge.id, {d: `M${sx} ${sy} H${b.x - 2}`, x: (sx + b.x) / 2, y: sy - 8});
    } else if (b.row === a.row + 1) {
      const y = rows[b.row].top - 28;
      const adjacent = edge.on !== 'empty' && b.number === a.number + 1;
      const start = adjacent ? sx + 14 : sx - 20;
      const from = adjacent ? `M${sx} ${sy} H${start}` : `M${start} ${a.y + a.height}`;
      const long = edge.on === 'empty' && Math.abs(start - tx) > 100;
      routes.set(edge.id, {d: `${from} V${y} H${tx} V${b.y - 2}`, long,
        x: long ? start + Math.sign(tx - start) * 34 : start, y: y + (long ? 18 : 6)});
    } else {
      const x = a.x + a.width / 2, y = rows[a.row].top - 16, end = tx + (a === b ? 30 : 0);
      const side = a.row === b.row ? '' : `H6 V${rows[b.row].top - 16}`;
      routes.set(edge.id, {d: `M${x} ${a.y} V${y} ${side} H${end} V${b.y - 2}`,
        x: a.row === b.row ? (x + end) / 2 : x, y: y + 5});
    }
  }
  const offset = whole ? depth(whole) : 0;
  return {positions, frames, routes, width: width + offset, height: height + offset};
}
