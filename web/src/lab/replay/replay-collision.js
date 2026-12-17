import {archivedEntityLabels, displayEntityName} from './replay-labels.js';
import {createCollisionColors} from '../../geometry/collision-colors.js';
import { createReplayCloud } from './replay-cloud.js';

export function collisionStages(events) {
  const starts = new Map();
  let node = null;
  const stages = [];
  for (const event of events) {
    if (event.kind === 'policy_node_started') node = event.data;
    if (event.kind === 'skill_start' && ['global_map', 'local_map', 'build_scene'].includes(event.title) && event.invocation_id) {
      starts.set(event.invocation_id, {...event.data.arguments, policy_node: node});
    }
    if (event.kind !== 'collision_scene_archived' || !event.data?.snapshot_artifact) continue;
    // Old recordings already contain exact build arguments; do not guess from colors or timing.
    const args = starts.get(event.invocation_id);
    const context = event.data.stage_context ?? args ?? {};
    const selected = context.selected_instance_id ?? (context.exclusion_state === 'selected' ? event.data.target_id : null);
    stages.push({...event, data: {...event.data, stage_context: {...context, selected_instance_id: selected}}});
  }
  return stages;
}

export async function loadCollisionStage(event, load) {
  const snapshot = await load(event.data.snapshot_artifact);
  if (snapshot.status !== 'available') throw new Error(`该版本空间记忆不可用，${snapshot.reason ?? '未记录原因'}`);
  for (const key of ['scene_token', 'observation_id']) {
    if (snapshot[key] !== event.data[key]) throw new Error('空间记忆与事件版本不一致');
  }
  const assets = new Map();
  const layers = await Promise.all(Object.entries(snapshot.mesh_layers ?? {}).map(async ([name, layer]) => {
    if (!/^collision\/assets\/v1-[a-f0-9]{64}\.json$/.test(layer.mesh_artifact)) throw new Error('无效 CAD 归档路径');
    if (!assets.has(layer.mesh_artifact)) assets.set(layer.mesh_artifact, load(layer.mesh_artifact));
    const mesh = await assets.get(layer.mesh_artifact);
    if (!Array.isArray(mesh.vertices_local_m) || !Array.isArray(mesh.faces)) throw new Error('CAD 归档网格缺失');
    return [name, {...layer, vertices_local_m: mesh.vertices_local_m, faces: mesh.faces}];
  }));
  return {...snapshot, mesh_layers: Object.fromEntries(layers)};
}

export function selectedCollisionStatus(layers, id) {
  const target = layers.filter(layer => layer.instance_id === id);
  if (!target.length) return '未归档目标图层';
  if (target.every(layer => layer.enabled === true)) return '参与环境碰撞';
  if (target.every(layer => layer.enabled === false)) return '环境图层已排除';
  return '各图层状态见下方图例';
}

export function createCollisionReplay(root, {load}) {
  const document = root.ownerDocument;
  const byId = id => root.querySelector(`[data-id="${id}"]`);
  const select = byId('collision-stage');
  const status = byId('collision-status');
  const container = byId('collision-preview');
  const entities = byId('collision-entities');
  let stages = [], viewer = null, version = 0, colorFor = createCollisionColors(), labels = new Map();
  const details = root.querySelector('[data-id="collision-details"] pre');
  async function show() {
    const current = ++version;
    viewer?.dispose(); viewer = null;
    entities.replaceChildren();
    if (details) details.textContent = '';
    const event = stages[Number(select.value)];
    if (!event) { status.textContent = '该实验缺少已归档的空间记忆。'; return; }
    status.textContent = '正在读取空间记忆…';
    try {
      const snapshot = await loadCollisionStage(event, load);
      if (current !== version) return;
      viewer = createReplayCloud(container, {collisionScene: snapshot, collisionColor: colorFor});
      const context = {...event.data.stage_context, ...snapshot.stage_context};
      const stageLabels = new Map(labels);
      for (const [id, label] of Object.entries(context.object_labels ?? {})) stageLabels.set(id, label);
      const name = (id, fallback) => displayEntityName(id, stageLabels, fallback);
      const layers = [...Object.values(snapshot.mesh_layers ?? {}),
        ...(snapshot.cuboid_layers ?? []), ...(snapshot.voxel_layers ?? [])];
      const scope = {global: '全局更新', local: '局部更新'}[context.scope] ?? '更新范围未归档';
      const target = context.selected_instance_id;
      status.textContent = [
        `${event.t_s.toFixed(1)} 秒 · ${scope}`,
        target ? `抓取目标 ${name(target)} · ${selectedCollisionStatus(layers, target)}` : null,
        '虚线表示环境图层已排除，大线框表示 ESDF 存储范围。',
      ].filter(Boolean).join('\n');
      if (details) details.textContent = JSON.stringify({
        scene_token: snapshot.scene_token, observation_id: snapshot.observation_id,
        generation: snapshot.generation, exclusion_state: context.exclusion_state, selected_instance_id: target,
        objects: layers
          .map(layer => ({name: name(layer.instance_id), id: layer.instance_id ?? layer.name,
            geometry: layer.geometry_source, enabled: layer.enabled})),
      }, null, 2);
      for (const layer of layers) {
        const row = document.createElement('li');
        const voxel = Array.isArray(layer.surface_centers_world_m);
        const type = voxel ? 'TSDF / ESDF' : layer.geometry_source === 'observed_obb' ? 'OBB' : layer.asset_id ? 'CAD' : 'CUBOID';
        const label = layer.name === 'workspace_environment' ? '工作空间匿名几何'
          : name(layer.instance_id, layer.role === 'measured_table' ? '桌面' : layer.asset_id ?? layer.name ?? '未知物体');
        const collision = layer.enabled === true ? '参与环境碰撞' : layer.enabled === false ? '环境图层已排除' : '未归档开关状态';
        row.textContent = `${label} · ${type} · ${collision}`;
        const color = voxel ? (layer.enabled ? (layer.role === 'background' ? '#4bdcca' : '#ffb05c') : '#8a92a3') : colorFor(layer);
        const swatch = document.createElement('i'); swatch.className = 'collision-swatch'; swatch.style.color = color;
        if (layer.enabled) swatch.style.background = color; else swatch.style.borderStyle = 'dashed';
        const toggle = document.createElement('input');
        toggle.type = 'checkbox'; toggle.checked = true;
        toggle.setAttribute('aria-label', '显示' + label);
        toggle.addEventListener('change', () => viewer?.setLayerVisible(layer.name, toggle.checked));
        row.prepend(toggle, swatch);
        entities.append(row);
      }
    } catch (error) { if (current === version) status.textContent = error.message; }
  }
  select.addEventListener('change', show);
  return {
    update(events) {
      stages = collisionStages(events);
      labels = archivedEntityLabels(events);
      colorFor = createCollisionColors();
      select.replaceChildren();
      for (const [index, event] of stages.entries()) {
        const option = document.createElement('option');
        option.value = String(index);
        const context = event.data.stage_context;
        const target = context.selected_instance_id;
        const scope = {global: '全局更新', local: '局部更新'}[context.scope] ?? '范围未归档';
        const label = target ? displayEntityName(target, context.object_labels, displayEntityName(target, labels)) : '观测或运动准备';
        option.textContent = `阶段 ${index + 1} · ${event.t_s.toFixed(2)} 秒 · ${scope} · ${label}`;
        select.append(option);
      }
      select.disabled = !stages.length;
      select.value = '0';
      return show();
    },
    dispose() {
      version++;
      select.removeEventListener('change', show);
      viewer?.dispose(); viewer = null;
    },
  };
}
