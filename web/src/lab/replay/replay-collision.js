import {archivedEntityLabels, displayEntityName} from './replay-labels.js';
import { stamp } from './replay-timing.js';
import { collisionStages } from './replay-story.js';
import {createCollisionColors} from '../../geometry/collision-colors.js';
import {createGeometryReplay} from './replay-cloud.js';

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

function layerType(layer) {
  if (layer.geometry_source === 'container_occupancy') return '盒体保守占据';
  if (Array.isArray(layer.surface_centers_world_m)) return 'TSDF / ESDF';
  if (layer.asset_id) return 'CAD';
  if (['single_view_depth_obb', 'observed_obb'].includes(layer.geometry_source)) return 'OBB';
  return 'Cuboid';
}

function layerSource(layer, context, snapshot) {
  const id = layer.instance_id ?? layer.name?.split('::')[1];
  const source = context.geometry_sources?.[id];
  if (layer.geometry_source === 'container_occupancy') {
    const container = layer.container_id ?? source?.occupancy?.container_id;
    return [container && '盒体 #' + container, '本件位姿未测', '仅供避障'].filter(Boolean).join(' · ');
  }
  const frame = layer.observation_id ?? source?.observation_id;
  if (!frame || !snapshot.observation_id) return '';
  const camera = {'3': '头部', '2': '左腕', '1': '右腕'}[layer.camera_id ?? source?.camera_id];
  const origin = frame === snapshot.observation_id ? '本帧'
    : source?.position_invalidated ? '历史记录，原位姿已失效'
    : source?.tracking_lost ? '跟踪丢失，沿用历史' : '历史实测';
  const revision = source?.measurement_revision;
  return [origin, camera, revision && `测量 v${revision}`].filter(Boolean).join(' · ');
}

function renderAssembly(panel, stage, rows) {
  const {collisionScene: snapshot, layers, captureTime} = stage;
  const mapping = snapshot.mapping_diagnostics?.workspace_mapping;
  const create = (tag, text) => {
    const node = panel.ownerDocument.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  const presets = create('div');
  presets.className = 'assembly-views';
  const entities = create('ul'), depth = create('ul');
  const controls = [];
  rows.forEach((row, i) => {
    const layer = layers[i];
    const input = row.querySelector('input');
    if (layer.source) row.querySelector('label').append(create('small', layer.source));
    if (layer.group) controls.push({input, group:layer.group});
    (layer.group === 'entity' ? entities : depth).append(row);
  });
  function reflectSelection() {
    for (const button of presets.children) {
      const match = controls.every(({input, group}) => input.checked === (button.value === 'all' || button.value === group));
      button.setAttribute('aria-pressed', String(match));
    }
  }
  for (const [value, label] of [['entity', '实体层'], ['depth', '匿名层'], ['all', '组装结果']]) {
    const button = create('button', label);
    button.value = value;
    button.disabled = value !== 'all' && !controls.some(control => control.group === value);
    button.onclick = () => {
      for (const {input, group} of controls) {
        if (input.checked !== (value === 'all' || group === value)) input.click();
      }
    };
    presets.append(button);
  }
  reflectSelection();
  entities.onchange = depth.onchange = reflectSelection;
  const revision = stage.details.database_revision;
  const heading = create('h3', '物体记忆');
  heading.append(create('small', [revision != null && '数据库 v' + revision, entities.childElementCount + ' 个实体'].filter(Boolean).join(' · ')));
  panel.append(presets, heading, entities);
  const headOnly = mapping?.camera_ids?.join() === '3';
  const source = create('h3', headOnly ? '＋ 头部深度' : '＋ 环境深度');
  const filtered = mapping?.depth_filter === 'robot_and_registered_models';
  if (Number.isFinite(captureTime)) source.append(create('small', '观测 ' + stamp(captureTime)));
  panel.append(source);
  const pixels = mapping?.head_depth_pixels;
  if (headOnly && pixels && Number.isFinite(pixels.anonymous)) {
    const count = n => n.toLocaleString('zh-CN');
    const values = create('dl');
    for (const [label, value] of [[filtered ? '去除本体后工作区有效像素' : '工作区有效像素', pixels.valid_in_workspace], ['归属已有模型', pixels.assigned_to_models],
        ['剔除边缘噪点', pixels.unsupported_head_edge_returns], ['匿名深度像素', pixels.anonymous]]) {
      if (Number.isFinite(value)) values.append(create('dt', label), create('dd', count(value)));
    }
    panel.append(values);
  }
  if (mapping?.esdf_update === 'recompute_from_current_head_tsdf') {
    const size = meters => Number.isFinite(meters) ? ' ' + Math.round(meters * 1000) + ' mm' : '';
    const steps = ['TSDF' + size(mapping.tsdf_voxel_size_m)];
    if (mapping.cleared_tsdf_cells_by_model) steps.push('实体去重');
    steps.push('重算 ESDF' + size(mapping.esdf_voxel_size_m));
    panel.append(create('p', steps.join(' → ')));
  }
  panel.append(depth);
}

export function createReplay(panel, events, load, observationId) {
  const labels = archivedEntityLabels(events);
  const identityColor = createCollisionColors();
  const palette = {pink:'#fa8ebf', blue:'#65b5fa', black:'#8c91a1', white:'#dce4ee'};
  const stages = collisionStages(events);
  return createGeometryReplay(panel, {
    stages, initialIndex: stages.findIndex(event => event.data.observation_id === observationId),
    renderLayers: renderAssembly,
    empty: '该实验缺少已归档的空间记忆。',
    label(event, index) {
      const context = event.data.stage_context;
      const target = context.selected_instance_id;
      const returnCapture = context.input_source === 'synchronized_rgbd';
      const purpose = returnCapture ? '空手回位'
        : {return_observe_v1: '空手回位', unpack_v1: '拆包就位'}[context.policy_node?.template_id];
      const name = target ? '抓取 ' + displayEntityName(target, context.object_labels, displayEntityName(target, labels))
        : purpose ?? '未绑定目标';
      return `阶段 ${index + 1} · ${event.t_s.toFixed(2)} 秒 · ${name}`;
    },
    async readStage(event) {
      const snapshot = await loadCollisionStage(event, load);
      const context = {...event.data.stage_context, ...snapshot.stage_context};
      const stageLabels = new Map(labels);
      for (const [id, label] of Object.entries(context.object_labels ?? {})) stageLabels.set(id, label);
      const name = (id, fallback) => displayEntityName(id, stageLabels, fallback);
      const entities = [...Object.values(snapshot.mesh_layers ?? {}), ...(snapshot.cuboid_layers ?? [])];
      entities.sort((a,b) => Number(a.instance_id) - Number(b.instance_id));
      const layers = entities.concat(snapshot.voxel_layers ?? []);
      const captureTime = events.find(e => e.kind === 'observation_recorded'
        && e.data.observation_id === snapshot.observation_id)?.t_s;
      const memory = events.findLast(e => e.kind === 'objects_snapshot' && e.id < event.id)?.data.temporal_memory?.entities;
      function colorFor(layer) {
        if (layer.geometry_source === 'container_occupancy') return '#e7af65';
        return palette[memory?.[layer.instance_id]?.color] ?? identityColor(layer);
      }
      const target = context.selected_instance_id;
      const status = layers.some(layer => layer.enabled === false) ? '虚线表示已停用的碰撞层' : '';
      const details = {
        scene_token: snapshot.scene_token, observation_id: snapshot.observation_id,
        database_revision: context.database_revision, request_hash: context.request_hash,
        generation: snapshot.generation, exclusion_state: context.exclusion_state, selected_instance_id: target,
        objects: layers.map(layer => ({name: name(layer.instance_id), id: layer.instance_id ?? layer.name,
          geometry: layerType(layer), model: layer.asset_id, source: layerSource(layer, context, snapshot),
          observation_id: layer.observation_id, capture_time_s: layer.capture_time_s,
          camera_id: layer.camera_id, mesh_sha256: layer.mesh_sha256, enabled: layer.enabled})),
        geometry_sources: context.geometry_sources,
      };
      const controls = layers.map(layer => {
        const voxel = Array.isArray(layer.surface_centers_world_m);
        const type = layerType(layer);
        const id = layer.instance_id;
        const title = layer.role === 'measured_table' ? '桌面' : name(id, layer.asset_id ?? layer.name);
        const label = voxel ? '匿名表面 · ' + layer.surface_centers_world_m.length.toLocaleString('zh-CN') + ' 个预览体素'
          : [id && '#' + id, title, type].filter(Boolean).join('  ');
        const collision = layer.enabled === true ? '' : layer.enabled === false ? '已停用' : '未归档开关状态';
        const color = voxel ? (layer.enabled ? (layer.role === 'background' ? '#4bdcca' : '#ffb05c') : '#8a92a3') : colorFor(layer);
        const source = [!voxel && layerSource(layer, context, snapshot), collision].filter(Boolean).join(' · ');
        return {name: layer.name, label, source, group: voxel ? 'depth' : 'entity', color, enabled: layer.enabled};
      });
      for (const voxel of snapshot.voxel_layers ?? []) {
        controls.push({name: voxel.name + ':esdf-bounds', label: 'ESDF 存储范围', visible: false,
          color: controls.find(control => control.name === voxel.name).color});
      }
      return {collisionScene: snapshot, collisionColor: colorFor, captureTime, status, details, layers: controls};
    },
  });
}
