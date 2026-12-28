import {archivedEntityLabels, displayEntityName} from './replay-labels.js';
import { SCENE_PHASE } from '../graph/execution-graph.js';
import {createCollisionColors} from '../../geometry/collision-colors.js';
import {createGeometryReplay} from './replay-cloud.js';

export function collisionStages(events) {
  const completed = new Map(events.filter(event => event.kind === 'skill_complete'
    && event.invocation_id && event.data?.status === 'success' && SCENE_PHASE.includes(event.title))
    .map(event => [event.invocation_id, event.data.result]));
  const starts = new Map();
  let node = null;
  const stages = [];
  for (const event of events) {
    if (event.kind === 'policy_node_started') node = event.data;
    if (event.kind === 'skill_start' && event.invocation_id && SCENE_PHASE.includes(event.title)) {
      starts.set(event.invocation_id, {...event.data.arguments, policy_node: node});
    }
    if (event.kind !== 'collision_scene_archived' || !event.data?.snapshot_artifact || event.data.status !== 'available') continue;
    const result = completed.get(event.invocation_id);
    if (!result?.scene_token || result.scene_token !== event.data.scene_token
        || result.observation_id !== event.data.observation_id || result.coverage?.objects_complete === false) continue;
    // Old recordings already contain exact build arguments; do not guess from colors or timing.
    const args = starts.get(event.invocation_id);
    const context = event.data.stage_context ?? args ?? {};
    const selected = context.selected_instance_id
      ?? (context.bind_target || context.exclusion_state === 'selected' ? event.data.target_id : null);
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
  return [origin, camera, revision && `v${revision}`].filter(Boolean).join(' · ');
}

export function createReplay(panel, events, load) {
  const labels = archivedEntityLabels(events);
  const colorFor = createCollisionColors();
  return createGeometryReplay(panel, {
    stages: collisionStages(events),
    empty: '该实验缺少已归档的空间记忆。',
    label(event, index) {
      const context = event.data.stage_context;
      const target = context.selected_instance_id;
      const returnCapture = context.input_source === 'synchronized_rgbd';
      const scope = context.world_semantics === 'all_entities_and_head' ? '全部有效实体与头部深度' : '历史快照';
      const purpose = returnCapture ? '空手回位'
        : {return_observe_v1: '空手回位', unpack_v1: '拆包就位'}[context.policy_node?.template_id];
      const name = target ? '抓取 ' + displayEntityName(target, context.object_labels, displayEntityName(target, labels))
        : purpose ?? '未绑定目标';
      return `阶段 ${index + 1} · ${event.t_s.toFixed(2)} 秒 · ${scope} · ${name}`;
    },
    async readStage(event) {
      const snapshot = await loadCollisionStage(event, load);
      const context = {...event.data.stage_context, ...snapshot.stage_context};
      const stageLabels = new Map(labels);
      for (const [id, label] of Object.entries(context.object_labels ?? {})) stageLabels.set(id, label);
      const name = (id, fallback) => displayEntityName(id, stageLabels, fallback);
      const layers = [...Object.values(snapshot.mesh_layers ?? {}),
        ...(snapshot.cuboid_layers ?? []), ...(snapshot.voxel_layers ?? [])];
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
        const label = layer.name === 'workspace_environment' ? '工作空间匿名几何'
          : layer.role === 'measured_table' ? '桌面' : name(layer.instance_id, layer.asset_id ?? layer.name ?? '未知物体');
        const collision = layer.enabled === true ? '' : layer.enabled === false ? '已停用' : '未归档开关状态';
        const color = voxel ? (layer.enabled ? (layer.role === 'background' ? '#4bdcca' : '#ffb05c') : '#8a92a3') : colorFor(layer);
        const source = layerSource(layer, context, snapshot);
        return {name: layer.name, label: [label, type, source, collision].filter(Boolean).join(' · '), color, enabled: layer.enabled};
      });
      for (const voxel of snapshot.voxel_layers ?? []) {
        controls.push({name: voxel.name + ':esdf-bounds', label: 'ESDF 存储范围', visible: false,
          color: controls.find(control => control.name === voxel.name).color});
      }
      return {collisionScene: snapshot, collisionColor: colorFor, status, details, layers: controls};
    },
  });
}
