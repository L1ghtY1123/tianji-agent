import * as THREE from 'three';
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';

import {createGeometryReplay} from './replay-cloud.js';
import {archivedEntityLabels, displayEntityName} from './replay-labels.js';

// A measured release must follow this invocation's completed descent.
export function attachmentStages(events) {
  const stages = [];
  let request, attachment, plan, arrived, measured;
  for (const event of events) {
    const {kind, title, data} = event;
    if (kind === 'algorithm_start' && title === 'prepare_carrying') {
      request = event;
      attachment = plan = arrived = measured = null;
    }
    if (kind === 'algorithm_complete' && title === 'prepare_carrying'
        && request && request.data.call_id === data.call_id && data.result?.attached === true) {
      attachment = event;
      stages.push({t_s: event.t_s, phase: '抬升后实测', request, attachment});
    }
    if (!attachment) continue;
    const held = attachment.data.result;
    if (kind === 'skill_complete' && title === 'plan_place'
        && data.result?.target_id === held.instance_id && data.result.arm === held.arm
        && data.result.scene_token === held.scene_token && data.result.generation === held.generation
        && data.result.observation_id === held.observation_id) {
      plan = event;
      stages.push({t_s: event.t_s, phase: '放置目标', request, attachment, plan});
    }
    if (kind === 'execution_stage_complete' && title === 'place_sequence'
        && data.arm === held.arm && data.generation === held.generation) arrived = event.invocation_id;
    if (kind === 'algorithm_start' && title === 'validate_execution' && arrived && arrived === event.invocation_id
        && data.args?.[3] === 'open' && data.args[1] === held.arm && data.args[2]?.scene_token === held.scene_token
        && data.args[0]?.generation === held.generation && data.args[0].observation_id === held.observation_id
        && data.args[5]?.instance_id === held.instance_id && data.args[5]?.owner_id === held.carrying_owner_id) {
      measured = {t_s: event.t_s, phase: '松爪前实测', request, attachment, plan, opening: event};
      stages.push(measured);
      arrived = null;
    }
    if (kind === 'algorithm_complete' && measured && data.call_id === measured.opening.data.call_id
        && data.result?.scene_token === held.scene_token && data.result.collision_free) {
      measured.contact = data.result.release_contact?.first_contact;
    }
    if (kind === 'algorithm_error' && measured && data.call_id === measured.opening.data.call_id
        && data.details?.scene_token === held.scene_token) {
      const hit = data.details.first_world_collision;
      if (hit?.link === 'jev_carried_object_' + held.arm) measured.hit = hit;
    }
    if (kind === 'algorithm_complete' && ['detach_carrying', 'clear_carrying'].includes(title)) attachment = null;
  }
  return stages;
}

const vector = (row, size) => Array.isArray(row) && row.length === size && row.every(Number.isFinite);
const mm = value => (value * 1000).toFixed(3) + ' mm';

export async function loadAttachment(stage, load) {
  // Event summaries truncate longer arrays. Read the original fit and tool geometry for this call.
  const [input, output] = await Promise.all([load(stage.request.artifact), load(stage.attachment.artifact)]);
  const [snapshot, arm, scene, binding] = input.args;
  const held = output.result;
  if (input.call_id !== output.call_id || output.call_id !== stage.attachment.data.call_id
      || held.arm !== arm || held.instance_id !== binding.instance_id || held.carrying_owner_id !== binding.owner_id
      || held.scene_token !== scene.scene_token || held.generation !== snapshot.generation
      || held.observation_id !== snapshot.observation_id || binding.frame !== 'gripper_front') {
    throw new Error('Attachment 回执与本次取件不匹配');
  }
  const goal = stage.plan?.data.result.goal;
  const pose = stage.opening ? stage.opening.data.args[0].arms[arm].tcp
    : goal ? goal.T_world_tcp : snapshot.arms[arm].tcp;
  const spheres = held.attachment_spheres_tool_m;
  if (!Array.isArray(pose) || pose.length !== 4 || !pose.every(row => vector(row, 4))
      || !Array.isArray(spheres) || !spheres.length || !spheres.every(row => vector(row, 4) && row[3] > 0)) {
    throw new Error('该阶段缺少 Attachment 碰撞球或 TCP 位姿记录');
  }
  const tcp = new THREE.Matrix4().set(...pose.flat());
  const world = ([x, y, z]) => new THREE.Vector3(x, y, z).applyMatrix4(tcp);
  const reference = goal?.release_reference;
  const plane = reference?.support_plane_world;
  const support = vector(plane, 4) ? new THREE.Plane(new THREE.Vector3(...plane), plane[3]).normalize() : null;
  const hit = stage.hit ?? stage.contact;
  const hitLabel = stage.hit ? '首个报错球' : '允许接触球';
  const rows = spheres.map(sphere => [...world(sphere).toArray(), sphere[3]]);
  const hitIndex = vector(hit?.sphere_world_m, 4) ? rows.findIndex(row => row.every((v, i) => Math.abs(v - hit.sphere_world_m[i]) < 1e-6)) : -1;
  const layers = [], objects = [];
  function add(name, label, color, object) {
    object.name = name;
    objects.push(object);
    layers.push({name, label, color});
  }
  const group = new THREE.Group();
  const amber = '#ffb65c', highlight = stage.hit ? '#ff555f' : '#73dfb2', cyan = '#5bd9f0';
  let minGap = Infinity;
  for (const [i, row] of rows.entries()) {
    const center = new THREE.Vector3(...row);
    const radius = row[3];
    if (support) minGap = Math.min(minGap, support.distanceToPoint(center) - radius);
    const marked = i === hitIndex;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(radius, 32, 20),
      new THREE.MeshBasicMaterial({color: marked ? highlight : amber, transparent: true,
        opacity: marked ? .52 : .16, depthWrite: false}));
    ball.position.copy(center);
    const grid = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 10),
      new THREE.MeshBasicMaterial({color: marked ? highlight : amber, wireframe: true,
        transparent: true, opacity: marked ? .94 : .24, depthWrite: false}));
    ball.add(grid);
    if (marked) add('hit', hitLabel + ' #' + hit.sphere_index, highlight, ball);
    else group.add(ball);
  }
  if (group.children.length) add('spheres', '碰撞球 × ' + group.children.length, amber, group);
  const points = binding.points_tool_m.map(world);
  if (held.attachment_geometry.geometry_source === 'single_view_depth_obb') {
    const hull = new ConvexGeometry(points);
    add('model', '实测 OBB', cyan, new THREE.LineSegments(new THREE.EdgesGeometry(hull),
      new THREE.LineBasicMaterial({color: cyan})));
    hull.dispose();
  } else {
    add('model', '抓取前实测点', cyan, new THREE.Points(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.PointsMaterial({color: cyan, size: .0016})));
  }
  const axes = new THREE.AxesHelper(.05);
  axes.applyMatrix4(tcp);
  add('tcp', '指端坐标轴', '#e5edf6', axes);
  if (support) {
    const surface = new THREE.GridHelper(.24, 12, '#cee1f6', '#65859d');
    surface.position.copy(support.projectPoint(world([0, 0, 0]), new THREE.Vector3()));
    surface.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), support.normal);
    add('support', '支撑面 · 每格 20 mm', '#a5c6de', surface);
  }
  const status = [rows.length + ' 个碰撞球', 'TCP Z ' + mm(pose[2][3])];
  if (stage.opening && support && reference.orientation_policy === 'pink_left_bin_to_a') {
    status.push('目标净距 ' + mm(reference.support_clearance_m));
  }
  if (support) status.push('最小法向净距 ' + mm(minGap));
  if (hitIndex >= 0) status.push('#' + hit.sphere_index + ' 半径 ' + mm(hit.sphere_world_m[3]));
  return {objects, layers, status: status.join(' · '), details: {
    scene_token: held.scene_token, observation_id: held.observation_id, generation: held.generation,
    arm, instance_id: held.instance_id, geometry_source: held.attachment_geometry.geometry_source,
    T_world_tcp: pose, support_plane_world: plane, first_world_collision: stage.hit, permitted_contact: stage.contact,
    spheres_world_m: rows, attachment_spheres_tool_m: spheres,
  }};
}

export function createReplay(panel, events, load) {
  const labels = archivedEntityLabels(events);
  const stages = attachmentStages(events);
  return createGeometryReplay(panel, {
    stages, initialIndex: stages.findIndex(stage => stage.hit),
    empty: '该实验没有已确认的 Attachment 记录。',
    label(event) {
      const held = event.attachment.data.result;
      const name = displayEntityName(held.instance_id, labels, '');
      return [event.t_s.toFixed(2) + ' 秒', held.arm + ' 臂 #' + held.instance_id, name, event.phase,
        event.hit && '碰撞 #' + event.hit.sphere_index].filter(Boolean).join(' · ');
    },
    readStage: event => loadAttachment(event, load),
  });
}
