import * as THREE from 'three';
import {createCollisionColors} from './collision-colors.js';
const defaultCollisionColor = createCollisionColors();
function poseObject(object, pose) {
  object.position.set(...pose.slice(0, 3));
  object.quaternion.set(pose[4], pose[5], pose[6], pose[3]);
}

export function addCollisionLayers(object, scene, colorFor = defaultCollisionColor) {
  for (const layer of scene.voxel_layers) {
    const color = layer.enabled ? (layer.role === 'background' ? '#4bdcca' : '#ffb05c') : '#8a92a3';
    const voxels = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: layer.enabled ? .72 : .22, depthWrite: false }),
      layer.surface_centers_world_m.length);
    voxels.name = layer.name;
    voxels.userData = { provenance: layer.provenance, enabled: layer.enabled, esdf: layer.esdf };
    const transform = new THREE.Matrix4();
    const scale = new THREE.Vector3().setScalar(layer.surface_voxel_size_m);
    for (const [row, point] of layer.surface_centers_world_m.entries()) {
      transform.compose(new THREE.Vector3(...point), new THREE.Quaternion(), scale);
      voxels.setMatrixAt(row, transform);
    }
    voxels.instanceMatrix.needsUpdate = true;
    object.add(voxels);
    const box = new THREE.BoxGeometry(...layer.dims_m);
    const bounds = new THREE.LineSegments(new THREE.EdgesGeometry(box),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: .2 }));
    box.dispose();
    bounds.name = `${layer.name}:esdf-bounds`;
    poseObject(bounds, layer.pose_wxyz);
    object.add(bounds);
  }
  function addShape(geometry, layer, pose) {
    const color = colorFor(layer);
    if (layer.enabled) {
      const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
        color, side: THREE.DoubleSide, toneMapped: false, transparent: true,
        opacity: layer.role === 'measured_table' ? .18 : .48, depthWrite: false}));
      mesh.name = layer.name;
      mesh.userData = {geometrySource: layer.geometry_source ?? layer.role,
        instanceId: layer.instance_id, assetId: layer.asset_id, enabled: true,
        observationId: layer.observation_id, generation: layer.generation};
      poseObject(mesh, pose); object.add(mesh);
    }
    const outline = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 24),
      layer.enabled ? new THREE.LineBasicMaterial({color, transparent: true, opacity: .8})
        : new THREE.LineDashedMaterial({color, dashSize: .012, gapSize: .006, depthTest: false}));
    outline.name = `${layer.name}:outline`;
    outline.userData.enabled = layer.enabled;
    outline.computeLineDistances(); poseObject(outline, pose); object.add(outline);
    if (!layer.enabled) geometry.dispose();
  }
  for (const layer of Object.values(scene.mesh_layers ?? {})) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(layer.vertices_local_m.flat(), 3));
    geometry.setIndex(layer.faces.flat());
    addShape(geometry, layer, layer.pose_wxyz);
  }
  for (const layer of scene.cuboid_layers ?? []) {
    addShape(new THREE.BoxGeometry(...layer.model.dims), layer, layer.model.pose);
  }
  const table = scene.table;
  if (!table) return;
  const tableAlreadyRendered = scene.cuboid_layers?.some(layer => layer.role === 'measured_table' &&
    ['pose', 'dims'].every(key => layer.model[key].every((value, index) => value === table.model[key][index])));
  if (!tableAlreadyRendered) {
    addShape(new THREE.BoxGeometry(...table.model.dims), {...table, role: 'measured_table'}, table.model.pose);
  }
  const plane = table.support_plane;
  if (plane?.observed_polygon_xy_m?.length >= 3) {
    const normal = plane.normal_xyz;
    const points = plane.observed_polygon_xy_m.map(([x, y]) => new THREE.Vector3(x, y,
      -(normal[0] * x + normal[1] * y + plane.offset_m) / normal[2]));
    const outline = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({ color: '#ffe58c', depthTest: false }));
    outline.name = 'observed-support-polygon';
    object.add(outline);
  }
}
