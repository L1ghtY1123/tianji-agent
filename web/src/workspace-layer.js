import * as THREE from 'three';

// Merge coplanar exposed voxel faces. Each rectangle covers exactly the
// original cells and keeps the winding of the outward face.
function workspaceGeometry(arm) {
  const positions = [];
  const normals = [];
  const indices = [];
  for (const {axis, sign, indices: cells} of arm.faces) {
    const u = (axis + 1) % 3;
    const v = (axis + 2) % 3;
    const width = arm.shape[u];
    const planes = new Map();
    for (const cell of cells) {
      const xyz = [Math.floor(cell / (arm.shape[1] * arm.shape[2])),
        Math.floor(cell / arm.shape[2]) % arm.shape[1], cell % arm.shape[2]];
      const plane = xyz[axis];
      if (!planes.has(plane)) planes.set(plane, new Uint8Array(width * arm.shape[v]));
      planes.get(plane)[xyz[v] * width + xyz[u]] = 1;
    }
    for (const [plane, grid] of planes) {
      for (let start = 0; start < grid.length; start++) {
        if (!grid[start]) continue;
        const x = start % width;
        const y = Math.floor(start / width);
        let cols = 1;
        while (x + cols < width && grid[start + cols]) cols++;
        let rows = 0;
        for (let row = start; row < grid.length; row += width) {
          if (grid.subarray(row, row + cols).includes(0)) break;
          grid.fill(0, row, row + cols);
          rows++;
        }
        const first = positions.length / 3;
        const point = [0, 0, 0];
        point[axis] = plane + sign * .5;
        for (const [du, dv] of [[0, 0], [cols, 0], [cols, rows], [0, rows]]) {
          point[u] = x + du - .5;
          point[v] = y + dv - .5;
          for (let i = 0; i < 3; i++) {
            positions.push(arm.origin_m[i] + point[i] * arm.resolution_m);
            normals.push(i === axis ? sign : 0);
          }
        }
        const order = sign === 1 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2];
        for (const corner of order) indices.push(first + corner);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setIndex(indices);
  return geometry;
}

export function createWorkspaceLayer(payload) {
  if (payload?.source !== 'offline_single_arm_workspace' || payload.frame !== 'Link_Base'
      || payload.surface_policy !== 'exposed_voxel_faces' || payload.arms?.length !== 2) {
    throw new Error('工作空间来源或坐标系无效。');
  }
  for (const [index, arm] of payload.arms.entries()) {
    if (arm.arm !== ['A', 'B'][index] || arm.origin_m?.length !== 3 || !arm.origin_m.every(Number.isFinite)
        || !Number.isFinite(arm.resolution_m) || arm.resolution_m <= 0 || arm.shape?.length !== 3
        || !arm.shape.every(value => Number.isInteger(value) && value > 0) || arm.faces?.length !== 6) {
      throw new Error('工作空间网格参数无效。');
    }
    const cellCount = arm.shape.reduce((total, value) => total * value, 1);
    for (const [i, face] of arm.faces.entries()) {
      if (face.axis !== Math.floor(i / 2) || face.sign !== (i % 2 ? 1 : -1)
          || !Array.isArray(face.indices)
          || !face.indices.every(cell => Number.isInteger(cell) && cell >= 0 && cell < cellCount)) {
        throw new Error('工作空间表面索引无效。');
      }
    }
  }
  const object = new THREE.Group();
  object.name = 'offline-arm-workspaces';
  for (const arm of payload.arms) {
    const geometry = workspaceGeometry(arm);
    const material = new THREE.MeshLambertMaterial({ color: arm.arm === 'A' ? 0x36b7ff : 0xffa64d,
      transparent: true, opacity: .22, depthWrite: false, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = arm.arm;
    object.add(mesh);
  }
  return {
    object,
    setVisible(arm, visible) { object.getObjectByName(arm).visible = visible; },
    setOpacity(value) { for (const mesh of object.children) mesh.material.opacity = value; },
    dispose() { for (const mesh of object.children) { mesh.geometry.dispose(); mesh.material.dispose(); } },
  };
}
