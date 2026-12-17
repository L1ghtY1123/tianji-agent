import './collision-spheres.css';
import './workspaces.css';
import { request } from '../shared/api.js';
import { createBaseView } from '../shared/base-view.js';
import { createWorkspaceLayer } from './workspace-layer.js';

export function mountWorkspaces(root) {
  const element = id => root.querySelector(`[data-id="${id}"]`);
  const view = createBaseView(element('viewport'), {externalScene: true});
  let layer = null;
  let serverInstance = null;
  let manifestRevision = null;
  let loading = false;
  let stopped = true;
  let snapshotTime = null;

  function home() { view.home(); }

  function showStatus() {
    const time = snapshotTime === null ? '等待快照' : `机器人快照 ${snapshotTime.toFixed(2)} s`;
    element('workspace-status').textContent = `${time}`;
  }

  function applyDisplay() {
    if (!layer) return;
    for (const arm of ['A', 'B']) layer.setVisible(arm, element(`show-${arm}`).checked);
    layer.setOpacity(Number(element('workspace-opacity').value) / 100);
    view.setOverlay(layer.object);
  }

  async function refresh() {
    if (loading || stopped) return;
    loading = true;
    try {
      const state = await request('/api/workspace-scene');
      if (stopped) return;
      const snapshot = state.simulation;
      if (!layer || serverInstance !== state.server_instance_id) {
        const payload = await request('/api/workspaces');
        if (stopped) return;
        const nextLayer = createWorkspaceLayer(payload);
        layer?.dispose();
        layer = nextLayer;
        serverInstance = state.server_instance_id;
        manifestRevision = null;
        applyDisplay();
        element('workspace-count').textContent = payload.arms.map(arm =>
          `${arm.arm === 'A' ? '左臂' : '右臂'} ${arm.reachable_points.toLocaleString()} 个可达网格`).join(' · ');
      }
      if (manifestRevision !== snapshot.manifest_revision) {
        const manifest = await request('/api/manifest');
        if (manifest.revision !== snapshot.manifest_revision) throw new Error('场景刚更新，正在重新读取…');
        if (stopped) return;
        await view.loadManifest(manifest);
        manifestRevision = manifest.revision;
      }
      if (stopped) return;
      view.setDisplayFrame(snapshot, layer.object);
      if (snapshotTime === null) home();
      snapshotTime = Number.isFinite(snapshot.time) ? snapshot.time : null;
      showStatus();
    } catch (error) {
      element('workspace-status').textContent = `读取失败：${error.message}`;
    } finally {
      element('workspace-loading').hidden = true;
      loading = false;
    }
  }

  element('home-view').addEventListener('click', home);
  element('show-meshes').addEventListener('change', event => view.setGeometryVisible(event.target.checked));
  for (const arm of ['A', 'B']) element(`show-${arm}`).addEventListener('change', applyDisplay);
  element('workspace-opacity').addEventListener('input', event => {
    element('workspace-opacity').value = event.target.value;
    element('workspace-opacity-value').textContent = `${event.target.value}%`;
    applyDisplay();
  });
  return {
    setActive(active) {
      stopped = !active;
      view.setActive(active);
      if (active && snapshotTime === null) void refresh();
    },
  };
}
