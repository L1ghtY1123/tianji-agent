import { createLibraryList } from '../library/library-list.js';
import { conciseName, formatDate, formatSize, RESULT_NAMES } from '../library/archive-display.js';
import './replay.css';
import { renderFailureReport, loadArchivedFailureReport } from '../../shared/failure-report.js';
import { request } from '../../shared/api.js';
import { createTraceList } from '../../shared/trace.js';
import { buildExecutionGraph } from '../graph/execution-graph.js';
import { censusEvidence, runtimeRecoveryEpisodes } from '../graph/replay-graph-evidence.js';
import { recoveryReason, recoveryResult } from './replay-recovery.js';
import { taskProgressSummary } from '../../shared/run-evidence.js';
import { renderArchiveObjects } from './replay-objects.js';
import { createReplayEvidence } from './replay-evidence.js';
import { createReplayPolicy } from './replay-policy.js';
import { renderTimings, runSeconds, modelTimes } from './replay-timing.js';
import { eventName } from '../../task/action-names.js';
import { archivedEntityLabels, displayEntityName, factSummary, SKILL_LABELS, sourceLabel } from './replay-labels.js';
import { baseTrajectoryTimings, modelCallInfo, objectsSnapshots, renderReplayStages, sceneCallSummary } from './replay-story.js';

export function clampReplayTime(value, duration = Infinity) {
  const time = Number(value);
  const limit = Number.isFinite(duration) ? Math.max(0, duration) : Infinity;
  return Number.isFinite(time) ? Math.min(limit, Math.max(0, time)) : 0;
}

export function formatReplayTime(value) {
  const total = Math.round(clampReplayTime(value) * 1000);
  const hours = Math.floor(total / 3600000);
  const minutes = Math.floor(total / 60000) % 60;
  const seconds = Math.floor(total / 1000) % 60;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}.${String(total % 1000).padStart(3, '0')}`;
}

export function synchronizeVideoTimes(videos, taskTime, tolerance = 0) {
  for (const video of videos) {
    if (!video.readyState || !Number.isFinite(video.duration)) continue;
    const target = clampReplayTime(taskTime, video.duration);
    if (Math.abs(video.currentTime - target) > tolerance) video.currentTime = target;
  }
}

function validFilePath(path) {
  return typeof path === 'string' && path.length > 0 && !path.includes('\\') && !path.includes(':') && !path.includes('\0') && path.split('/').every(part => part && part !== '.' && part !== '..');
}

export function fileUrl(runId, path) {
  if (!validFilePath(path)) throw new Error('无效的实验文件路径');
  return `/api/experiments/${encodeURIComponent(runId)}/files/${path.split('/').map(encodeURIComponent).join('/')}`;
}

export function artifactReferences(value) {
  const paths = new Set();
  function visit(item) {
    if (typeof item === 'string' && item.endsWith('.npz') && validFilePath(item)) paths.add(item);
    else if (Array.isArray(item)) item.forEach(visit);
    else if (item && typeof item === 'object') Object.values(item).forEach(visit);
  }
  visit(value);
  return [...paths];
}

const REPLAY_VIEWS = ['graph', 'timing', 'video', 'observations', 'visual', 'collision', 'attachment', 'data'];
const geometryViews = {
  collision: () => import('./replay-collision.js'),
  attachment: () => import('./replay-attachment.js'),
};

export function decisionObservations(events = []) {
  const records = new Map(events.filter(event => event.kind === 'observation_recorded')
    .map(event => [event.data?.observation_id, event]));
  const observations = new Map();
  for (const event of events) {
    const source = event.data?.object_labels?.overlay_source;
    const overlay = event.kind === 'observation_annotated'
      && ['responses_boxes', 'sam3_box_masks'].includes(source) && event.data?.annotated_rgb;
    const modelCall = event.kind === 'vision_model_call'
      && ['/v1/responses', '/v1/decisions'].includes(event.data?.endpoint);
    if (!overlay && !modelCall) continue;
    const id = event.data.observation_id ?? `request-${event.id}`;
    if (!observations.has(id)) {
      const record = records.get(id);
      observations.set(id, {id, time: record?.t_s ?? event.t_s, textOnly: event.data.purpose === 'route_task',
        calls: [], overlays: {}});
    }
    const observation = observations.get(id);
    if (overlay) observation.overlays[source] = event.data.annotated_rgb;
    else observation.calls.push(event);
  }
  return [...observations.values()];
}

const VIDEO_NAMES = { recording: '视频录制中', encoding: '视频编码中', pending: '等待视频处理', complete: '视频编码完成', completed: '视频编码完成', ready: '视频可用', saved: '视频已保存', failed: '视频录制或编码失败', error: '视频录制或编码失败', disabled: '本次未录制视频', off: '本次未录制视频', partial: '视频不完整', incomplete: '视频不完整', interrupted: '视频录制已中断', unavailable: '视频不可用' };

export function mountReplayPage(root, parameters) {
  const document = root.ownerDocument;
  const byId = id => root.querySelector(`[data-id="${id}"]`);
  let active = true;
  let routeVersion = 0;
  const objectCache = new Map();
  let refreshing = null;
  let savedVideoSecond = -1;
  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const initialUrl = {searchParams: parameters};
  const initialRun = initialUrl.searchParams.get('run');
  const initialTime = clampReplayTime(initialUrl.searchParams.get('t'));
  const state = {
    experiments: [], folders: [], folder: '', selectedRunIds: new Set(), deletionProgress: null, manifest: null, events: [], graph: null, runId: null,
    view: REPLAY_VIEWS.includes(initialUrl.searchParams.get('view')) ? initialUrl.searchParams.get('view') : 'graph',
    time: 0, duration: 0, playing: false, master: null, selectedNode: null,
    operation: 0, fileOperation: 0, listOperation: 0, poll: null, mutating: false,
    observations: [], observationId: null, decisionCallId: null, evidenceProvider: null,
    objects: [], objectsId: null, entityId: null, policyId: null, scopeId: null, stageId: null, eventId: null, file: null,
    eventsBytes: 0, database: null,
  };
  const tracks = [
    { name: 'overview', path: 'videos/overview.mp4', label: '外部视角' },
    { name: 'head', path: 'videos/head.mp4', label: '头部相机' },
    { name: 'left_wrist', path: 'videos/left_wrist.mp4', label: '左腕相机' },
    { name: 'right_wrist', path: 'videos/right_wrist.mp4', label: '右腕相机' },
    { name: 'scene', path: 'videos/scene.mp4', label: '主场景' },
    { name: 'cameras', path: 'videos/cameras.mp4', label: '三相机' },
  ].map(track => ({ ...track, video: byId(`${track.name}-video`), available: false }));
  let trace = createTraceList(byId('node-trace'), byId('detail-event-count'));
  const evidence = createReplayEvidence(byId('node-evidence'), {
    document, request, fileUrl, onFile: path => { setView('data'); previewFile(path).catch(showError); },
  });
  const fileEvidence = createReplayEvidence(byId('file-evidence'), { document, request, fileUrl });
  const observationEvidence = createReplayEvidence(byId('observation-model-evidence'), { document, request, fileUrl });
  const policy = createReplayPolicy(byId('policy-plan'), { request, fileUrl,
    selection: () => ({version:state.policyId, scope:state.scopeId}),
    onVersion(id) { state.policyId = id; state.scopeId = null; updateUrl(); },
  });
  byId('policy-plan').addEventListener('replay-scope', event => { state.scopeId = event.detail; updateUrl(); });
  let geometryReplay = null, geometryOperation = 0;
  function clearGeometry() {
    geometryOperation++;
    geometryReplay?.dispose();
    geometryReplay = null;
    renderedViews.delete('collision');
    renderedViews.delete('attachment');
  }
  async function showGeometry(view) {
    const operation = ++geometryOperation, runId = state.runId;
    const {createReplay} = await geometryViews[view]();
    if (!active || operation !== geometryOperation || runId !== state.runId || state.view !== view) return;
    geometryReplay?.dispose();
    geometryReplay = createReplay(byId(`view-${view}`), state.events, path => request(fileUrl(runId, path)));
  }
  root.classList.toggle('graph-only', initialUrl.searchParams.get('standalone') === '1');

  function showError(error) {
    byId('page-error').textContent = error instanceof Error ? error.message : String(error);
    byId('page-error').hidden = false;
  }

  function notify(message) {
    byId('page-notice').textContent = message;
    byId('page-notice').hidden = false;
  }

  function clearMessages() {
    byId('page-error').hidden = true;
    byId('page-notice').hidden = true;
  }

  function restoreSelection(params) {
    state.objectsId = params.get('snapshot');
    state.entityId = params.get('entity');
    state.policyId = params.get('version');
    state.scopeId = params.get('scope');
    state.stageId = params.get('stage');
    state.eventId = params.get('event');
    state.observationId = params.get('observation');
    state.decisionCallId = params.get('call');
    state.evidenceProvider = params.get('provider');
    state.file = params.get('file');
  }

  function updateUrl() {
    if (!active || location.hash.split('?')[0] !== '#replay') return;
    const params = new URLSearchParams({view: state.view, t: state.time.toFixed(3)});
    if (state.runId) params.set('run', state.runId);
    for (const [key, value] of Object.entries({snapshot:state.objectsId, entity:state.entityId, version:state.policyId, scope:state.scopeId,
      observation:state.observationId, call:state.decisionCallId, provider:state.evidenceProvider, stage:state.stageId, event:state.eventId, file:state.file})) {
      if (value != null && value !== '') params.set(key, value);
    }
    if (root.classList.contains('graph-only')) params.set('standalone', '1');
    const hash = `#replay?${params}`;
    if (location.hash !== hash) window.history.replaceState(null, '', hash);
    byId('standalone-graph').href = '#replay';
    byId('standalone-graph').textContent = root.classList.contains('graph-only') ? '退出全宽' : '全宽查看';
  }

  const renderedViews = new Set();
  function renderActiveView() {
    const view = state.view;
    if (!state.manifest || renderedViews.has(view)) return;
    renderedViews.add(view);
    if (view === 'graph') renderGraph();
    if (view === 'timing') renderTimings(byId('view-timing'), state.events, element);
    if (view === 'visual') renderObjectMemory().catch(showError);
    if (view === 'observations') renderObservations();
    if (view === 'data') { renderFiles(); if (state.file) previewFile(state.file).catch(showError); }
    if (view === 'video') loadVideos();
    if (geometryViews[view]) showGeometry(view).catch(error => { renderedViews.delete(view); showError(error); });
  }

  function setView(view) {
    if (view !== state.view && geometryViews[state.view]) clearGeometry();
    state.view = view;
    byId('replay-timeline').hidden = view !== 'video';
    for (const name of REPLAY_VIEWS) {
      byId(`tab-${name}`).setAttribute('aria-selected', String(name === view));
      byId(`tab-${name}`).tabIndex = name === view ? 0 : -1;
      byId(`view-${name}`).hidden = name !== view;
    }
    updateUrl();
    renderActiveView();
  }

  const { filteredExperiments, canDelete, renderSelectionControls, renderList } = createLibraryList({
    state, byId, element, document, clearDeletedReplay, openRun: id => selectRun(id).catch(showError),
  });

  function stopPlayback() {
    state.playing = false;
    for (const track of tracks) track.video.pause();
    byId('play-pause').textContent = '播放';
  }

  let videoCaptureKey = '';
  function updateTime() {
    if (state.view === 'video') {
      const observation = state.observations.findLast(item => item.time <= state.time && item.overlays.responses_boxes);
      const key = [state.runId, observation?.id, JSON.stringify(observation?.overlays.responses_boxes)].join('/');
      if (key !== videoCaptureKey) {
        videoCaptureKey = key;
        showGroundingImages(observation, 'responses_boxes',
          `Responses 原始框 · 观测定格 ${formatReplayTime(observation?.time)}`, byId('video-boxes'));
      }
    }
    byId('playback-time').textContent = formatReplayTime(state.time);
    byId('playback-seek').value = String(state.time);
    byId('playback-seek').setAttribute('aria-valuetext', `任务时间 ${formatReplayTime(state.time)}`);
    for (const track of tracks) byId(`${track.name}-time`).textContent = track.available ? formatReplayTime(track.video.currentTime) : '无视频';
  }

  function seek(time, { writeUrl = true } = {}) {
    state.time = clampReplayTime(time, state.duration);
    synchronizeVideoTimes(tracks.filter(track => track.available).map(track => track.video), state.time);
    updateTime();
    if (writeUrl) updateUrl();
  }

  function updateDuration() {
    const times = state.events.map(event => event.t_s).filter(Number.isFinite);
    const durations = tracks.filter(track => track.available).map(track => track.video.duration).filter(Number.isFinite);
    state.duration = Math.max(0, state.manifest?.duration_s ?? 0, ...times, ...durations);
    byId('playback-seek').max = String(state.duration);
    byId('playback-seek').disabled = state.duration <= 0;
    byId('playback-duration').textContent = formatReplayTime(state.duration);
  }

  function videoStatus() {
    const manifest = state.manifest;
    if (!manifest) return;
    const status = typeof manifest.video_status === 'string' ? manifest.video_status : manifest.video_status?.status;
    const label = manifest.record_video === false ? '本次未录制视频，仍可查看观测图、Graph 与数据。' : VIDEO_NAMES[status] ?? `视频状态：${status ?? '未提供'}`;
    const ready = tracks.filter(track => track.available && track.video.readyState > 0 && !track.video.error);
    byId('video-status').textContent = `${label}${manifest.busy ? '；正在写入实验，完成后可保存或导出。' : ''}`;
    byId('play-pause').disabled = ready.length === 0;
    root.querySelector('.video-grid').classList.toggle('four-views', manifest.video_tracks?.includes('overview') ?? false);
    for (const track of tracks) {
      const message = byId(`${track.name}-video-message`);
      const detail = byId(`${track.name}-video-status`);
      const enabled = Array.isArray(manifest.video_tracks) ? manifest.video_tracks.includes(track.name)
        : manifest.record_video !== false && ['scene', 'cameras'].includes(track.name);
      track.video.closest('figure').hidden = !enabled && !track.available;
      if (!enabled && !track.available) continue;
      if (track.legacyTwin) {
        message.hidden = false;
        message.textContent = '该实验只保存了 Base 数字孪生录像，未采集 MuJoCo 主视角。';
        const original = document.createElement('a');
        original.href = fileUrl(state.runId, track.path);
        original.download = 'base-twin.mp4';
        original.textContent = '下载原始 Base 数字孪生录像';
        detail.replaceChildren(original);
        continue;
      }
      if (!track.available) {
        message.hidden = false;
        message.textContent = manifest.record_video === false ? '未启用视频录制' : ['recording', 'encoding', 'pending'].includes(status) ? '视频正在生成，请稍候…' : '没有此视频文件';
        detail.textContent = `${track.path} · ${manifest.record_video === false ? '未录制' : '文件尚不可用'}`;
      } else if (track.video.error) {
        message.hidden = false;
        message.textContent = '视频无法播放，请下载文件检查编码或完整性。';
        detail.textContent = `${track.path} · 媒体错误 ${track.video.error.code}`;
      } else if (track.video.readyState === 0) {
        message.hidden = false;
        message.textContent = '正在载入视频…';
        detail.textContent = `${track.path} · 等待媒体信息`;
      } else {
        message.hidden = true;
        detail.textContent = `${track.path} · ${Number.isFinite(track.video.duration) ? `${track.video.duration.toFixed(3)} 秒` : '时长未提供'}${track.video.duration + 0.1 < state.duration ? ' · 录制短于任务，末尾保持最后画面' : ''}`;
      }
    }
  }

  function loadVideos() {
    const paths = new Set((state.manifest.files ?? []).map(file => file.path));
    const legacyTwin = [...paths].some(path => path.startsWith('videos/base-viewer/'));
    byId('scene-video-title').textContent = state.manifest.scene_video_source === 'mujoco_overview'
      ? 'MuJoCo 仿真主视角' : legacyTwin ? 'MuJoCo 仿真主视角（未录制）' : '历史主场景录像';
    for (const track of tracks) {
      track.legacyTwin = track.name === 'scene' && legacyTwin && state.manifest.scene_video_source !== 'mujoco_overview' && paths.has(track.path);
      track.available = paths.has(track.path) && !track.legacyTwin;
      const source = track.available ? fileUrl(state.runId, track.path) : '';
      if (track.video.getAttribute('src') !== (source || null)) {
        if (source) track.video.setAttribute('src', source);
        else track.video.removeAttribute('src');
        track.video.load();
      }
    }
    updateDuration();
    videoStatus();
    updateTime();
  }

  async function play() {
    if (state.playing) { stopPlayback(); updateUrl(); return; }
    const ready = tracks.filter(track => track.available && track.video.readyState > 0 && !track.video.error);
    if (!ready.length) return;
    state.master = ready.reduce((longest, track) => track.video.duration > longest.video.duration ? track : longest).video;
    if (state.time >= state.master.duration) seek(0);
    synchronizeVideoTimes(ready.map(track => track.video), state.time);
    state.playing = true;
    byId('play-pause').textContent = '暂停';
    const operation = state.operation;
    const results = await Promise.allSettled(ready.filter(track => track.video.currentTime < track.video.duration).map(track => track.video.play()));
    if (operation !== state.operation) return;
    const failure = results.find(result => result.status === 'rejected');
    if (failure) { stopPlayback(); showError(new Error(`视频播放失败：${failure.reason?.message ?? failure.reason}`)); }
  }

  function renderSummary({ replaceName = false } = {}) {
    const manifest = state.manifest;
    if (!manifest) return;
    byId('experiment-title').textContent = conciseName(manifest);
    byId('archive-path').textContent = manifest.relative_directory || manifest.directory_name || '';
    byId('experiment-instruction').textContent = manifest.instruction || '未提供任务指令';
    byId('experiment-meta').textContent = `${formatDate(manifest.created_at)} · ${RESULT_NAMES[manifest.status] ?? manifest.status}`;
    const progress = state.events.findLast(event => event.kind === 'run_end')?.data?.task_progress;
    if (progress) byId('experiment-meta').textContent += ` · ${taskProgressSummary(progress)}`;
    const calls = state.events.filter(event => event.kind === 'vision_model_call').map(modelCallInfo);
    const metrics = byId('replay-metrics');
    metrics.replaceChildren();
    const elapsed = runSeconds(state.events) ?? manifest.duration_s;
    for (const [label, value] of [['任务用时', Number.isFinite(elapsed) ? `${elapsed.toFixed(1)} 秒` : '未归档'],
      ['Responses', modelTimes(calls, 'Responses')], ['Decisions', modelTimes(calls, 'Decisions')]]) {
      const metric = element('div', 'replay-metric');
      metric.append(element('span', 'muted', label), element('strong', '', value));
      metrics.append(metric);
    }
    const pending = manifest.retention === 'pending';
    byId('retention-badge').textContent = pending ? '待保存' : '已归档';
    byId('retention-badge').classList.toggle('pending', pending);
    if (replaceName) {
      byId('experiment-name').value = manifest.name || '';
      byId('save-folder').value = manifest.folder || '';
    }
    byId('save-folder').disabled = Boolean(manifest.busy || state.mutating);
    byId('save-experiment').textContent = pending ? '保存实验' : '保存更改';
    byId('save-experiment').disabled = Boolean(manifest.busy || state.mutating);
    byId('discard-experiment').hidden = false;
    byId('discard-experiment').disabled = state.mutating || !canDelete(manifest);
    byId('experiment-name').disabled = state.mutating;
    const errors = (manifest.errors ?? []).map(error => typeof error === 'string' ? error : JSON.stringify(error));
    const end = state.events.findLast(event => event.kind === 'run_end')?.data;
    renderFailureReport(byId('experiment-errors'), end ?? manifest, state.events, { additionalErrors: errors });
    for (const mode of ['review', 'full']) {
      const link = byId(`${mode}-export`);
      link.href = `/api/experiments/${encodeURIComponent(state.runId)}/export?mode=${mode}`;
      link.setAttribute('aria-disabled', String(Boolean(manifest.busy || state.mutating)));
      link.tabIndex = manifest.busy || state.mutating ? -1 : 0;
    }
  }


  function readObjectData(path) {
    if (!objectCache.has(path)) {
      const pending = request(path).catch(error => {
        if (objectCache.get(path) === pending) objectCache.delete(path);
        throw error;
      });
      objectCache.set(path, pending);
    }
    return objectCache.get(path);
  }

  async function renderObjectMemory() {
    const operation = state.operation;
    const runId = state.runId;
    const board = byId('objects-board');
    const select = byId('objects-snapshot');
    if (!board.querySelector('.memory-layout')) board.textContent = '正在读取实例目录…';
    select.disabled = true;
    try {
      const database = await readObjectData(`/api/experiments/${encodeURIComponent(runId)}/objects`);
      if (operation !== state.operation) return;
      state.database = database;
      state.objects = objectsSnapshots(state.events);
      select.replaceChildren();
      if (database.available) {
        const option = element('option', '', `实例数据库 · ${database.objects.length} 个实例`);
        option.value = 'database';
        select.append(option);
      }
      for (const snapshot of state.objects) {
        const option = element('option', '', `${formatReplayTime(snapshot.event.t_s)} · ${snapshot.title} · #${snapshot.event.id}`);
        option.value = String(snapshot.event.id);
        select.append(option);
      }
      if (![...select.options].some(option => option.value === state.objectsId)) {
        state.objectsId = database.available ? 'database' : String(state.objects.at(-1)?.event.id ?? '');
      }
      select.value = state.objectsId;
      select.disabled = !select.options.length;
      const origin = byId('objects-origin');
      origin.replaceChildren();
      if (!database.available) origin.append(element('span', 'muted', '此实验仅保留归档快照。'));
      const initial = state.events.find(item => item.kind === 'vision_model_call' && item.data?.purpose === 'initialize_objects');
      if (initial) {
        const button = element('button', 'button', '初始识别依据');
        button.addEventListener('click', () => openModelEvent(initial));
        origin.append(button);
      }
      if (state.objectsId === 'database' || board.dataset.snapshot !== `${runId}/${state.objectsId}`
          || board.dataset.entity !== state.entityId || !board.querySelector('.memory-layout')) await showObjects();
    } catch (error) {
      if (operation === state.operation) {
        renderedViews.delete('visual');
        board.textContent = '物体数据库读取失败：' + error.message;
        const retry = element('button', 'button', '重试');
        retry.onclick = () => { renderedViews.delete('visual'); renderActiveView(); };
        board.append(retry);
      }
    }
  }

  async function showObjects() {
    const runId = state.runId, selected = state.objectsId;
    const current = () => state.runId === runId && state.objectsId === selected;
    let snapshot = state.objects.find(item => String(item.event.id) === selected);
    const board = byId('objects-board');
    if (snapshot && validFilePath(snapshot.event.artifact)) {
      const data = await readObjectData(fileUrl(runId, snapshot.event.artifact));
      if (!current()) return;
      const progress = data?.temporal_memory ?? data?.task_progress;
      if (progress?.entities) snapshot = {...snapshot, event: {...snapshot.event, data}, progress};
    }
    if (!current()) return;
    if (selected !== 'database' && !snapshot) { board.textContent = '此实验没有可用的物体记录。'; return; }
    const objects = snapshot ? Object.entries(snapshot.progress.entities).map(([key, entity]) =>
      ({...entity, id:String(entity.id ?? key)})) : state.database?.objects ?? [];
    if (!objects.some(row => row.id === state.entityId)) state.entityId = objects[0]?.id ?? null;
    updateUrl();
    board.dataset.snapshot = `${runId}/${selected}`;
    board.dataset.entity = state.entityId ?? '';
    renderArchiveObjects(board, {objects, selected:state.entityId, snapshot, isCurrent:current,
      onSelect(id) { state.entityId = id; updateUrl(); showObjects().catch(showError); },
      readCapture(id, observation) {
        return readObjectData(`/api/experiments/${encodeURIComponent(runId)}/objects/${encodeURIComponent(id)}/captures/${encodeURIComponent(observation)}`);
      },
      read(id) {
        if (!snapshot) return readObjectData(`/api/experiments/${encodeURIComponent(runId)}/objects/${encodeURIComponent(id)}`);
        const entity = objects.find(row => row.id === id);
        return {current:entity, initial:entity.initial_reference, snapshotHistory:snapshot.progress.object_history?.[id]};
      },
      onSource() {
        const event = snapshot.event;
        if (validFilePath(event.artifact)) { setView('data'); previewFile(event.artifact).catch(showError); }
        else { setView('graph'); showNode({title:'物体历史', events:[event], startTime:event.t_s}, event); }
      },
    });
  }

  function openModelEvent(event) {
    const node = state.graph.nodes.find(item => item.events.includes(event));
    if (node) { setView('graph'); showNode(node, event); }
  }

  function addDownload(parent, path, text = path) {
    if (!validFilePath(path)) return;
    const link = element('a', '', text);
    link.href = fileUrl(state.runId, path);
    link.download = path.split('/').at(-1);
    parent.append(link);
  }

  function renderObservations() {
    const select = byId('observation-select');
    select.replaceChildren();
    const count = state.observations.reduce((sum, observation) => sum + observation.calls.length, 0);
    const frames = state.observations.filter(item => !item.textOnly);
    byId('observation-count').textContent = `${frames.length} 次观测 · ${count} 次请求`;
    select.disabled = !state.observations.length;
    let index = 0;
    for (const observation of state.observations) {
      const responses = observation.calls.filter(event => event.data.endpoint === '/v1/responses').length;
      const decisions = observation.calls.filter(event => event.data.endpoint === '/v1/decisions').length;
      const counts = [responses && `Responses ${responses} 次`, decisions && `Decisions ${decisions} 次`].filter(Boolean);
      const label = observation.textOnly ? '任务路由 · 纯文本' : `第 ${++index} 次观测`;
      const option = element('option', '', `${label} · ${formatReplayTime(observation.time)} · ${counts.join('，') || '仅有标注图'}`);
      option.value = observation.id;
      select.append(option);
    }
    if (!state.observations.some(item => item.id === state.observationId)) {
      state.observationId = frames[0]?.id ?? state.observations[0]?.id ?? null;
    }
    showObservation(state.observationId);
  }

  function showGroundingImages(observation, source, title, panel = byId('grounding-images')) {
    panel.replaceChildren();
    const paths = observation?.overlays[source];
    if (!paths) return;
    const section = element('details', 'evidence-section');
    section.open = true;
    section.append(element('summary', '', title));
    const grid = element('div', 'evidence-images');
    for (const [camera, name] of [['3', '头部相机'], ['2', '左腕相机'], ['1', '右腕相机']]) {
      if (!validFilePath(paths[camera])) continue;
      const figure = element('figure');
      const link = element('a');
      link.href = fileUrl(state.runId, paths[camera]);
      link.target = '_blank';
      link.rel = 'noopener';
      const img = element('img');
      img.alt = name + ' · ' + title;
      img.loading = 'lazy';
      img.src = link.href;
      link.append(img);
      figure.append(element('figcaption', '', name), link);
      grid.append(figure);
    }
    section.append(grid);
    panel.append(section);
  }

  function showObservation(id) {
    observationEvidence.clear();
    const select = byId('observation-model-call');
    select.replaceChildren();
    const observation = state.observations.find(item => item.id === id);
    const tabs = byId('evidence-providers');
    tabs.replaceChildren();
    byId('grounding-images').replaceChildren();
    const selected = observation?.calls.find(event => String(event.id) === state.decisionCallId);
    const providerOf = event => modelCallInfo(event).type;
    const providers = ['Responses', 'SAM3', 'Decisions'].filter(name =>
      name === 'SAM3' ? !observation?.textOnly : observation?.calls.some(event => providerOf(event) === name));
    const provider = selected ? providerOf(selected) : providers.includes(state.evidenceProvider)
      ? state.evidenceProvider : observation?.calls.length ? providerOf(observation.calls[0]) : 'SAM3';
    state.evidenceProvider = provider;
    const calls = observation?.calls.filter(event => providerOf(event) === provider) ?? [];
    select.hidden = !calls.length;
    if (!selected) state.decisionCallId = null;
    root.querySelector('label[for="replay-observation-model-call"]').hidden = !calls.length;
    for (const name of providers) {
      const button = element('button', 'button', name);
      button.type = 'button';
      button.setAttribute('aria-pressed', String(name === provider));
      button.onclick = () => {
        state.decisionCallId = null;
        state.evidenceProvider = name;
        showObservation(id);
        updateUrl();
      };
      tabs.append(button);
    }
    if (provider === 'SAM3') showGroundingImages(observation, 'sam3_box_masks', 'SAM3 掩码与提示框');
    if (provider === 'Responses' && !calls.length)
      showGroundingImages(observation, 'responses_boxes', 'Responses 返回的观测框');
    select.disabled = !observation?.calls.length;
    byId('observation-seek').disabled = !Number.isFinite(observation?.time);
    if (!observation) {
      byId('observation-meta').textContent = '本次实验没有归档框图或模型请求。';
      select.onchange = null;
      return;
    }
    state.observationId = id;
    byId('observation-select').value = id;
    byId('observation-meta').replaceChildren();
    if (!calls.length) {
      updateUrl();
      if (!byId('grounding-images').childElementCount) byId('observation-model-evidence').textContent = `本次观测没有归档 ${provider} 证据。`;
      select.onchange = null;
      return;
    }
    const names = archivedEntityLabels(state.events);
    const object = id => id === 'table-position-A' ? '桌面 A 位' : displayEntityName(id, names, '物体') + ' #' + id;
    const episodes = runtimeRecoveryEpisodes(state.events);
    const recoveryIds = new Set(episodes.flatMap(item => item.steps.map(step => step.event.invocation_id)));
    for (const event of calls) {
      const info = modelCallInfo(event);
      const target = event.data.model_call?.target_id;
      const option = element('option', '', [recoveryIds.has(event.invocation_id) && '恢复', info.purpose, target && object(target), Number.isFinite(info.elapsed) && info.elapsed.toFixed(2) + ' 秒',
        '请求 #' + event.id, info.failed && '失败'].filter(Boolean).join(' · '));
      option.value = String(event.id);
      select.append(option);
    }
    const preferred = selected ?? calls[0];
    select.value = String(preferred.id);
    const show = () => {
      const event = observation.calls.find(item => String(item.id) === select.value);
      state.decisionCallId = select.value;
      const related = kind => state.events.find(item => item.kind === kind && event.data.request_hash
        && item.data?.request_hash === event.data.request_hash
        && (!item.data.observation_id || item.data.observation_id === event.data.observation_id));
      const meta = byId('observation-meta');
      meta.replaceChildren();
      const call = event.data.model_call;
      const review = related('placement_review')?.data;
      const identity = related('delivery_identity')?.data;
      const poses = related('placement_poses_ready')?.data;
      const details = element('details');
      const detail = text => details.append(element('p', '', text));
      const result = text => meta.append(element('strong', '', text));
      if (review) {
        const target = object(review.target_id);
        const destination = object(review.destination_id);
        const relations = review.relations ?? [];
        const goal = relations.find(r => r.reference_id === review.destination_id);
        const action = (goal?.relation === 'in' ? '放入' : '放到') + destination;
        if (review.status === 'yes') result('验放通过，' + target + ' 已' + action + '。');
        else if (review.status === 'no') result('验放未通过，' + target + ' 没有按要求' + action + '。');
        else result('需要重新观测，暂时无法确认' + target + ' 是否已' + action + '。');
        if (identity?.boxes_by_id?.[review.target_id]) meta.append(' 已确认是刚才搬运的同一件。');
        for (const r of relations) {
          const place = object(r.reference_id) + (r.relation === 'in' ? ' 内' : r.reference_id === 'table-position-A' ? '' : ' 上');
          const position = r.relation === 'on' && r.reference_id !== 'table-position-A' ? '直接放在' : '在';
          detail(target + ' ' + (r.value == null ? '未确认是否' : r.value ? '确认' : '未') + position + place + '。');
        }
        const change = review.transport_load_change;
        if (change) detail('搬运时夹爪开度从 ' + change.baseline_position_counts + ' 变为 ' + change.position_counts + ' 计数。');
      } else if (poses) {
        result(object(poses.target_id) + ' → ' + object(poses.destination_id) + '，Responses 生成 ' + poses.generated_count + ' 个 6D 放置位姿。');
        const plan = related('planning_complete')?.data;
        if (plan?.goalset_batches) {
          const count = plan.screened_indices.count ?? plan.screened_indices.length;
          meta.append(element('p', '', 'Agent 按高度扩展为 ' + poses.candidate_count + ' 个候选，' + count + ' 个通过初筛，cuRobo 选中候选 #' + plan.candidate_index + '。'));
          detail('cuRobo 每批候选数　' + plan.goalset_batches.map(group => group.count ?? group.length).join('、'));
          const unverified = plan.unverified_indices?.count ?? plan.unverified_indices?.length;
          if (unverified) detail('其中 ' + unverified + ' 个候选未单独验证。');
        }
        if (Number.isFinite(poses.wait_s)) detail('位姿在后台生成，开始放置规划后等待了 ' + poses.wait_s.toFixed(2) + ' 秒。');
      } else if (event.data.purpose === 'route_task') {
        const route = related('task_route')?.data;
        if (route) {
          result(route.choice === 'online' ? '采用在线编排。' : '采用固化 Graph · ' + route.name);
          if (route.incompatible_clause) meta.append(' 原选择 ' + route.decision + ' 无法满足“' + route.incompatible_clause + '”。');
          if (route.source_run_id) detail('固化来源实验　' + route.source_run_id);
        } else result('未取得有效任务路由。');
      } else if (event.data.purpose === 'initial_scene') {
        result('首帧三路图像用于定位物体并绑定固化 Graph 的任务角色。');
        if (call?.fixed_graph) detail('固化 Graph　' + call.fixed_graph);
      } else if (event.data.purpose === 'compile_task') {
        result('根据任务指令和三路相机图像识别物体，在线编排任务 Graph。');
      } else if (call?.needs?.includes('station_review')) {
        result('用验放后的新图像确认上一件是否已从 A 位取走，同时定位下一件。');
      } else if (call?.skill === 'check_remaining_inputs') {
        result('重新检查来源区还有没有待搬物体，并寻找下一件。');
      } else if (event.data.purpose === 'verify_grasp_held') {
        const grip = call?.answers?.object_held;
        if (grip === 'empty' || grip === 'held') result(grip === 'empty' ? '空抓' : '夹爪持有物体');
      }
      const census = state.events.find(item => {
        const data = censusEvidence(item);
        return data?.request_hash && data.request_hash === event.data.request_hash
          && data.observation_id && data.observation_id === event.data.observation_id;
      });
      const reused = census?.invocation_id && census.invocation_id !== event.invocation_id
        && state.events.some(item => item.invocation_id === census.invocation_id
          && item.kind === 'skill_start' && item.title === 'check_remaining_inputs');
      const caller = reused ? census.invocation_id : event.invocation_id;
      const recovery = caller && episodes.find(item => item.entry.data.kind === 'observation'
        && item.entry.data.fault_invocation_id === caller);
      const survey = (reused || recovery) && sourceLabel(censusEvidence(census));
      if (reused || recovery) {
        const note = element('p', '', reused ? '清点余件复用了本次' + (review ? '验放' : '观测') + '结果。' : '');
        if (survey) note.append(survey + '。');
        if (recovery) {
          const reason = recoveryReason(recovery);
          const outcome = recoveryResult(recovery);
          if (reason && reason !== survey) note.append(reason + '。');
          if (outcome) note.append('恢复后' + outcome + '。');
          const link = element('a', '', '查看观测恢复');
          link.href = '#replay?' + new URLSearchParams({view: 'graph', run: state.runId, scope: recovery.id});
          note.append(' ', link);
        }
        meta.append(note);
      }
      if (identity) {
        const matched = Object.keys(identity.boxes_by_id).filter(id => id !== review?.target_id);
        if (matched.length) detail('还识别到 ' + matched.map(object).join('、') + '。');
        const missing = identity.unbound_ids;
        if (missing.length) detail('画面中未找到与 ' + missing.map(object).join('、') + ' 对应的物体。');
        if (missing.count) detail('有 ' + missing.count + ' 件物体未找到对应的图像。');
      }
      if (call?.preconditions) detail('调用条件　' + factSummary(Object.keys(call.preconditions), call.preconditions));
      if (call?.expected_effects) {
        const fields = Object.keys(call.expected_effects);
        const known = fields.filter(key => call.expected_effects[key] === true);
        const unknown = fields.filter(key => call.expected_effects[key] !== true);
        if (known.length) detail('已得到答案　' + factSummary(known));
        if (unknown.length) detail('尚未确认　' + factSummary(unknown));
      }
      if (call?.skill) detail('调用方　' + call.skill);
      if (details.childElementCount) {
        details.prepend(element('summary', '', '查看判断依据和调用条件'));
        meta.append(details);
      }
      updateUrl();
      if (!validFilePath(event.data.artifact) && !validFilePath(event.artifact)) {
        observationEvidence.clear();
        byId('observation-model-evidence').textContent = '调用事件已记录，原始请求与响应文件未归档。';
        return;
      }
      void observationEvidence.show(state.runId, [event], {displayedSurvey: survey});
    };
    select.onchange = show;
    show();
  }

  function showNode(node, event = null) {
    state.selectedNode = { node, event };
    state.stageId = node.id ?? null;
    state.eventId = event?.id != null ? String(event.id) : null;
    updateUrl();
    const events = event ? [event] : node.events;
    const model = event?.kind === 'vision_model_call' ? modelCallInfo(event) : null;
    byId('node-title').textContent = model ? `${model.type} · ${model.purpose}` : eventName(event?.title ?? node.title);
    byId('node-meta').textContent = `${node.callId ? `算法调用 ${node.callId}` : node.invocationId ? `调用 ${node.invocationId}` : `事件 ${events[0]?.id ?? '—'}`}${node.parentInvocationId ? ` · 父调用 ${node.parentInvocationId}` : ''} · ${events.length} 条记录`;
    const time = event ? event.t_s : node.startTime;
    byId('seek-node').hidden = !Number.isFinite(time);
    byId('seek-node').textContent = `定位视频 · ${formatReplayTime(time)}`;
    byId('node-artifacts').replaceChildren();
    byId('node-files').replaceChildren();
    byId('node-diagnostics').open = false;
    evidence.clear();
    if (model) {
      byId('node-meta').textContent = `事件 #${event.id} · ${Number.isFinite(model.elapsed) ? `${model.elapsed.toFixed(2)} 秒 · ` : ''}${model.failed ? '请求失败' : '实际归档的模型请求与回答'}`;
      void evidence.show(state.runId, [event]).catch(showError);
    }
    if (node.invocationId) {
      const summary = sceneCallSummary(node.events);
      if (summary) byId('node-artifacts').append(element('p', '', summary));
    }
    const timings = baseTrajectoryTimings(events);
    if (timings.length) {
      const details = element('details', 'trajectory-timings');
      details.append(element('summary', '', 'Base 轨迹分段计时'));
      for (const row of timings) {
        const values = [[row.overlap ? '预检（提前开始）' : '预检', row.validation],
          ['控制器调用至返回', row.command], ['开始处理至接受', row.before], ['接受至到位', row.arrival]];
        const durations = values.filter(([, value]) => value !== null)
          .map(([label, value]) => `${label} ${value.toFixed(2)} 秒`);
        details.append(element('p', 'muted', [`事件 #${row.eventId} · 第 ${row.segment} 段`, ...durations].join(' · ')));
      }
      byId('node-artifacts').append(details);
    }
    const calls = node.nodes ?? [];
    for (const call of node.calls ?? []) {
      const button = element('button', 'stage-button', call.title);
      button.setAttribute('data-algorithm-id', call.id);
      button.addEventListener('click', () => showNode(call));
      byId('node-artifacts').append(button);
    }
    if (!event && calls.length) {
      byId('node-meta').textContent = `${Number.isFinite(node.duration) ? `阶段用时 ${node.duration.toFixed(2)} 秒 · ` : ''}Skill 调用记录`;
      const list = element('div', 'skill-sequence');
      for (const call of calls.filter(item => item.invocationId)) {
        const button = element('button', 'stage-button', `${SKILL_LABELS[call.title] ?? call.title}${Number.isFinite(call.duration) ? ` · ${call.duration.toFixed(2)} 秒` : ''}`);
        button.title = call.title;
        button.addEventListener('click', () => showNode(call));
        list.append(button);
      }
      byId('node-artifacts').append(list);
    }
    for (const call of events.filter(item => item.kind === 'vision_model_call' && item !== event && !calls.length)) {
      const info = modelCallInfo(call);
      const button = element('button', `button model-link ${info.type.toLowerCase()}`, `${info.type} · ${info.purpose}`);
      button.addEventListener('click', () => showNode(node, call));
      byId('node-artifacts').append(button);
    }
    if (!event && node.phase === 'observe') {
      const objects = element('button', 'button primary', '查看物体历史');
      objects.addEventListener('click', () => setView('visual'));
      byId('node-artifacts').append(objects);
    }
    const inspect = element('button', 'button primary', '查看图片、SAM3 掩码与抓取候选');
    inspect.addEventListener('click', () => {
      inspect.disabled = true;
      evidence.show(state.runId, events).catch(showError).finally(() => { inspect.disabled = false; });
    });
    if (!model) byId('node-artifacts').append(inspect);
    for (const item of events) {
      if (item.artifact) {
        const wrapper = element('div', 'artifact-row');
        const button = element('button', 'button', `查看事件 #${item.id} 完整数据`);
        button.addEventListener('click', () => { setView('data'); previewFile(item.artifact).catch(showError); });
        wrapper.append(button);
        addDownload(wrapper, item.artifact, '下载 JSON');
        byId('node-files').append(wrapper);
      }
      if (validFilePath(item.data?.observation_artifact)) {
        const path = item.data.observation_artifact;
        const wrapper = element('div', 'artifact-row');
        const button = element('button', 'button', `查看事件 #${item.id} RGBD 与标定`);
        button.addEventListener('click', () => { setView('data'); previewFile(path).catch(showError); });
        wrapper.append(button);
        addDownload(wrapper, path, '下载 RGBD 引用 JSON');
        byId('node-files').append(wrapper);
      }
      const observation = state.observations.find(record => record.calls.some(call => call.id === item.id));
      if (observation) {
        const button = element('button', 'button', `查看 ${modelCallInfo(item).type} 证据`);
        button.addEventListener('click', () => {
          state.decisionCallId = String(item.id);
          state.observationId = observation.id;
          renderedViews.delete('observations');
          setView('observations');
        });
        byId('node-artifacts').append(button);
      }
    }
    trace(events, state.events);
    for (const details of byId('node-trace').querySelectorAll(':scope > details')) details.open = false;
    if (Number.isFinite(time)) { stopPlayback(); seek(time); }
  }

  function renderFiles() {
    const query = byId('file-search').value.trim().toLocaleLowerCase();
    const files = (state.manifest?.files ?? []).filter(file => file.path.toLocaleLowerCase().includes(query));
    byId('file-list').replaceChildren();
    for (const file of files) {
      const row = element('div', 'file-row');
      if (/\.(json|png|jpe?g|webp|gif|svg|mp4|webm)$/i.test(file.path)) {
        const button = element('button', '', file.path);
        button.type = 'button';
        button.addEventListener('click', () => previewFile(file.path).catch(showError));
        row.append(button);
      } else row.append(element('span', '', file.path));
      const footer = element('div');
      footer.append(element('span', 'muted', formatSize(file.size_bytes)));
      addDownload(footer, file.path, '下载');
      row.append(footer);
      byId('file-list').append(row);
    }
    if (!files.length) byId('file-list').append(element('p', 'empty-state', '没有匹配的文件。'));
  }

  async function previewFile(path) {
    if (!validFilePath(path) || !state.manifest?.files?.some(item => item.path === path)) return;
    state.file = path;
    updateUrl();
    const operation = ++state.fileOperation;
    fileEvidence.clear();
    const runId = state.runId;
    const url = fileUrl(runId, path);
    byId('file-title').textContent = path;
    byId('file-download').href = url;
    byId('file-download').hidden = false;
    byId('array-references').replaceChildren();
    byId('file-content').textContent = '正在读取数据…';
    if (/\.(png|jpe?g|webp|gif|svg|mp4|webm)$/i.test(path)) {
      const isVideo = /\.(mp4|webm)$/i.test(path);
      const preview = element(isVideo ? 'video' : 'img', 'archive-media-preview');
      preview.src = url;
      if (isVideo) { preview.controls = true; preview.preload = 'auto'; preview.muted = true; }
      else preview.alt = path;
      preview.addEventListener('error', () => { byId('file-content').textContent = '媒体无法预览，可下载原文件。'; });
      byId('file-evidence').replaceChildren(preview);
      byId('file-content').textContent = '';
      return;
    }
    const file = state.manifest.files.find(item => item.path === path);
    if (file?.size_bytes > 5 * 1024 ** 2) {
      byId('file-content').textContent = '此 JSON 超过 5 MB，请下载原文件查看。';
      return;
    }
    try {
      const value = await request(url);
      if (operation !== state.fileOperation || runId !== state.runId) return;
      byId('file-content').textContent = JSON.stringify(value, null, 2);
      void fileEvidence.show(runId, [], { values: [value] });
      for (const reference of artifactReferences(value)) addDownload(byId('array-references'), reference, `数组文件 · ${reference}`);
    } catch (error) {
      if (operation !== state.fileOperation || runId !== state.runId) return;
      byId('file-content').textContent = `文件读取失败：${error.message}`;
      throw error;
    }
  }

  function scheduleRefresh() {
    window.clearTimeout(state.poll);
    const manifest = state.manifest;
    if (!active || document.hidden || !manifest || (!manifest.busy && manifest.status !== 'running'
        && !['encoding', 'recording', 'pending'].includes(manifest.video_status))) return;
    state.poll = window.setTimeout(() => refreshSelected().catch(showError), manifest.status === 'running' ? 3000 : 12000);
  }

  async function refreshSelected(manual = false) {
    if (!state.runId || !state.manifest || state.mutating) return;
    if (refreshing) return refreshing;
    const operation = state.operation;
    const base = `/api/experiments/${encodeURIComponent(state.runId)}`;
    const work = async () => {
      const activity = await request(`${base}/activity`);
      if (operation !== state.operation) return;
      const eventsChanged = activity.events_bytes !== state.eventsBytes;
      const metadataChanged = ['status','finalized','video_status','name','retention','busy','relative_directory'].some(key =>
        activity[key] !== (state.manifest[key] ?? null));
      if (!eventsChanged && !metadataChanged && !manual) return;
      const [manifest, payload] = await Promise.all([request(base), eventsChanged ? request(`${base}/events`) : null]);
      const events = payload && await loadArchivedFailureReport(payload.events ?? [], path => request(fileUrl(manifest.id, path)));
      if (operation !== state.operation) return;
      const oldFiles = state.manifest.files ?? [], files = manifest.files ?? [];
      const filesChanged = files.length !== oldFiles.length || files.some((file,i) =>
        file.path !== oldFiles[i].path || file.size_bytes !== oldFiles[i].size_bytes);
      state.manifest = manifest;
      if (events) {
        state.eventsBytes = payload.events_bytes;
        state.events = events;
        state.graph = buildExecutionGraph(events);
        state.observations = decisionObservations(events);
        objectCache.clear();
        renderedViews.clear();
      } else {
        if (filesChanged) renderedViews.delete('data');
        if (metadataChanged) renderedViews.delete('video');
      }
      state.experiments = state.experiments.map(item => item.id === manifest.id ? manifest : item);
      renderSummary();
      renderList();
      updateDuration();
      renderActiveView();
    };
    const pending = work().finally(() => { if (refreshing === pending) { refreshing = null; scheduleRefresh(); } });
    refreshing = pending;
    return pending;
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (state.playing) updateUrl();
      stopPlayback();
      window.clearTimeout(state.poll);
      if (geometryViews[state.view]) clearGeometry();
    } else if (active) { scheduleRefresh(); renderActiveView(); }
  });

  function renderGraph() {
    policy.show(state.runId, state.events).catch(showError);
    const stages = renderReplayStages(byId('object-timeline'), state.graph, (node, event) => {
      showNode(node, event);
      if (window.matchMedia?.('(max-width: 1250px)').matches) byId('node-title').scrollIntoView?.({ behavior: 'smooth', block: 'start' });
    });
    const stage = stages.find(s => s.id === state.stageId || (state.eventId && s.events.some(e => String(e.id) === state.eventId))) ?? stages[0];
    if (stage) {
      const event = stage.events.find(e => String(e.id) === state.eventId);
      const button = [...byId('object-timeline').querySelectorAll('button')].find(b =>
        event ? b.dataset.event === String(event.id) : b.dataset.stage === stage.id);
      button?.setAttribute('aria-pressed', 'true');
      showNode(stage, event);
    }
  }

  async function selectRun(runId, time = 0, { preserveMessages = false, params = new URLSearchParams() } = {}) {
    if (state.mutating) return;
    if (!preserveMessages) clearMessages();
    stopPlayback();
    window.clearTimeout(state.poll);
    const operation = ++state.operation;
    state.fileOperation += 1;
    evidence.clear();
    fileEvidence.clear();
    observationEvidence.clear();
    policy.clear();
    releaseVideoFiles();
    clearGeometry();
    state.runId = runId;
    state.manifest = null;
    state.selectedNode = null;
    refreshing = null;
    objectCache.clear();
    state.database = null;
    state.eventsBytes = 0;
    restoreSelection(params);
    state.time = time;
    savedVideoSecond = -1;
    state.master = null;
    byId('experiment-content').hidden = true;
    byId('empty-selection').hidden = false;
    byId('empty-selection').replaceChildren(element('h2', '', '正在载入实验…'));
    renderList();
    const base = `/api/experiments/${encodeURIComponent(runId)}`;
    try {
      const [manifest, payload] = await Promise.all([request(base), request(`${base}/events`)]);
      const events = await loadArchivedFailureReport(payload.events ?? [], path => request(fileUrl(runId, path)));
      if (operation !== state.operation) return;
      state.manifest = manifest;
      if (state.folder && state.folder !== manifest.folder) {
        state.folder = manifest.folder;
        state.selectedRunIds.clear();
        renderList();
      }
      state.eventsBytes = payload.events_bytes ?? 0;
      state.events = events;
      state.graph = buildExecutionGraph(state.events);
      state.observations = decisionObservations(events);
      byId('empty-selection').hidden = true;
      byId('experiment-content').hidden = false;
      byId('node-title').textContent = '节点详情';
      byId('node-meta').textContent = '展开执行证据，选择步骤或模型调用查看归档。';
      byId('seek-node').hidden = true;
      byId('node-artifacts').replaceChildren();
      byId('node-files').replaceChildren();
      byId('node-trace').replaceChildren();
      trace = createTraceList(byId('node-trace'), byId('detail-event-count'));
      byId('detail-event-count').textContent = '0';
      byId('file-title').textContent = '数据预览';
      byId('file-content').textContent = '选择一个 JSON 文件查看。';
      byId('file-download').hidden = true;
      byId('array-references').replaceChildren();
      renderSummary({ replaceName: true });
      renderedViews.clear();
      updateDuration();
      seek(time);
      setView(state.view);
      scheduleRefresh();
    } catch (error) {
      if (operation !== state.operation) return;
      byId('empty-selection').replaceChildren(element('h2', '', '实验读取失败'), element('p', '', error.message));
      throw error;
    }
  }

  async function loadList() {
    const listOperation = ++state.listOperation;
    const payload = await request('/api/experiments?indexed_sizes_only=true');
    if (listOperation !== state.listOperation) return;
    state.experiments = [...(payload.experiments ?? [])].sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
    if (JSON.stringify(state.folders) !== JSON.stringify(payload.folders ?? [])) {
      state.folders = payload.folders ?? [];
      const select = byId('save-folder');
      const selected = select.value || state.manifest?.folder;
      select.replaceChildren(...state.folders.map(folder => new Option(folder.label, folder.key)));
      if (selected) select.value = selected;
    }
    byId('experiment-root').textContent = payload.root ?? '未提供';
    renderList();
  }

  async function saveExperiment(event) {
    event.preventDefault();
    if (!state.manifest || state.manifest.busy || state.mutating) return;
    clearMessages();
    const runId = state.runId;
    const wasPending = state.manifest.retention === 'pending';
    const folder = byId('save-folder').value || null;
    const videoLoaded = tracks.some(track => track.video.hasAttribute('src'));
    if (videoLoaded) {
      stopPlayback();
      releaseVideoFiles();
      renderedViews.delete('video');
    }
    state.mutating = true;
    state.operation += 1;
    window.clearTimeout(state.poll);
    renderSummary();
    renderList();
    try {
      const manifest = await request(`/api/experiments/${encodeURIComponent(runId)}/save`, { name: byId('experiment-name').value.trim(), folder });
      if (runId === state.runId) {
        if (state.folder) state.folder = manifest.folder;
        state.manifest = manifest;
        renderSummary({ replaceName: true });
      }
      await loadList();
      notify(wasPending ? '实验已保存。' : '实验名称和文件夹已保存。');
    } catch (error) { showError(error); }
    finally { state.mutating = false; renderList(); renderSummary(); if (videoLoaded) renderActiveView(); scheduleRefresh(); }
  }

  async function discardExperiment() {
    if (!state.manifest || byId('discard-experiment').disabled || state.mutating) return;
    await deleteExperiments([state.manifest]);
  }

  function releaseVideoFiles() {
    for (const track of tracks) {
      track.available = false;
      if (track.video.hasAttribute('src')) {
        track.video.removeAttribute('src');
        track.video.load();
      }
    }
  }

  function clearDeletedReplay() {
    clearGeometry();
    stopPlayback();
    releaseVideoFiles();
    window.clearTimeout(state.poll);
    state.operation += 1;
    state.fileOperation += 1;
    state.runId = null;
    state.manifest = null;
    state.events = [];
    state.graph = null;
    state.selectedNode = null;
    evidence.clear();
    fileEvidence.clear();
    observationEvidence.clear();
    policy.clear();
    byId('experiment-content').hidden = true;
    byId('empty-selection').hidden = false;
    byId('empty-selection').replaceChildren(element('h2', '', '选择一条实验记录'));
    updateUrl();
  }

  async function deleteExperiments(records) {
    if (state.mutating || records.length === 0) return;
    clearMessages();
    const activeRunId = state.runId;
    const releasingActive = records.some(item => item.id === activeRunId);
    if (releasingActive) {
      stopPlayback();
      // Release video range requests before the store removes the archive.
      releaseVideoFiles();
    }
    state.mutating = true;
    state.deletionProgress = `0/${records.length}`;
    if (releasingActive) state.operation += 1;
    state.listOperation += 1;
    window.clearTimeout(state.poll);
    renderSummary();
    renderList();
    let deleted = 0;
    const failures = [];
    try {
      for (const [index, item] of records.entries()) {
        try {
          const response = await fetch(`/api/experiments/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
          const payload = await response.json();
          if (!response.ok || payload.deleted !== true || payload.recoverable !== false) {
            const reasons = { experiment_busy: '实验仍在录制或编码，请完成后再删除。', experiment_in_use: '实验文件正在读取或重新编码，请结束后再删除。', experiment_storage_unavailable: '磁盘清理未完成，请检查存储后重试。' };
            throw new Error(reasons[payload.detail] ?? payload.detail ?? '实验删除失败');
          }
          deleted += 1;
          state.selectedRunIds.delete(item.id);
          state.experiments = state.experiments.filter(record => record.id !== item.id);
          if (item.id === state.runId) clearDeletedReplay();
        } catch (error) {
          failures.push(`${conciseName(item)}（${item.id}）：${error.message}`);
        }
        state.deletionProgress = `${index + 1}/${records.length}`;
        renderSelectionControls();
      }
      notify(`已永久删除 ${deleted}/${records.length} 条实验。`);
      if (failures.length) showError(new Error(`有 ${failures.length} 条未删除：${failures.join('；')}`));
      try { await loadList(); }
      catch (error) { showError(new Error(`${failures.join('；')} 刷新列表失败：${error.message}`)); }
    } finally {
      state.mutating = false;
      state.deletionProgress = null;
      if (releasingActive && state.runId === activeRunId && state.manifest) loadVideos();
      renderList();
      renderSummary();
      scheduleRefresh();
    }
    if (releasingActive && state.runId === activeRunId && !state.manifest) {
      await selectRun(activeRunId, state.time, { preserveMessages: true });
    }
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = element('a');
    link.href = url;
    link.download = filename;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function exportGraph(format) {
    if (!state.graph || !state.manifest) return;
    const svg = policy.svg();
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
    const filename = `graph-${state.manifest?.directory_name || state.runId}`;
    if (format === 'svg') { downloadBlob(blob, `${filename}.svg`); return; }
    const url = URL.createObjectURL(blob);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      // Bound canvas area for long experiments; SVG always retains full resolution.
      const scale = Math.min(2, 16000 / image.width, 16000 / image.height, Math.sqrt(32000000 / (image.width * image.height)));
      const canvas = document.createElement('canvas');
      canvas.width = Math.ceil(image.width * scale);
      canvas.height = Math.ceil(image.height * scale);
      canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
      const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (!png) throw new Error('PNG 导出失败，请改用 SVG 导出。');
      downloadBlob(png, `${filename}.png`);
    } finally { URL.revokeObjectURL(url); }
  }

  for (const name of REPLAY_VIEWS) {
    byId(`tab-${name}`).addEventListener('click', () => setView(name));
    byId(`tab-${name}`).addEventListener('keydown', event => {
      const tabs = REPLAY_VIEWS;
      let index = tabs.indexOf(name);
      if (event.key === 'ArrowRight') index = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') index = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') index = 0;
      else if (event.key === 'End') index = tabs.length - 1;
      else return;
      event.preventDefault();
      setView(tabs[index]);
      byId(`tab-${tabs[index]}`).focus();
    });
  }
  for (const track of tracks) {
    const video = track.video;
    video.addEventListener('loadedmetadata', () => { updateDuration(); synchronizeVideoTimes([video], state.time); videoStatus(); updateTime(); });
    video.addEventListener('error', videoStatus);
    video.addEventListener('timeupdate', () => {
      if (video === state.master && state.playing) {
        state.time = clampReplayTime(video.currentTime, state.duration);
        const second = Math.floor(state.time);
        if (second !== savedVideoSecond) { savedVideoSecond = second; updateUrl(); }
        synchronizeVideoTimes(tracks.filter(item => item.video !== video && item.available).map(item => item.video), state.time, 0.18);
      }
      updateTime();
    });
    video.addEventListener('ended', () => { if (state.master === video) { state.time = video.currentTime; stopPlayback(); updateTime(); updateUrl(); } });
  }
  byId('play-pause').addEventListener('click', () => play().catch(showError));
  byId('playback-seek').addEventListener('input', event => { stopPlayback(); seek(event.target.value); });
  byId('playback-speed').addEventListener('change', event => { for (const track of tracks) track.video.playbackRate = Number(event.target.value); });
  byId('seek-node').addEventListener('click', () => { const selection = state.selectedNode; if (selection) { setView('video'); seek(selection.event?.t_s ?? selection.node.startTime); } });
  byId('experiment-search').addEventListener('input', () => {
    if (state.mutating) return;
    state.selectedRunIds.clear();
    renderList();
  });
  byId('select-all-experiments').addEventListener('change', () => {
    if (state.mutating) return;
    for (const item of filteredExperiments().filter(canDelete)) {
      if (byId('select-all-experiments').checked) state.selectedRunIds.add(item.id);
      else state.selectedRunIds.delete(item.id);
    }
    renderList();
  });
  byId('clear-selection').addEventListener('click', () => {
    if (state.mutating) return;
    state.selectedRunIds.clear();
    renderList();
  });
  let batchDiscardRecords = [];
  byId('delete-selected').addEventListener('click', () => {
    if (state.mutating) return;
    batchDiscardRecords = filteredExperiments().filter(item => canDelete(item) && state.selectedRunIds.has(item.id));
    if (batchDiscardRecords.length === 0) return;
    byId('batch-discard-count').textContent = `将删除 ${batchDiscardRecords.length} 条实验：`;
    byId('batch-discard-names').replaceChildren(...batchDiscardRecords.map(item =>
      element('li', '', `${conciseName(item)} · ID ${item.id}`)));
    byId('batch-discard-dialog').returnValue = '';
    byId('batch-discard-dialog').showModal();
  });
  byId('batch-discard-dialog').addEventListener('close', () => {
    const records = batchDiscardRecords;
    batchDiscardRecords = [];
    if (byId('batch-discard-dialog').returnValue === 'discard') deleteExperiments(records).catch(showError);
  });
  byId('file-search').addEventListener('input', renderFiles);
  byId('refresh-list').addEventListener('click', async () => {
    if (state.mutating) return;
    clearMessages();
    byId('refresh-list').disabled = true;
    try { await loadList(); if (state.runId) await refreshSelected(true); }
    catch (error) { showError(error); }
    finally { byId('refresh-list').disabled = state.mutating; }
  });
  byId('rename-form').addEventListener('submit', saveExperiment);
  let discardRunId = null;
  byId('discard-experiment').addEventListener('click', () => {
    if (!state.manifest || byId('discard-experiment').disabled) return;
    discardRunId = state.runId;
    byId('discard-name').textContent = `${state.manifest.name || '未命名实验'} · ${formatSize(state.manifest.size_bytes)} · ID ${state.runId}`;
    byId('discard-dialog').returnValue = '';
    byId('discard-dialog').showModal();
  });
  byId('discard-dialog').addEventListener('close', () => { if (byId('discard-dialog').returnValue === 'discard' && discardRunId === state.runId) discardExperiment().catch(showError); });
  byId('export-svg').addEventListener('click', () => exportGraph('svg').catch(showError));
  byId('export-png').addEventListener('click', () => exportGraph('png').catch(showError));
  byId('export-json').addEventListener('click', () => {
    if (policy.graph()) downloadBlob(new Blob([JSON.stringify(policy.graph(), null, 2)], { type: 'application/json' }), `graph-${state.manifest?.directory_name || state.runId}.json`);
  });
  byId('graph-zoom-in').addEventListener('click', () => policy.zoom(1.25));
  byId('graph-zoom-out').addEventListener('click', () => policy.zoom(0.8));
  byId('graph-fit').addEventListener('click', () => policy.fit());
  byId('graph-reset').addEventListener('click', () => policy.reset());
  byId('objects-snapshot').addEventListener('change', () => { state.objectsId = byId('objects-snapshot').value; updateUrl(); showObjects().catch(showError); });
  byId('observation-select').addEventListener('change', () => showObservation(byId('observation-select').value));
  byId('observation-seek').addEventListener('click', () => {
    const observation = state.observations.find(item => item.id === state.observationId);
    if (Number.isFinite(observation?.time)) { stopPlayback(); setView('video'); seek(observation.time); }
  });
  byId('standalone-graph').addEventListener('click', event => {
    event.preventDefault(); root.classList.toggle('graph-only'); setView('graph'); policy.fit();
  });
  const ready = (initialRun
    ? Promise.all([selectRun(initialRun, initialTime, {params: parameters}), loadList()])
    : loadList().then(() => {
      const first = state.experiments[0];
      if (first) return selectRun(first.id, initialTime, {params: parameters});
    })).catch(showError);
  return {
    setActive(value) {
      if (active === value) return;
      active = value;
      if (!active) {
        routeVersion++;
        stopPlayback(); window.clearTimeout(state.poll);
        clearGeometry();
      } else {
        scheduleRefresh();
        renderActiveView();
      }
    },
    async navigate(params) {
      const version = ++routeVersion;
      await ready;
      if (!active || version !== routeVersion) return;
      if (params.has('run') && params.get('run') !== state.runId) {
        await selectRun(params.get('run'), clampReplayTime(params.get('t')), {params});
      } else if (params.has('run')) {
        const choices = {snapshot:state.objectsId, entity:state.entityId, version:state.policyId, scope:state.scopeId,
          stage:state.stageId, event:state.eventId, observation:state.observationId, call:state.decisionCallId, provider:state.evidenceProvider, file:state.file};
        if (Object.entries(choices).some(([key,value]) => params.has(key) && params.get(key) !== value)) {
          restoreSelection(params);
          renderedViews.clear();
        }
      }
      if (!active || version !== routeVersion) return;
      root.classList.toggle('graph-only', params.get('standalone') === '1');
      if (REPLAY_VIEWS.includes(params.get('view'))) setView(params.get('view'));
      if (params.has('t')) { stopPlayback(); seek(clampReplayTime(params.get('t'))); }
      updateUrl();
    },
  };
}
