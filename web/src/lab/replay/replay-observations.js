import { censusEvidence, runtimeRecoveryEpisodes } from '../graph/replay-graph-evidence.js';
import { recoveryReason } from './replay-recovery.js';
import { REPLAY_CAMERAS, archivedEntityLabels, displayEntityName, factSummary, placementSummary, sourceLabel } from './replay-labels.js';
import { collisionStages, modelCallInfo } from './replay-story.js';
import { stamp } from './replay-timing.js';
import { summaryItems } from '../../shared/api.js';

export function decisionObservations(events = []) {
  const records = new Map(events.filter(event => event.kind === 'observation_recorded')
    .map(event => [event.data?.observation_id, event]));
  const observations = new Map();
  for (const event of events) {
    const {object_labels, result, observation_id, annotated_rgb, endpoint} = event.data ?? {};
    const source = object_labels?.overlay_source;
    const annotation = event.kind === 'observation_annotated';
    const overlay = annotation && ['responses_boxes', 'sam3_box_masks'].includes(source) && annotated_rgb;
    const registration = annotation && source === 'confirmed_registration_references';
    const modelCall = event.kind === 'vision_model_call' && ['/v1/responses', '/v1/decisions'].includes(endpoint);
    const observed = event.kind === 'algorithm_complete' && event.title === 'observe' && Number.isInteger(result?.sam3_request_count);
    const ground = event.kind === 'algorithm_complete' && event.title === 'ground' && result?.observation;
    const reuse = event.kind === 'scene_responses_reused';
    if (!overlay && !registration && !modelCall && !observed && !ground && !reuse) continue;
    const id = ground ? ground.observation_id : observed ? result.observation_id : observation_id ?? 'request-' + event.id;
    if (!observations.has(id)) {
      const record = records.get(id);
      observations.set(id, {id, time: record?.t_s ?? event.t_s, captured: Boolean(record),
        textOnly: event.data.purpose === 'route_task', calls: [], overlays: {}});
    }
    const frame = observations.get(id);
    if (modelCall) frame.calls.push(event);
    if (overlay) frame.overlays[source] = annotated_rgb;
    if (reuse) frame.reused = true;
    if (observed) frame.requests = result.sam3_request_count;
    if (ground && summaryItems(ground.candidates).some(row => row.sam3_area_px > 0)) frame.groundTime = event.t_s;
    if (registration && Array.isArray(object_labels.items)) frame.references = object_labels.items;
  }
  for (const stage of collisionStages(events)) {
    const frame = observations.get(stage.data.observation_id);
    if (frame && !frame.scene) frame.scene = stage;
  }
  return [...observations.values()].filter(frame => frame.calls.length || frame.overlays.responses_boxes || hasSegmentation(frame))
    .sort((a,b) => a.time - b.time);
}

function hasSegmentation(frame) {
  return frame.overlays.sam3_box_masks || frame.requests > 0 || Number.isFinite(frame.groundTime);
}

function relatedToCall(events, event, kind) {
  const {request_hash, observation_id} = event.data;
  return events.find(item => item.kind === kind && request_hash && item.data?.request_hash === request_hash
    && (!item.data.observation_id || item.data.observation_id === observation_id));
}

function explainCall(state, event, byId, element, names) {
  const object = id => id === 'table-position-A' ? '桌面 A 位' : displayEntityName(id, names, '物体') + ' #' + id;
  const related = kind => relatedToCall(state.events, event, kind);
  const meta = byId('observation-meta');
  meta.replaceChildren();
  const call = event.data.model_call;
  const review = related('placement_review')?.data;
  const identity = related('delivery_identity')?.data;
  const poses = related('placement_poses_ready')?.data;
  const details = element('details');
  const detail = text => details.append(element('p', '', text));
  const result = text => meta.append(element('strong', '', text));
  if (modelCallInfo(event).failed) {
    result('请求失败，未取得有效结论。');
  } else if (review) {
    const target = object(review.target_id);
    const relations = review.relations ?? [];
    meta.dataset.verdict = review.status;
    result(placementSummary(review, object));
    if (identity?.boxes_by_id?.[review.target_id]) detail('与刚才搬运的物体 ID 匹配。');
    for (const r of relations) {
      const place = object(r.reference_id) + (r.relation === 'in' ? ' 内' : r.reference_id === 'table-position-A' ? '' : ' 上');
      const position = r.relation === 'on' && r.reference_id !== 'table-position-A' ? '直接放在' : '在';
      detail(target + ' ' + (r.value == null ? '未确认是否' : r.value ? '确认' : '未') + position + place + '。');
    }
    const change = review.transport_load_change;
    if (change) detail('搬运时夹爪开度从 ' + change.baseline_position_counts + ' 变为 ' + change.position_counts + ' 计数。');
  } else if (poses) {
    if (poses.model_called === false && Array.isArray(poses.bin_sites)) {
      result('定位任务物体，并给出 ' + poses.bin_sites.length + ' 个盒内候选点。');
      detail('后续使用本次候选点计算了 ' + poses.generated_count + ' 个物体放置位姿。');
    } else result(object(poses.target_id) + ' → ' + object(poses.destination_id) + '，生成 ' + poses.generated_count + ' 个 6D 放置位姿。');
    const plan = related('planning_complete')?.data;
    if (plan?.goalset_batches) {
      const count = plan.screened_indices.count ?? plan.screened_indices.length;
      detail('后续规划按高度扩展为 ' + poses.candidate_count + ' 个候选，' + count + ' 个通过初筛，cuRobo 选中候选 #' + plan.candidate_index + '。');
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
  const recovery = caller && runtimeRecoveryEpisodes(state.events).find(item => item.entry.data.kind === 'observation'
    && item.entry.data.fault_invocation_id === caller);
  const survey = (reused || recovery) && sourceLabel(censusEvidence(census));
  if (reused || recovery) {
    const note = element('p', '', reused ? '清点余件复用了本次' + (review ? '验放' : '观测') + '结果。' : '');
    if (survey) note.append(survey + '。');
    if (recovery) {
      const reason = recoveryReason(recovery);
      if (reason && reason !== survey) note.append(reason + '。');
      const link = element('a', '', '查看观测恢复');
      link.href = '#replay?' + new URLSearchParams({view: 'graph', run: state.runId, scope: recovery.id});
      note.append(' ', link);
    }
    details.append(note);
  }
  if (identity) {
    const matched = Object.keys(identity.boxes_by_id ?? {}).filter(id => id !== review?.target_id);
    if (matched.length) detail('还识别到 ' + matched.map(object).join('、') + '。');
    const missing = identity.unbound_ids ?? [];
    if (missing.length) detail('画面中未找到与 ' + missing.map(object).join('、') + ' 对应的物体。');
    if (missing.count) detail('有 ' + missing.count + ' 件物体未找到对应的图像。');
  }
  if (review && event.invocation_id) {
    const snapshot = state.events.find(item => item.kind === 'objects_snapshot'
      && item.invocation_id === event.invocation_id && item.data?.temporal_memory?.entities?.[review.target_id]);
    if (snapshot) {
      const link = element('a', '', '当时的物体记录 →');
      link.href = '#replay?' + new URLSearchParams({view:'visual', run:state.runId, entity:review.target_id,
        snapshot:snapshot.id, observation:event.data.observation_id, call:event.id, t:snapshot.t_s});
      meta.append(link);
    }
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
  return survey;
}

export function renderObservations({state, byId, element, fileUrl, validFilePath, observationEvidence, updateUrl, openVideo, readCapture, openScene}) {
  const list = byId('observation-list');
  const meta = byId('observation-meta');
  const seek = byId('observation-seek');
  list.replaceChildren();
  const names = archivedEntityLabels(state.events);
  const items = [];
  const recovery = new Set(state.stages.filter(row => row.kind === 'recovery').map(row => row.id));
  for (const frame of state.observations) {
    for (const event of frame.calls) {
      const info = modelCallInfo(event);
      const review = relatedToCall(state.events, event, 'placement_review')?.data;
      const title = info.purpose + (recovery.has(event.invocation_id) ? '（恢复）' : '');
      const verdict = info.failed ? '请求失败' : {yes:'通过', no:'未通过', unknown:'待确认'}[review?.status];
      items.push({frame, event, title, type:info.type, verdict, status:info.failed ? 'no' : review?.status});
    }
    if (frame.overlays.responses_boxes && !frame.calls.some(e => modelCallInfo(e).type === 'Responses'))
      items.push({frame, type:'Responses', title:'归档框图', source:'responses_boxes'});
    const masks = frame.references?.filter(row => row.box_source === 'associated_instance_mask') ?? [];
    if (hasSegmentation(frame))
      items.push({frame, type:'SAM3', title:'实例分割', masks});
  }
  const requested = items.find(item => item.event && String(item.event.id) === state.decisionCallId);
  const matching = items.filter(item => item.frame.id === state.observationId);
  const first = requested ?? matching.find(item => item.type === state.evidenceProvider) ?? matching[0]
    ?? items.find(item => !item.frame.textOnly) ?? items[0];
  let group;
  for (const item of items) {
    const {frame, title, type, status, verdict} = item;
    if (group?.dataset.frame !== frame.id) {
      group = element('div', 'capture-group');
      group.dataset.frame = frame.id;
      group.append(element('p', 'muted', frame.textOnly ? '纯文本' : (frame.captured ? '观测 ' : '记录 ') + stamp(frame.time)));
      list.append(group);
    }
    const button = element('button', 'request-row');
    button.append(element('small', '', type));
    button.append(element('span', '', title));
    if (verdict) {
      const badge = element('strong', '', verdict);
      badge.dataset.verdict = status;
      button.append(badge);
    }
    button.onclick = () => select(item);
    item.button = button;
    group.append(button);
  }

  function preview(url, alt) {
    const link = element('a'), img = element('img');
    link.href = img.src = url;
    link.dataset.previewImage = '';
    img.alt = alt;
    img.loading = 'lazy';
    link.append(img);
    return link;
  }

  function showGroundingImages(observation, source, title, panel = byId('grounding-images')) {
    panel.replaceChildren();
    const paths = observation?.overlays[source];
    if (!paths) return;
    const section = element('details', 'evidence-section');
    section.open = true;
    section.append(element('summary', '', title));
    const grid = element('div', 'evidence-images');
    for (const [camera, name] of REPLAY_CAMERAS) {
      if (!validFilePath(paths[camera])) continue;
      const figure = element('figure');
      const link = preview(fileUrl(state.runId, paths[camera]), name + ' · ' + title);
      figure.append(element('figcaption', '', name), link);
      grid.append(figure);
    }
    section.append(grid);
    panel.append(section);
  }

  function showMasks({frame, masks}, at) {
    const ids = [...new Set(masks.map(row => row.id))];
    const summary = ['SAM3', at, frame.reused && '复用同帧 Responses 定位',
      Number.isFinite(frame.groundTime) && '分组完成 ' + stamp(frame.groundTime),
      Number.isInteger(frame.requests) && frame.requests + ' 次分割请求',
      masks.length && ids.length + ' 个物体 · ' + masks.length + ' 份登记掩码'];
    byId('request-meta').textContent = summary.filter(Boolean).join(' · ');
    const panel = byId('grounding-images');
    const options = element('div', 'mask-picker');
    const gallery = element('div');
    panel.append(options, gallery);
    const selectMask = async id => {
      for (const button of options.children) button.setAttribute('aria-pressed', String(button.dataset.id === id));
      gallery.replaceChildren();
      if (!id) {
        showGroundingImages(frame, 'sam3_box_masks', '候选轮廓与提示框', gallery);
        return;
      }
      const grid = element('div', 'evidence-images');
      grid.textContent = '正在读取实例掩码…';
      gallery.append(grid);
      try {
        const {views} = await readCapture(id, frame.id);
        if (!grid.isConnected) return;
        grid.replaceChildren();
        for (const [camera, name] of REPLAY_CAMERAS) {
          const figure = element('figure');
          const image = views.find(view => view.camera_id === camera)?.image;
          figure.append(element('figcaption', '', name));
          if (image) {
            figure.append(preview(image, name + ' · 物体 #' + id + ' 的登记掩码轮廓'));
          } else {
            const box = frame.references.some(row => row.id === id && row.camera_id === camera
              && row.box_source === 'registered_reference_box');
            figure.append(element('p', 'missing-mask', box ? '仅有定位框' : '无登记掩码'));
          }
          grid.append(figure);
        }
      } catch (error) {
        grid.textContent = '实例掩码读取失败 · ' + error.message;
      }
    };
    if (frame.overlays.sam3_box_masks) ids.unshift('');
    for (const id of ids) {
      const button = element('button', '', id ? '#' + id + ' ' + displayEntityName(id, names, '物体') : '全部候选');
      button.dataset.id = id;
      button.onclick = () => selectMask(id);
      options.append(button);
    }
    const review = state.events.find(e => e.kind === 'placement_review' && e.data.observation_id === frame.id);
    const target = review?.data.target_id;
    if (ids.length) void selectMask(ids.includes(target) ? target : ids[0]);
    else gallery.textContent = '本帧未归档可显示的掩码。';
  }

  function select(item) {
    observationEvidence.clear();
    meta.replaceChildren();
    delete meta.dataset.verdict;
    byId('grounding-images').replaceChildren();
    byId('request-meta').textContent = '';
    seek.hidden = true;
    if (!item) {
      byId('observation-title').textContent = '没有归档图像或模型请求';
      return;
    }
    const {frame, event, title, type, source, button} = item;
    list.querySelector('[aria-current]')?.removeAttribute('aria-current');
    button.setAttribute('aria-current', 'true');
    if (list.scrollHeight > list.clientHeight && (button.offsetTop < list.scrollTop ||
        button.offsetTop + button.offsetHeight > list.scrollTop + list.clientHeight)) list.scrollTop = button.offsetTop;
    if (list.scrollWidth > list.clientWidth && (button.offsetLeft < list.scrollLeft ||
        button.offsetLeft + button.offsetWidth > list.scrollLeft + list.clientWidth)) list.scrollLeft = button.offsetLeft;
    state.observationId = frame.id;
    state.decisionCallId = event ? String(event.id) : null;
    state.evidenceProvider = type;
    updateUrl();
    byId('observation-title').textContent = title;
    seek.hidden = seek.disabled = frame.textOnly || !Number.isFinite(frame.time);
    seek.textContent = '查看 ' + stamp(frame.time) + ' 视频 →';
    seek.onclick = () => openVideo(frame.time);
    const at = frame.textOnly ? '纯文本' : (frame.captured ? '观测 ' : '记录 ') + stamp(frame.time);
    const links = element('div', 'frame-links');
    const segment = items.find(row => row.frame === frame && row.type === 'SAM3');
    if (type === 'Responses' && segment) {
      const link = element('button', 'text-action', '同帧 SAM3 分割 →');
      link.onclick = () => select(segment);
      links.append(link);
    }
    if (frame.scene) {
      const link = element('button', 'text-action', '碰撞组装 · ' + stamp(frame.scene.t_s) + ' →');
      link.onclick = openScene;
      links.append(link);
    }
    if (type === 'SAM3') showMasks(item, at);
    else if (source) {
      byId('request-meta').textContent = type + ' · ' + at;
      showGroundingImages(frame, source, 'Responses 返回框');
    }
    if (!event) {
      meta.append(links);
      return;
    }
    const {elapsed} = modelCallInfo(event);
    byId('request-meta').textContent = [type + ' #' + event.id, event.data.model, at,
      Number.isFinite(event.data.request_start_s) && '发起 ' + stamp(event.data.request_start_s),
      Number.isFinite(event.data.request_end_s) && '返回 ' + stamp(event.data.request_end_s),
      Number.isFinite(elapsed) && '耗时 ' + stamp(elapsed)].filter(Boolean).join('  ·  ');
    const survey = explainCall(state, event, byId, element, names);
    if (links.childElementCount) meta.append(links);
    if (!validFilePath(event.data.artifact) && !validFilePath(event.artifact)) {
      if (type === 'Responses') showGroundingImages(frame, 'responses_boxes', '归档观测框');
      byId('observation-model-evidence').textContent = '未归档原始请求与响应文件。';
      return;
    }
    void observationEvidence.show(state.runId, [event], {displayedSurvey: survey, labels:names});
  }
  select(first);
}
