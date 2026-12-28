import { stamp } from './replay-timing.js';
import { REPLAY_CAMERAS, objectLabel, placementSummary, SKILL_LABELS } from './replay-labels.js';

const words = {pink:'粉色', black:'黑色', blue:'蓝色', white:'白色', gray:'灰色', object:'物体', bin:'盒子', table:'桌面',
  active:'已登记，可继续跟踪', lost:'已记录跟踪中断', removed:'已从场景移除', retired:'已退出跟踪', consumed:'加工已消耗', visible:'已确认身份', observed:'已观测',
  unseen:'这次观测未能确认此编号', occluded:'已记录遮挡', unknown:'尚无判断', held:'夹爪已确认持有', placed:'已放置',
  confirmed:'交付回执已确认', outside_destination:'放置位置与任务要求不符', position_unconfirmed:'物体当前位置待观测', release_unconfirmed:'已开爪，交付待确认', awaiting_visual_confirmation:'已释放，交付待核验', execution_assumed:'根据到位释放及空爪反馈确认交付', left_of:'左侧', right_of:'右侧',
  above:'上方', below:'下方', in_front_of:'前方（近镜头）', behind:'后方（远离镜头）',
  first_head_camera_relations:'首次头部相机方位', head_camera_relations:'头部相机方位',
  delivery_identity_observed:'交付后重新关联原 ID', source_input_unseen:'来源清点未见已知物体', delivery_region_clear:'RGBD 观测确认交付区域已空',
  scene_visibility:'更新本次身份识别结果', post_release_position_unconfirmed:'释放后未确认当前位置',
  geometry_policy_bound:'登记几何建模方式', instance_registered:'分配永久实例编号', processing_result:'登记加工结果',
  instance_rgbd_grounded:'登记本帧 RGBD 实例掩码', observed_support:'观测到支撑面', observed_landing:'放置后实测落点', grasp_verified:'抓取核验',
  observe_scene:'更新场景测量', release_opened:'夹爪已打开', release_feedback:'记录开爪回执',
  box_open_at_goal:'在盒子目标位开爪', surface_open_at_goal:'在桌面目标位开爪',
  placement_review:'放置效果核验', placement_confirmed:'视觉确认放置', demo_release_confirmed:'task 1 到位张爪已确认', delivery_at_opening:'按执行推定交付', delivery_visually_confirmed:'视觉确认放置位置',
  lift_started:'开始抬升', grasp_execution_unconfirmed:'抓取执行未确认', release_commanded:'已下发释放', released:'已释放，待核验'};
function word(value) { return words[value] ?? SKILL_LABELS[value] ?? value; }
const cameras = {'1':'右腕相机（1）', '2':'左腕相机（2）', '3':'头部相机（3）'};
const positionSources = {current_single_view_extent_center:'参考视角可见点范围的中心',
  registered_cad_pose:'配准后的 CAD 模型原点', multiview_depth_obb_center:'实测点云的 OBB中心',
  single_view_depth_obb_center:'单视角实测点云的 OBB中心', rgbd_visible_surface:'实测可见点云的质心'};
const identitySources = {responses_scene_assignment:'Responses 关联不同视角与历史实例',
  empty_registry_and_confirmed_current_group:'首帧掩码登记',
  new_measured_subject_without_compatible_history:'按旧版规则登记新实例', same_committed_capture:'读取同次采集已登记的掩码',
  confirmed_same_capture_masks:'同次采集的相同掩码', unchanged_camera_rgbd:'旧版程序核对前后帧 RGBD',
  openai_decisions_rgbd_grounding:'Decisions 对照当前与历史观测', openai_decisions:'Decisions'};
function visibilityText(record) {
  const current = record.current ?? {};
  const absence = current.last_visibility_evidence;
  if (absence?.reason === 'delivery_region_observed_clear' && absence.receipt_id === current.surface_release?.receipt_id) {
    return '已交付，后续 RGBD 观测确认放置区域已空';
  }
  const transfer = current.transfers?.at(-1);
  const receipt = [current.surface_release, current.container_entry].find(r => r?.receipt_id && r.receipt_id === transfer?.receipt_id);
  if (current.transport_status === 'released') return '已开爪，等待放置观测';
  if (current.transport_status === 'outside_destination') return '放置位置与要求不符';
  if (current.transport_status === 'release_unconfirmed') return '证据不足，仍待核验';
  if (receipt?.verification_basis === 'demo_opening') return 'A 点已到位张爪，落点未观测';
  if (receipt?.verification_basis === 'visual') return '已核验本件与目的地的关系';
  if (receipt && receipt === current.surface_release) return '已交付，之后的位置未测量';
  if (current.box_release_feedback?.source === 'measured_open_at_container_goal'
      && current.box_release_feedback.post_release_metric_pose_measured === false) return '投盒后未检查可见性';
  const latest = record.history?.findLast(e => ['observe_scene','instance_rgbd_grounded','scene_visibility',
    'post_release_position_unconfirmed'].includes(e.kind));
  const frame = latest?.evidence?.observation_id;
  const proposal = current.current_identity_proposal;
  // Some historical table checkpoints omitted the separate table layer from their visible-ID list.
  if (current.kind === 'table' && current.status === 'active' && current.visibility === 'unseen'
      && latest?.kind === 'observe_scene' && latest.evidence.status === 'success' && frame
      && frame === current.reference_observation_id && frame === proposal?.observation_id && proposal.boxes?.['3']
      && record.history.some(e => e.kind === 'instance_rgbd_grounded' && e.evidence?.observation_id === frame
        && e.evidence.group_id === proposal.group_id && e.evidence.generation === proposal.generation)) {
    return '头部掩码已确认此 编号（旧版观测记录误记为未确认）';
  }
  return word(current.visibility ?? 'unknown');
}
export function archiveEntityName(row = {}) {
  const name = objectLabel(row.description);
  if (!row.name && name && name !== row.description) return name;
  return objectLabel(row.name) || [row.color !== 'unknown' && word(row.color), word(row.kind)].filter(Boolean).join('') || objectLabel(row.description) || '物体';
}
function position(state) {
  const point = state?.last_position_measurement?.position_world_m ?? state?.position_world_m;
  return Array.isArray(point) && point.length === 3 ? point.map(v => Number(v).toFixed(3)).join('，') + ' m' : null;
}

export function renderArchiveObjects(board, {objects, selected, onSelect, read, readCapture, isCurrent, snapshot, onSource, observations, openEvidence, snapshots, onSnapshot}) {
  const node = (tag, text, cls) => {
    const el = board.ownerDocument.createElement(tag);
    if (text != null) el.textContent = text;
    if (cls) el.className = cls;
    return el;
  };
  const details = (title, data) => {
    const group = node('details', null, 'memory-disclosure');
    group.append(node('summary', title));
    group.addEventListener('toggle', () => {
      if (group.open && group.childElementCount === 1) group.append(node('pre', JSON.stringify(data, null, 2)));
    });
    return group;
  };
  board.replaceChildren();
  if (!objects.length) {
    board.append(node('p', snapshot ? '这个时刻没有登记实例。' : '此实验尚无登记实例。', 'muted'));
    return;
  }
  const layout = node('div', null, 'memory-layout');
  const list = node('nav', null, 'memory-instances');
  list.setAttribute('aria-label', '登记实例');
  const article = node('article', null, 'memory-record');
  for (const item of objects) {
    const button = node('button', `#${item.id}　${archiveEntityName(item)}`, 'memory-instance');
    button.type = 'button';
    button.dataset.entity = item.id;
    button.setAttribute('aria-pressed', String(item.id === selected));
    button.addEventListener('click', () => { if (item.id !== selected) onSelect(item.id); });
    list.append(button);
  }
  if (snapshot) {
    const source = node('button', '快照原文 →', 'text-action');
    source.addEventListener('click', onSource);
    list.append(source);
  }
  layout.append(list, article);
  board.append(layout);
  const row = objects.find(item => item.id === selected);
  article.append(node('h3', `#${row.id}　${archiveEntityName(row)}`), node('p', '正在读取实例…', 'muted'));
  const load = async () => {
    const record = await read(selected);
    if (!isCurrent() || !board.contains(article)) return;
    const current = record.current ?? {}, initial = record.initial ?? {};
    article.replaceChildren(node('h3', `#${row.id}　${archiveEntityName(row)}`));
    const info = node('dl', null, 'memory-fields');
    const field = (label, value) => { if (value != null && value !== '') info.append(node('dt', label), node('dd', value)); };
    field('实例外观描述', current.description);
    field('实例编号状态', word(current.status ?? 'unknown'));
    field('身份与交付', visibilityText(record));
    const transfer = current.transfers?.at(-1);
    const receipt = [current.surface_release, current.container_entry].find(r => r?.receipt_id && r.receipt_id === transfer?.receipt_id);
    const basis = { demo_opening: 'A 点到位与全开反馈', execution_inferred: '执行推定', visual: receipt?.placement_observation?.source === 'openai_decisions' ? 'Decisions 确认' : 'Responses 确认' };
    const review = current.visual_release?.placement_observation;
    const pendingReview = ['outside_destination', 'awaiting_visual_confirmation', 'release_unconfirmed'].includes(current.transport_status) && review;
    field(pendingReview ? '上一笔交付依据' : '交付依据', basis[receipt?.verification_basis]);
    const object = id => {
      if (id === 'table-position-A') return '桌面 A 位';
      const item = objects.find(o => o.id === String(id));
      return (item ? archiveEntityName(item) + ' ' : '') + '#' + id;
    };
    const destination = pendingReview ? review.destination_id : receipt?.destination_id;
    if (destination) field('计划目的地', object(destination));
    field('本次放置判断', pendingReview ? {no: '已识别原件，位置与要求不符', unknown: '位置或身份待确认'}[review.status] : null);
    field('放置验收观测编号', pendingReview ? review.observation_id : receipt?.placement_observation?.observation_id);
    const recordedOutcome = current.surface_release?.placement_outcome ?? current.container_entry?.placement_outcome ?? current.visual_release?.assessment?.placement_outcome;
    const delivered = ['confirmed', 'execution_assumed', 'direct_success', 'inferred_success'].includes(current.transport_status);
    field('搬运进度', delivered ? word('confirmed') : word(current.transport_status) ?? '没有搬运记录');
    if (delivered && recordedOutcome === 'execution_assumed') {
      field('交付依据', word('execution_assumed'));
    } else if (delivered && recordedOutcome === 'inferred_success') {
      field('交付依据', '根据搬运记录和观测推定');
    } else if (delivered && recordedOutcome === 'direct_success') {
      field('交付依据', '释放后观测确认物体到达目的地');
    }
    field('首次测得的位置（基座系）', position(initial) ?? position(current.initial_reference));
    field('最近一次实测坐标（基座系）', position(current));
    const measurement = current.last_position_measurement;
    field('位置取点', positionSources[measurement?.source] ?? measurement?.source);
    field('位置测量的观测编号', measurement?.observation_id);
    const release = transfer;
    if (release?.release_feedback_id) {
      field('最近一次开爪回执编号', release.release_feedback_id);
      const landing = current.observed_landing;
      if (landing?.release_feedback_id === release.release_feedback_id) {
        const labels = {inside:'位于目的区域', outside:'明确在目的区域外', unconfirmed:'落点待确认'};
        field('释放后的独立落点测量', labels[landing.status]);
        if (Number.isFinite(landing.xy_error_m)) {
          const distance = (landing.xy_error_m * 1000).toFixed(1) + ' mm';
          const offset = landing.xy_offset_m;
          if (Array.isArray(offset) && offset.length === 2 && offset.every(Number.isFinite)) {
            const [dx, dy] = offset.map(v => (v * 1000).toFixed(1));
            field('可见点 XY 中位数与指定点的偏差', `ΔX ${dx} mm，ΔY ${dy} mm，平面距离 ${distance}`);
          } else {
            field('可见点 XY 中位数与指定点的偏差', distance);
          }
        }
      } else {
        field('释放后的独立落点测量', '尚无独立落点记录');
      }
    }
    const reference = current.current_identity_proposal;
    field('身份参考主视角', cameras[current.reference_camera_id] ?? current.reference_camera_id);
    if (reference?.observation_id === current.reference_observation_id && reference?.boxes) {
      field('该次登记有掩码的视角', Object.keys(reference.boxes).map(c => cameras[c] ?? c).join('、'));
    }
    const match = record.history?.findLast(e => e.kind === 'instance_rgbd_grounded'
      && e.evidence?.observation_id === current.reference_observation_id)?.evidence?.history_match;
    const source = match?.source ?? current.identity_source;
    field('最近一次身份登记依据', identitySources[source] ?? source);
    field('身份参考的观测编号', current.reference_observation_id);
    const geometry = current.geometry_reference;
    const assetId = geometry?.cad?.asset_id ?? current.asset_id;
    const model = geometry?.obb ? 'OBB' : geometry?.table ? '桌面 Cuboid' : assetId ? 'CAD · ' + assetId : null;
    if (geometry) {
      const measuredModel = model ?? (measurement?.source === 'rgbd_visible_surface' ? '实测可见点云'
        : measurement?.source?.endsWith('_obb_center') ? '实测点云的 OBB'
        : geometry.source ?? geometry.geometry_source);
      field('最近测得的几何模型', measuredModel);
      if (geometry.observation_id) field('几何测量帧', geometry.observation_id);
    }
    const frameOf = id => observations.find(frame => frame.id === id && frame.captured);
    const evidenceLink = evidence => {
      const frame = frameOf(evidence?.observation_id);
      if (!frame) return;
      const call = frame.calls.find(e => e.data.request_hash && e.data.request_hash === evidence.request_hash);
      if (evidence.request_hash && !call) return;
      const button = node('button', '观测 ' + stamp(frame.time) + ' →', 'text-action');
      button.onclick = () => openEvidence(call ?? frame.calls[0], frame);
      return button;
    };
    const result = pendingReview || (delivered && receipt?.placement_observation);
    const summary = node('div', null, 'memory-summary');
    if (result) {
      const verdict = node('strong', placementSummary({...result, target_id:selected}, object));
      verdict.dataset.verdict = result.status;
      summary.append(verdict);
      const link = evidenceLink(result);
      if (link) summary.append(link);
    } else {
      summary.append(node('strong', word(current.transport_status) ?? visibilityText(record)));
    }
    article.append(summary);
    const measured = frameOf(measurement?.observation_id);
    const metrics = [model];
    if (current.transport_status && !geometry && measurement) {
      metrics.push('移动后未重测位置');
      metrics.push(measured ? '坐标来自 ' + stamp(measured.time) + ' 的历史观测' : '仅有历史坐标');
    } else if (measurement) {
      metrics.push(measured && '实测于 ' + stamp(measured.time), position(current) && '基座 XYZ  ' + position(current));
    }
    article.append(node('p', metrics.filter(Boolean).join('　·　'), 'memory-measurement'));

    // Historical views stop at the selected commit, even if later evidence changes the outcome.
    const changes = node('ol', null, 'memory-changes');
    let last;
    for (const entry of snapshots) {
      const state = entry.event.data?.temporal_memory?.entities?.[selected];
      if (state) {
        const measurementId = state.geometry_reference?.observation_id;
        const status = state.transport_status;
        const key = [state.status, status, state.visibility, state.current_region, measurementId, state.reference_observation_id].join('/');
        if (key !== last) {
          const line = node('li');
          const time = node('button', stamp(entry.event.t_s), 'text-action');
          time.title = '查看快照 #' + entry.event.id;
          time.onclick = () => onSnapshot(entry.event.id);
          const arm = state.last_motion_receipt?.arm;
          const location = state.current_region && status === 'confirmed' ? object(state.current_region) : '';
          const fact = state.status && state.status !== 'active' ? word(state.status)
            : status === 'confirmed' && location ? '交付至' + location
            : word(status) ?? word(state.visibility) ?? word(state.status);
          const frame = frameOf(measurementId);
          const pose = frame ? '观测 ' + stamp(frame.time) : measurementId ? '有几何测量'
            : state.last_position_measurement ? '仅历史坐标' : '—';
          const label = (arm && ['held','released'].includes(status) ? arm + ' 臂 · ' : '') + entry.title;
          line.append(time, node('span', label), node('span', fact), node('span', pose));
          changes.append(line);
          last = key;
        }
      }
      if (snapshot && entry.event.id === snapshot.event.id) break;
    }
    if (changes.childElementCount) {
      const head = node('li', null, 'change-columns');
      for (const label of ['提交时刻', '环节', '物体状态', '位置依据']) head.append(node('span', label));
      changes.prepend(head);
      article.append(changes);
    }
    if (record.captures?.length) {
      const captures = [...record.captures].sort((a,b) => (a.time ?? 0) - (b.time ?? 0));
      const picker = node('select');
      picker.setAttribute('aria-label', '实例掩码观测');
      for (const capture of captures) {
        const frame = frameOf(capture.observation_id);
        const option = node('option', '实例掩码 · ' + (frame ? stamp(frame.time) : capture.observation_id));
        option.value = capture.observation_id;
        picker.append(option);
      }
      picker.selectedIndex = captures.length - 1;
      const toolbar = node('div', null, 'capture-heading');
      const gallery = node('div', null, 'memory-views');
      const source = node('div');
      toolbar.append(picker);
      article.append(toolbar, gallery, source);
      async function renderCapture() {
        const capture = captures[picker.selectedIndex];
        const link = evidenceLink(capture);
        toolbar.querySelector('button')?.remove();
        if (link) { link.textContent = '查看感知与验收 →'; toolbar.append(link); }
        gallery.textContent = '正在读取轮廓…';
        source.replaceChildren();
        try {
          const result = await readCapture(selected, capture.observation_id);
          if (picker.value !== capture.observation_id || !board.contains(article)) return;
          gallery.replaceChildren();
          for (const [camera_id] of REPLAY_CAMERAS) {
            const image = result.views.find(view => view.camera_id === camera_id)?.image;
            if (!image) continue;
            const figure = node('figure'), img = node('img');
            img.src = image;
            img.alt = '相机 ' + camera_id + ' 实测物体 #' + selected + ' 掩码轮廓';
            figure.append(img, node('figcaption', cameras[camera_id] ?? '相机 ' + camera_id));
            gallery.append(figure);
          }
          source.append(details('相机标定与采集时间', capture));
        } catch (error) {
          if (picker.value === capture.observation_id) gallery.textContent = '观测读取失败：' + error.message;
        }
      }
      picker.onchange = renderCapture;
      void renderCapture();
    }
    if (record.history?.length) {
      const history = node('ol', null, 'memory-events');
      for (const event of record.history) {
        const data = event.evidence;
        const kind = event.kind === 'lift_started' && data?.evidence?.source === 'grasp_dispatch_unconfirmed'
          ? 'grasp_execution_unconfirmed' : event.kind;
        const review = ['placement_review','placement_confirmed'].includes(kind);
        const status = review && {yes:'通过', no:'未通过', unknown:'待确认'}[data?.status];
        const label = [word(kind), status, data?.arm && data.arm + ' 臂'].filter(Boolean).join(' · ');
        const item = details(label, event);
        if (status) item.dataset.verdict = data.status;
        const row = node('li');
        const seq = node('span', event.sequence);
        seq.title = '数据库写入顺序' + (event.recorded_at ? ' · ' + event.recorded_at + ' UTC' : '');
        row.append(seq, item);
        const link = evidenceLink(data);
        if (link) row.append(link);
        history.append(row);
      }
      const log = node('details', null, 'memory-disclosure');
      log.append(node('summary', '逐条观测与操作（' + record.history.length + '）'), history);
      log.open = !changes.childElementCount;
      article.append(log);
    }
    const fields = node('details', null, 'memory-disclosure');
    fields.append(node('summary', '身份、交付与测量明细'), info);
    fields.open = Boolean(snapshot && !changes.childElementCount);
    article.append(fields);
    for (const [label, value] of [['转移记录', current.transfers], ['加工记录', current.processing_history],
      ['初始登记字段', record.initial], ['当前实例全部字段', current], ['本次提交的物体记录', record.snapshotHistory]]) {
      if (value && Object.keys(value).length) article.append(details(label, value));
    }
  };
  load().catch(error => { if (isCurrent() && board.contains(article)) article.replaceChildren(node('p', '实例读取失败：' + error.message)); });
  if (snapshot) {
    const memory = snapshot.progress;
    const more = {memory_revision:memory.memory_revision, lost_entity_ids:memory.lost_entity_ids,
      retired_entity_ids:memory.retired_entity_ids, transformations:memory.transformations};
    if (Object.values(more).some(value => value != null)) board.append(details('快照版本、失联、退役和加工关系', more));
  }
}
