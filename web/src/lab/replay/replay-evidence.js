import { displayEntityName, objectLabel, sourceLabel, stationLabel } from './replay-labels.js';
import { modelCallInfo, modelResult } from './replay-story.js';
import { appendModelGraph, modelDeclaration, renderPolicyGraph } from './replay-policy.js';
import { renderTaskBindings } from '../../task/task-ledger.js';

const STAGE_NAMES = { raw_graspgen: 'GraspGen 原始抓姿', generated_front_poses: '生成的天机指端候选', before_ik: '送入 IK 的指端候选', after_plan_grasp: '抓取规划批次', after_ik: '③ 批量 IK 筛选', after_plan_grasp_batch: '④ 批量抓取规划筛选' };
const STATUS_NAMES = { passed: '通过', failed: '未通过', unknown: '未记录判定' };

function imageSource(role) {
  if (role === 'responses_rgb' || role === 'current_camera_boxes_rgb') return '框选请求发送的当帧原始 RGB。';
  if (role === 'catalog_reference') return '实际发送的 CAD 目录预览图，模型编号见图片元数据。';
  if (role?.endsWith('_mask')) return '实际发送的独立主体掩码，标签与对应 RGB 一致。';
  if (role?.endsWith('_depth')) return '实际发送的深度证据，标定与采集时间见原请求。';
  if (role === 'initial_reference_annotations') return '归档中的初始身份参考标注，来源以该次请求记录为准。';
  if (role === 'current_numbered_boxes') return '当前 RGB 上绘有首帧 Responses 返回的候选框和编号。';
  if (role === 'historical_id_annotations') return '历史图像上标注了当时记录的物体 ID。';
  if (role === 'release_target_region_reference') return '当前 RGB 上的目标区域参考投影；不是落定物体测量，也不证明区域未遮挡。';
  if (role === 'current_annotations') return '图中方框标出当前观测的候选，实例归属见该次模型请求的返回。';
  if (role === 'current_candidate_sam_subject') return '当前分割主体图保留原 RGB 的物体轮廓内像素，轮廓外置灰；无损 PNG 随实际模型请求发送，图像本身不证明身份或隐藏几何。';
  if (role === 'current_rgb' || role === 'reference_rgb') return '实际发送的 RGB，包含该次请求采用的有效区域过滤及主体框；具体范围见原请求。';
  if (role === 'verified_product_reference') return '处理结果核验时保存的产物参考 RGB，供模型识别独立产物 ID。';
  if (role?.includes('zoom')) return '程序从已归档 RGB 裁剪的定位图片，实际随请求发送；范围以原请求为准。';
  return '实际模型请求中的图片；旧记录未明确标注框来源，请结合原请求核对。';
}

export function safeArchivePath(path) {
  return typeof path === 'string' && path.length > 0 && !/[\\:\0]/.test(path)
    && path.split('/').every(part => part && part !== '.' && part !== '..');
}

export function extractReplayEvidence(value) {
  const result = { images: [], segmentation: [], candidates: [], models: [] };
  const seen = new Set();
  function visit(item) {
    if (!item || typeof item !== 'object' || seen.has(item)) return;
    seen.add(item);
    if (Array.isArray(item.request?.input)) {
      if (item.endpoint) result.models.push(item);
      let label = item.endpoint ?? '模型输入';
      let frame = 'other';
      let imageRole = null;
      let sourceObservationId = null;
      let cameraId = null;
      let annotationItems = [];
      const messages = [...item.request.input, ...(item.request.questions ?? [])
        .filter(question => Array.isArray(question.instructions))
        .map(question => ({ content: question.instructions, questionName: question.name }))];
      for (const message of messages) {
        if (message.questionName) {
          label = message.questionName;
          frame = 'other';
          imageRole = null;
          sourceObservationId = null;
          cameraId = null;
          annotationItems = [];
        }
        for (const part of message.content ?? []) {
          if (part.type === 'input_text') {
            try {
              const text = JSON.parse(part.text);
              if (text.current_camera) {
                text.camera_id = text.current_camera;
                text.observation_id = text.frame;
                text.frame_role = 'CURRENT';
                text.image_role = text.marked_region ? 'release_target_region_reference' :
                  Object.keys(text.labels ?? {}).length ? 'current_numbered_boxes' : 'responses_rgb';
              } else if (text.historical_frame) {
                text.observation_id = text.historical_frame;
                text.frame_role = 'DATED_REFERENCE';
                text.image_role = 'historical_id_annotations';
              }
              if (text.modality === 'catalog_reference') {
                text.image_role = 'catalog_reference';
                text.frame_role = 'STATIC_REFERENCE';
              }
              if (!text.image_role && text.camera_id && item.endpoint === '/v1/responses') {
                text.image_role = 'responses_rgb';
                text.frame_role = 'CURRENT';
              }
              if (text.image_role) {
                imageRole = text.image_role;
                sourceObservationId = text.observation_id ?? text.source_observation_id ?? null;
                const camera = text.camera_id ?? text.source_camera_id ?? text.camera;
                cameraId = camera == null ? null : String(camera);
                annotationItems = text.items ?? text.original_candidates ?? Object.entries(text.subject_boxes ?? {}).map(([id, bbox]) => ({ id, bbox }));
                frame = text.frame_role === 'CURRENT' || text.image_role.startsWith('current_') ? 'current'
                  : ['BEFORE', 'SAME_CAPTURE', 'DATED_REFERENCE'].includes(text.frame_role) || text.image_role.startsWith('initial_') || text.image_role.startsWith('reference_') || text.image_role.startsWith('historical_') || text.image_role === 'verified_product_reference' ? 'reference' : 'other';
                const roles = { catalog_reference: `CAD 参考 ${text.reference ?? ''}`,
                  current_numbered_boxes: '当前候选框', historical_id_annotations: '历史物体 ID',
                  release_target_region_reference: '当前落点区域', responses_rgb: '本次框选原图', current_rgb: '当前 RGB', current_mask: '当前独立掩码', current_depth: '当前深度',
                  reference_rgb: text.frame_role === 'SAME_CAPTURE' ? '同次采集参考 RGB' : '带日期参考 RGB',
                  reference_mask: '参考掩码', reference_depth: '参考深度',
                  historical_rgb: '历史原始 RGB', historical_mask: '历史独立掩码', historical_depth: '历史深度',
                  initial_reference_annotations: '初始参考 · 身份标注', current_work_area_zoom: '当前 · 工作区放大',
                  current_candidate_sam_subject: `当前 · SAM 主体 ${text.candidate ?? ''}`,
                  drop_bin_region_zoom: `${frame === 'current' ? '当前' : '投放前'} · 盒内放大` };
                label = [camera && `相机 ${camera}`, (roles[text.image_role] ?? text.image_role) + (text.crop_pixels ? ' · 主体裁剪' : '')].filter(Boolean).join(' · ');
              }
            } catch {
              // Camera labels in older archives are plain text, not JSON.
              if (part.text.length < 240 && /camera\s+\d/i.test(part.text)) {
                const camera = /camera\s+(\d)/i.exec(part.text)?.[1];
                cameraId = camera ?? null;
                annotationItems = [];
                const boxInput = item.purpose === 'current_camera_boxes';
                frame = boxInput || /CURRENT/i.test(part.text) ? 'current' : /INITIAL|BEFORE/i.test(part.text) ? 'reference' : 'other';
                imageRole = boxInput ? 'current_camera_boxes_rgb' : /cyan (region|polygon)/i.test(part.text) ? 'region_annotations' : frame === 'current' ? 'current_rgb' : 'reference_rgb';
                sourceObservationId = null;
                const when = frame === 'current' ? '当前' : /INITIAL/i.test(part.text) ? '初始参考' : frame === 'reference' ? '动作前' : '观测';
                label = `相机 ${camera} · ${when} · ${/cyan (region|polygon)/i.test(part.text) ? '区域标注' : '原始 RGB'}`;
              } else if (/^REFERENCE (identity only|target appearance)/.test(part.text)) {
                frame = 'reference';
                imageRole = 'reference_rgb';
                sourceObservationId = null;
                cameraId = null;
                annotationItems = [];
                label = '历史目标外观参考';
              }
            }
          }
          if (part.type === 'input_image' && safeArchivePath(part.image_url?.path)) {
            result.images.push({ ...part.image_url, label: message.questionName ? `${message.questionName} · ${label}` : label,
              frame, imageRole, source: imageSource(imageRole),
              cameraId, annotationItems, questionName: message.questionName ?? null,
              endpoint: item.endpoint, requestHash: item.request_hash, observationId: item.observation_id,
              sourceObservationId: sourceObservationId ?? (frame === 'current' ? item.observation_id : null) });
          }
        }
      }
    }
    if (Array.isArray(item.sam3_queries)) result.segmentation.push(...item.sam3_queries);
    if (item.candidate_replay && typeof item.candidate_replay === 'object') {
      if (item.candidate_replay.stage === 'before_ik' && !item.candidate_replay.pose_filter && item.candidate_replay.all_generated_candidates?.length) {
        result.candidates.push({ ...item.candidate_replay, stage: 'raw_graspgen' });
      }
      result.candidates.push({ ...item.candidate_replay,
        candidates_before_filter: item.candidate_replay.stage === 'generated_front_poses' ? item.candidates : undefined,
        candidate_indices: item.candidate_replay.candidate_indices ?? item.candidate_indices,
        candidate_filters: item.candidate_replay.candidate_filters === undefined
          ? item.candidate_filters : item.candidate_replay.candidate_filters });
    }
    for (const child of Object.values(item)) visit(child);
  }
  visit(value);
  return result;
}

function ikEligibility(row, replay) {
  const result = { ...row, rawStatus: row.status, eligible: null, filterEvidence: null };
  const filters = replay.candidate_filters;
  const reason = detail => [row.reason, detail].filter(Boolean).join(' · ');
  if (filters === undefined) return { ...result,
    reason: reason('后置筛选未归档；仅原始 IK 结果，最终可用性未记录') };
  const validIndex = value => Number.isInteger(value) && value >= 0;
  const invalidList = !Array.isArray(filters) || filters.some(filter => !validIndex(filter?.candidate_index));
  const invalidMapping = !Array.isArray(replay.candidate_indices) || !validIndex(row.index)
    || replay.candidate_indices.filter(index => index === row.index).length !== 1;
  const matches = Array.isArray(filters) ? filters.filter(filter => filter?.candidate_index === row.index) : [];
  result.filterEvidence = invalidList || invalidMapping ? filters : matches.length === 1 ? matches[0] : matches;
  if (invalidList || invalidMapping) return { ...result, status: 'unknown',
    reason: reason('筛选记录或原始候选索引损坏，最终可用性未知') };
  // Only successful raw IK candidates receive post-IK filters in the archive.
  if (!matches.length && row.status === 'failed') return { ...result, eligible: false,
    reason: reason('原始 IK 未通过，未进行后置筛选') };
  if (matches.length !== 1 || typeof matches[0].accepted !== 'boolean') return { ...result, status: 'unknown',
    reason: reason(matches.length > 1 ? '筛选记录重复，最终可用性未知' : '筛选记录缺失或损坏，最终可用性未知') };
  const filter = matches[0];
  const eligible = !filter.accepted || row.status === 'failed' ? false : row.status === 'passed' ? true : null;
  return { ...result, eligible, status: eligible === null ? 'unknown' : eligible ? 'passed' : 'failed',
    reason: reason(typeof filter.reason === 'string' ? filter.reason : filter.accepted ? '后置筛选通过' : '后置筛选未通过') };
}

export function candidateRows(replay) {
  if (replay.stage === 'raw_graspgen') {
    return (replay.all_generated_candidates ?? []).map(candidate => ({
      index: candidate.index, score: candidate.score, matrix: candidate.T_world_tcp, status: 'unknown',
      reason: replay.prepare_all_generated || candidate.index < replay.requested_candidate_count
        ? '进入本轮预筛选' : '超出本轮采样池预算，未送入预筛选',
      sourceBatch: candidate.source_batch, sourceIndex: candidate.source_index,
    }));
  }
  if (replay.stage === 'generated_front_poses' || replay.stage === 'before_ik') {
    const candidates = replay.stage === 'generated_front_poses' ? replay.candidates_before_filter : replay.candidates_before_ik;
    return (candidates ?? []).map(candidate => ({
      index: candidate.index, score: candidate.score, matrix: candidate.T_world_tcp,
      graspgenIndex: candidate.graspgen_index, rollDeg: candidate.roll_variant_deg,
      beforeInsertion: candidate.T_world_tcp_before_insertion,
      status: replay.pose_filter ? 'passed' : 'unknown',
      reason: Number.isFinite(candidate.rag_contact?.maximum_opening_m)
        ? `夹爪张开内宽 ${(candidate.rag_contact.maximum_opening_m * 1000).toFixed(2)} mm` : (replay.cad_library ? '已配准的 CAD 指端位姿' : '已换算的指端位姿'),
    }));
  }
  const items = new Map((replay.response?.items ?? []).map(item => [item.candidate_index, item]));
  return (replay.request?.goal_matrices_world ?? []).map((matrix, localIndex) => {
    const item = items.get(localIndex);
    const candidate = replay.planning_candidates?.[localIndex];
    const row = { index: replay.candidate_indices?.[localIndex] ?? localIndex, localIndex, matrix,
      graspgenIndex: candidate?.graspgen_index, rollDeg: candidate?.roll_variant_deg,
      status: item?.success === true ? 'passed' : item?.success === false ? 'failed' : 'unknown',
      reason: item?.error ?? item?.status ?? '', result: item };
    return replay.stage === 'after_ik' ? ikEligibility(row, replay) : row;
  });
}

export function candidateCloudSources(replay) {
  const sources = [];
  const available = reference => Array.isArray(reference) || reference?.type === 'ndarray';
  const cameraNames = {'1': '右腕', '2': '左腕', '3': '头部'};
  const selection = replay.measurement_camera_selection;
  const camera = cameraNames[selection?.selected_camera_id ?? replay.graspgen_input_cloud?.camera_id];
  const rule = {
    head_only: '仅使用头部相机掩码深度。',
    task1_left_wrist_only: 'task 1 从左盒取粉件，固定使用左腕掩码深度。',
    demo_left_wrist_only: 'task 1 从左盒取粉件，固定使用左腕掩码深度。',
  }[selection?.policy] ?? '';
  const composition = {
    best_single_mask_rgbd: [camera ?? '单视角', rule + '点云中心和模型输入均由该路实测点计算。'],
    height_completed: ['测量 + 先验补全', '真实提交数组包含测量点和按高度先验构造的点，不是全部实测。'],
    associated_mask_rgbd: ['实测点', '该实例当帧掩码内的实测深度点。T_world_cloud 将请求点还原到世界系。'],
    measured: ['实测点', '真实提交数组使用测量点；按归档的 T_world_cloud 还原世界坐标。'],
  }[replay.graspgen_input_source] ?? ['构成未归档', '使用归档的真实请求数组；输入构成未归档，无法断言全部为实测。'];
  const contributions = selection?.contributed_points_by_camera;
  if (contributions && replay.graspgen_input_source === 'associated_mask_rgbd') {
    composition[1] += ' 去重后' + Object.entries(contributions)
      .map(([camera, count]) => `${cameraNames[camera] ?? camera} ${count} 点`).join('，') + '。';
  }
  if (replay.T_world_cloud) {
    for (const [id, title, key] of [
      ['graspgen-object', 'GraspGen 实际物体输入', 'object_points_camera_m'],
      ['graspgen-scene', 'GraspGen 实际场景输入', 'scene_points_camera_m'],
    ]) {
      const reference = replay.graspgen_request?.[key];
      if (available(reference)) sources.push({
        id, label: id === 'graspgen-object' ? `${title}（${composition[0]}）` : title,
        description: id === 'graspgen-object' ? composition[1]
          : '真实提交的场景请求数组，按归档的 T_world_cloud 还原世界坐标；物体输入的高度补全标记不应用于此场景数组。',
        reference, transform: replay.T_world_cloud,
      });
    }
  }
  if (available(replay.measured_points_world_m)) sources.push({
    id: 'measured', label: '原始测量目标点云',
    description: '原始目标测量点，未加入高度先验构造点；与实际 GraspGen 请求数组分开查看。',
    reference: replay.measured_points_world_m, transform: null,
  });
  if (available(replay.completed_geometry_points_world_m)) sources.push({
    id: 'completed', label: '补全几何全集（测量 + 先验补全）',
    description: '包含测量前缀和先验构造点的完整几何集合；不是全部实测，也不替代实际 GraspGen 请求数组。',
    reference: replay.completed_geometry_points_world_m, transform: null,
  });
  return sources;
}

export function createReplayEvidence(container, { request, fileUrl, document = container.ownerDocument, onFile } = {}) {
  let revision = 0;
  let cloudOperation = 0;
  const viewers = new Map();
  const cloudOperations = new Map();
  const element = (tag, text = '', className = '') => {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    return node;
  };
  const section = (title, open = false) => {
    const details = element('details', '', 'evidence-section');
    details.open = open;
    details.append(element('summary', title));
    container.append(details);
    return details;
  };
  function clear() {
    revision += 1;
    for (const viewer of viewers.values()) viewer.dispose();
    viewers.clear();
    cloudOperations.clear();
    container.replaceChildren();
  }
  async function array(runId, reference) {
    if (Array.isArray(reference)) return { data: reference, sampled: false, shape: [reference.length] };
    if (reference?.type !== 'ndarray' || !safeArchivePath(reference.path)) throw new Error('此历史记录没有可读取的数组证据');
    const query = new URLSearchParams({ path: reference.path, key: reference.key });
    return request(`/api/experiments/${encodeURIComponent(runId)}/arrays?${query}`);
  }
  async function renderMask(runId, proposal, parent, operation) {
    const message = element('p', '正在读取原始掩码…', 'muted');
    parent.append(message);
    try {
      const payload = await array(runId, proposal.mask);
      if (operation !== revision) return;
      const rows = payload.data;
      const height = rows.length, width = rows[0]?.length;
      if (!width || !height || payload.sampled) throw new Error('掩码尺寸无效');
      const canvas = element('canvas', '', 'evidence-mask');
      canvas.width = width; canvas.height = height;
      canvas.setAttribute('aria-label', 'SAM3 原始二值掩码，粉色为提议区域');
      const context = canvas.getContext('2d');
      const pixels = context.createImageData(width, height);
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          const offset = (y * width + x) * 4;
          const active = Boolean(rows[y][x]);
          pixels.data.set(active ? [235, 113, 174, 255] : [12, 22, 32, 255], offset);
        }
      }
      context.putImageData(pixels, 0, 0);
      message.textContent = `${width} × ${height} 原始掩码 · 提议不代表已确认身份`;
      parent.append(canvas);
    } catch (error) { if (operation === revision) message.textContent = `掩码不可用：${error.message}`; }
  }
  async function renderCloud(runId, cloudReference, rows, parent, operation, transform = null, sourceLabel = '') {
    const cloudRevision = ++cloudOperation;
    cloudOperations.set(parent, cloudRevision);
    const message = element('p', '正在读取点云…', 'muted');
    const viewport = element('div', '', 'evidence-cloud');
    parent.append(message, viewport);
    try {
      const [payload, module] = await Promise.all([array(runId, cloudReference), import('./replay-cloud.js')]);
      if (operation !== revision || cloudRevision !== cloudOperations.get(parent)) return null;
      viewers.get(parent)?.dispose();
      const points = transform ? payload.data.map(point => transform.slice(0, 3).map(row =>
        row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3])) : payload.data;
      const activeViewer = module.createReplayCloud(viewport, { points, candidates: rows });
      viewers.set(parent, activeViewer);
      const shown = payload.data.length;
      message.textContent = `${sourceLabel ? sourceLabel + '。' : ''}世界坐标 / 米 · 显示 ${shown} / ${payload.shape[0]} 点${payload.sampled ? ' · 按原始索引均匀抽样' : ''} · 拖动旋转，右键平移，滚轮缩放`;
      const home = element('button', '适合点云', 'button');
      home.addEventListener('click', () => activeViewer.fit());
      parent.append(home);
      return activeViewer;
    } catch (error) { if (operation === revision) message.textContent = `3D 证据不可用：${error.message}`; }
  }
  async function show(runId, events, { values = [], displayedSurvey, labels } = {}) {
    clear();
    const operation = revision;
    const status = element('p', '正在读取节点证据…', 'muted');
    container.append(status);
    const paths = [...new Set(events.flatMap(event => [
      event.artifact, event.data?.artifact, event.data?.observation_artifact,
    ]).filter(path => safeArchivePath(path) && path.endsWith('.json')))];
    const failures = [];
    const loaded = await Promise.all(paths.map(async path => {
      try { return await request(fileUrl(runId, path)); }
      catch (error) { failures.push(`${path}: ${error.message}`); return null; }
    }));
    if (operation !== revision) return;
    const evidence = extractReplayEvidence([...values, ...loaded]);
    status.textContent = [evidence.images.length && `${evidence.images.length} 张输入图像`, evidence.segmentation.length && `${evidence.segmentation.length} 次 SAM3 查询`, evidence.candidates.length && `${evidence.candidates.length} 份候选结果`].filter(Boolean).join(' · ') || '此节点没有归档图片、分割或候选数据。';
    if (failures.length) container.append(element('p', `部分证据读取失败：${failures.join('；')}`, 'inline-warning'));
    const reviewing = container.dataset.id === 'observation-model-evidence';
    if (evidence.models.length && (reviewing || evidence.models.some(archive => archive.purpose === 'route_task'))) status.remove();
    function appendModelInputs(model, provider, callImages) {
      const images = element('details', '', 'evidence-section');
      images.append(element('summary', `本次 ${provider} 输入 · ${callImages.length} 张`));
      const grid = element('div', '', 'evidence-images');
      const filter = element('select');
      filter.setAttribute('aria-label', '模型输入图片时刻');
      const frames = new Set(callImages.map(image => image.frame));
      for (const [value, title] of [['all', '全部实际输入（按发送顺序）'], ['current', '当前画面'], ['reference', '初始 / 动作前参考'], ['other', '其他观测输入']]) {
        if (value !== 'all' && !frames.has(value)) continue;
        const option = element('option', title); option.value = value; filter.append(option);
      }
      filter.value = 'all';
      const figures = [];
      for (const [index, image] of callImages.entries()) {
        const figure = element('figure');
        const link = element('a');
        link.href = fileUrl(runId, image.path); link.dataset.previewImage = '';
        const img = element('img'); img.src = link.href; img.alt = `${image.label} · 输入 ${index + 1}`; img.loading = 'lazy';
        link.append(img);
        const metadata = element('details');
        metadata.append(element('summary', '图片来源与校验值'), element('p', `SHA-256 ${image.sha256 ?? '未归档'} · 请求绑定观测 ${image.observationId ?? '未归档'} · 图片源采集 ${image.sourceObservationId ?? '未独立记录，请核对参考类型与原请求'}`, 'evidence-hash'));
        metadata.append(element('p', image.source, 'muted'));
        figure.append(element('figcaption', `${index + 1}. ${image.label}`), link, metadata);
        figure.hidden = filter.value !== 'all' && image.frame !== filter.value;
        figures.push({ figure, frame: image.frame });
        grid.append(figure);
      }
      filter.addEventListener('change', () => { for (const item of figures) item.figure.hidden = filter.value !== 'all' && item.frame !== filter.value; });
      images.append(filter, grid);
      model.append(images);
    }
    for (const archive of evidence.models) {
      const info = modelCallInfo(archive);
      const result = modelResult(archive);
      const callImages = extractReplayEvidence(archive).images;
      const count = result.cameraBoxes && '三路合计 ' + result.cameraBoxes.length + ' 个框';
      const title = reviewing ? count || '本次回答' : [info.type, info.purpose, count].filter(Boolean).join(' · ');
      const model = section(title, true);
      if (info.type === 'Decisions') {
        const state = element('details');
        const texts = archive.request.input.flatMap(message => message.content ?? [])
          .filter(part => part.type === 'input_text').map(part => {
            try { return JSON.parse(part.text); } catch { return part.text; }
          });
        const grounding = texts.find(text => text && typeof text === 'object' && text.proposal_overlap);
        if (grounding) {
          const metrics = element('details');
          metrics.append(element('summary', '任务定位 · 提案框、当前分组与同图 IoU'),
            element('p', '方向以机器人固定坐标系为准。IoU 仅作证据。无框时显示空值，0 表示已比较但不重叠。候选编号和分组编号不是永久 ID。', 'muted'),
            element('pre', JSON.stringify({ selection: grounding.selection, groups: grounding.groups,
              proposal_labels: grounding.proposal_labels, overlap: grounding.proposal_overlap,
              mask_pairs: grounding.mask_pairs, references: grounding.resolved_references }, null, 2), 'candidate-detail'));
          model.append(metrics);
        }
        state.append(element('summary', archive.purpose === 'route_task' ? '任务原文' : '输入状态与图片元数据'),
          element('pre', JSON.stringify(texts, null, 2), 'candidate-detail'));
        const questions = element('details');
        questions.append(element('summary', '问题列表'),
          element('pre', JSON.stringify(archive.request.questions, null, 2), 'candidate-detail'));
        model.append(state, questions);
      }
      if (info.failed) model.append(element('p', `调用失败：${archive.error ?? `HTTP ${archive.http_status}`}`, 'inline-error'));
      const source = sourceLabel(result.scene);
      if (source && source !== displayedSurvey) model.append(element('p', source));
      if (!source && typeof result.sourceEmpty === 'boolean') {
        model.append(element('p', result.sourceEmpty ? '模型判断来源完整可见且无余件。' : '模型未确认来源已清空。'));
      }
      for (const [id, review] of Object.entries(result.scene?.station_review ?? {})) {
        const label = stationLabel(id, review);
        if (label) model.append(element('p', label));
      }
      if (result.missingSubjects.length) {
        model.append(element('p', `首帧三台相机均未见任务所需物体：${result.missingSubjects.join('、')}。任务已停止。`));
      }
      if (result.cameraBoxes !== null) {
        const grid = element('div', '', 'evidence-images camera-box-grid');
        model.append(grid);
        const key = new Map();
        const legend = element('ul', '', 'box-key');
        if (reviewing && result.cameraBoxes.length) {
          for (const box of result.cameraBoxes) {
            const id = String(box.history);
            const matched = labels?.has(id);
            const name = matched ? displayEntityName(id, labels) : box.quote || objectLabel(box.category);
            const token = matched ? '#' + id : name;
            if (!key.has(token)) {
              const mark = matched ? token : '框' + (key.size + 1);
              key.set(token, mark);
              const item = element('li');
              item.append(element('strong', mark), name);
              legend.append(item);
            }
            box.mark = key.get(token);
          }
          if (result.cameraBoxes.some(box => box.mark.startsWith('#'))) legend.prepend(element('li', '模型关联的历史 ID', 'muted'));
          else legend.prepend(element('li', '框对应的任务描述', 'muted'));
          model.append(legend);
        }
        for (const [camera, name] of [['3', '头部相机'], ['2', '左腕相机'], ['1', '右腕相机']]) {
          const boxes = result.cameraBoxes.filter(box => box.camera === camera);
          const input = callImages.find(image => image.frame === 'current' && image.cameraId === camera);
          const figure = element('figure');
          figure.append(element('figcaption', `${name} · ${boxes.length} 个框`));
          if (input) {
            const view = element(reviewing ? 'button' : 'div', '', 'camera-box-view');
            if (reviewing) {
              view.setAttribute('aria-label', '放大或还原' + name + '标注');
              view.setAttribute('aria-pressed', 'false');
              view.onclick = () => {
                const large = figure.classList.toggle('enlarged');
                view.setAttribute('aria-pressed', String(large));
              };
            }
            const image = element('img');
            image.alt = `${name} · ${info.type} 返回框`;
            image.src = fileUrl(runId, input.path);
            view.append(image);
            for (const {mark, category, bbox: [x, y, right, bottom]} of boxes) {
              const box = element('span', '', 'returned-camera-box');
              Object.assign(box.style, {left: `${100*x}%`, top: `${100*y}%`,
                width: `${100*(right-x)}%`, height: `${100*(bottom-y)}%`});
              const name = category.split(' · ').map(objectLabel).join(' · ');
              box.title = name;
              if (reviewing && y > 0.13 && (right - x < 0.16 || bottom - y < 0.14)) box.classList.add('small-target');
              if (x > 0.75) box.classList.add('at-right');
              box.append(element('small', mark ?? name));
              view.append(box);
            }
            figure.append(view);
          } else figure.append(element('p', '此相机的请求原图未归档。', 'muted'));
          if (boxes.length) {
            const coordinates = element('details');
            coordinates.append(element('summary', '返回框坐标（左上与右下）'));
            for (const box of boxes) coordinates.append(element('p', `${box.category} · [${(box.rawBox ?? box.bbox).join(', ')}] · ${box.rawBox ? '0–1000' : '0–1'}`));
            figure.append(coordinates);
          }
          grid.append(figure);
        }
      }
      if (result.objects) {
        const objects = result.objects;
        if (objects.task_bindings) renderTaskBindings(model, objects.task_bindings);
        const reason = objects.task_spec?.reason ?? objects.task?.reason;
        if (reason) model.append(element('p', reason));
        const entities = element('details');
        const inventory = objects.scene_inventory ?? objects.entities ?? [];
        entities.append(element('summary', `场景提案 · ${inventory.length} 项`));
        for (const entity of inventory) entities.append(element('p', `${entity.proposal_id ?? entity.id ?? entity.ref} · 相机 ${entity.camera_id ?? '—'} · ${objectLabel(entity.description ?? entity.kind)}`));
        for (const selector of objects.task_selectors ?? []) entities.append(element('p', `任务引用 ${selector.ref} · ${selector.requested_attributes}`));
        if (inventory.length || objects.task_selectors?.length) model.append(entities);
        if (archive.purpose === 'compile_task') appendModelGraph(model, modelDeclaration(archive).graph);
        const program = element('details');
        const graph = objects.policy_graph ?? objects.graph;
        program.append(element('summary', graph ? (archive.purpose === 'initial_scene' ? '固化 Graph 与本帧绑定' : 'Graph 编译记录') : '结构化结果'));
        if (graph && archive.graph_proposal) {
          const tree = element('div', '', 'policy-tree');
          renderPolicyGraph(tree, graph);
          program.append(tree);
        }
        program.append(element('pre', JSON.stringify(graph ?? objects, null, 2), 'candidate-detail'));
        model.append(program);
      }
      if (result.answers.length) {
        model.append(element('p', `${result.answers.length} 个问题 · 以下是模型原始返回，不等同于整段动作的最终验收。`, 'muted'));
        const answers = result.answers.length > 4 ? element('details') : element('div');
        if (result.answers.length > 4) answers.append(element('summary', `展开 ${result.answers.length} 项身份判断`));
        for (const answer of result.answers) {
          const row = element('article', '', 'model-answer');
          row.append(element('strong', answer.title), element('p', answer.instructions));
          if (answer.type === 'predicate') row.append(element('p', `该命题成立的概率：${Number.isFinite(answer.probability) ? `${(answer.probability * 100).toFixed(1)}%` : '未归档'}`, 'answer-value'));
          else if (answer.type === 'refusal') row.append(element('p', '模型拒答：未提供概率，不作为否定或成功。', 'answer-value'));
          else {
            row.append(element('p', `模型选择 ${answer.choiceLabel ?? '未归档'}`, 'answer-value'));
            row.append(element('p', `所选项概率 ${Number.isFinite(answer.choiceProbability) ? answer.choiceProbability.toFixed(3) : '未返回概率分布'} · confidence ${Number.isFinite(answer.confidence) ? answer.confidence : '未返回'}（单独返回字段）`));
            const distribution = element('ul', '', 'choice-probabilities');
            for (const option of answer.optionProbabilities) {
              distribution.append(element('li', `${option.value} · ${Number.isFinite(option.probability) ? option.probability.toFixed(3) : '概率未返回'}${option.description ? ` · ${option.description}` : ''}`));
            }
            row.append(distribution);
          }
          if (answer.check) {
            const check = answer.check;
            const reason = ({ predicate_probability_uncertain: '概率处于不确定区间',
              binary_probability_argmax: '二值概率取较大项',
              equal_binary_probabilities: '二值概率平分，保留未知结果',
              choice_probability_argmax: '各选项概率取最大项，置信度仅归档',
              service_selected_choice: '采用服务返回选项，概率分布未返回，置信度仅归档',
              model_unknown_or_equal_maxima: '未知选项的概率最高或最大值平分',
              choice_confidence_below_threshold: '所选答案未达到事实确认阈值',
              model_selected_unknown: '模型明确选择未知', model_refusal: '模型拒答，无概率',
              predicate_probability_gate: '命题概率通过肯定或否定阈值', confidence_gate: '事实选项通过阈值',
              operation_proposal: '操作建议，由 Skill 继续检查执行条件' })[check.reason] ?? check.reason ?? '按该 Skill 的判定规则';
            let rule = '';
            if (check.selected_value) rule = `；采用选项：${check.selected_value}`;
            if (Number.isFinite(check.threshold) && check.reason !== 'model_refusal') {
              rule = Number.isFinite(check.negative_threshold)
                ? `；yes ${check.comparison ?? '≥'} ${check.threshold}，no ${check.negative_comparison ?? '≤'} ${check.negative_threshold}` : `；确认阈值 ${check.comparison ?? '≥'} ${check.threshold}`;
            }
            row.append(element('p', `程序判定：${check.status} · ${reason}${rule}`, 'muted'));
          }
          const question = element('details');
          question.append(element('summary', '原始回答'),
            element('pre', JSON.stringify(archive.response.answers.find(item => item.name === answer.name), null, 2), 'candidate-detail'));
          row.append(question);
          answers.append(row);
        }
        model.append(answers);
      } else if (result.cameraBoxes === null && !result.objects && !result.missingSubjects.length) model.append(element('p', '完整结构化回答未归档；请检查原始 JSON。', 'muted'));
      if (callImages.length) appendModelInputs(model, info.type, callImages);
    }
    const sam = evidence.segmentation.length ? section(`SAM3 提示与掩码 · ${evidence.segmentation.length} 次`) : element('div');
    sam.append(element('p', 'SAM3 给出每个候选掩码的分数。掩码 IoU 是交集像素数除以并集像素数，用于比较轮廓重合程度。', 'muted'));
    for (const query of evidence.segmentation) {
      const item = element('details', '', 'sam-query');
      const proposals = query.proposals;
      item.append(element('summary', `相机 ${query.camera_id ?? '—'} · ${query.prompt ?? '提示未归档'} · ${Array.isArray(proposals) ? proposals.length : '未记录'} 个提议`),
        element('p', `${query.cache_hit ? '同帧缓存' : '分割调用'} · RGB SHA-256 ${query.rgb_sha256 ?? '未归档'}`, 'evidence-hash'));
      if (!Array.isArray(proposals)) item.append(element('p', '旧记录仅保存了查询元数据，没有掩码。', 'muted'));
      for (const [index, proposal] of (proposals ?? []).entries()) {
        const row = element('div', '', 'sam-proposal');
        row.append(element('p', `提议 ${index + 1} · score ${Number.isFinite(proposal.score) ? proposal.score.toFixed(4) : '未知'} · ${proposal.identity_status ?? '身份未记录'}`));
        const mask = element('button', '查看掩码', 'button');
        mask.addEventListener('click', () => { mask.disabled = true; void renderMask(runId, proposal, row, operation); });
        row.append(mask);
        if (proposal.points_world_m) {
          const cloud = element('button', '查看提议点云', 'button');
          cloud.addEventListener('click', async () => {
            cloud.disabled = true;
            await renderCloud(runId, proposal.points_world_m, [], row, operation);
          });
          row.append(cloud);
        }
        item.append(row);
      }
      sam.append(item);
    }
    const candidates = evidence.candidates.length ? section(`抓取候选与筛选 · ${evidence.candidates.length} 份`, true) : element('div');
    for (const replay of evidence.candidates) {
      const rows = candidateRows(replay);
      const item = element('details', '', 'candidate-evidence');
      const round = Number.isInteger(replay.sampling_round) && replay.sampling_round > 0
        ? ` · 采样第 ${replay.sampling_round} 轮` : '';
      item.append(element('summary', `${STAGE_NAMES[replay.stage] ?? replay.stage}${round} · ${replay.target_id ?? '目标 ID 未记录'} · ${rows.length} 个候选`));
      const arm = replay.arm === 'A' ? '左臂 A' : replay.arm === 'B' ? '右臂 B'
        : replay.stage === 'generated_front_poses' ? '双臂共用的指端坐标系' : '执行臂未归档';
      item.append(element('p', `${arm} · 工具坐标轴 X 红、Y 绿、Z 蓝`, 'muted'));
      if (rows.some(row => Number.isInteger(row.graspgenIndex))) {
        item.append(element('p', '每个 GraspGen 原始抓姿展开为 0° 和 180° 两个方向。候选编号区分方向，原始编号用于追溯模型输出。', 'muted'));
      } else if (round) {
        item.append(element('p', '候选编号保留本轮原始索引。不同轮次的同一编号表示不同候选。', 'muted'));
      }
      if (replay.pose_filter && replay.stage === 'before_ik') {
        const { input_count, axis_accepted_count, pad_accepted_count, accepted_count, rejected_count } = replay.pose_filter;
        const steps = [`输入 ${input_count}`];
        if (replay.pose_filter.axis_limits_active === false) steps.push('姿态限制关闭');
        else if (Number.isInteger(axis_accepted_count)) steps.push(`姿态通过 ${axis_accepted_count}`);
        if (Number.isInteger(pad_accepted_count)) steps.push(`指垫开口通过 ${pad_accepted_count}`);
        steps.push(`最终通过 ${accepted_count}`);
        item.append(element('p', `${steps.join(' → ')}，共排除 ${rejected_count} 个候选。`, 'muted'));
      } else if (replay.stage === 'generated_front_poses') {
        const source = replay.cad_library ? 'CAD 离线库' : 'GraspGen';
        item.append(element('p', `${source} 提供 ${replay.raw_candidate_count} 个位姿，${rows.length} 个进入执行臂方向筛选。`, 'muted'));
      } else if (replay.stage === 'raw_graspgen') {
        item.append(element('p', `归档共 ${rows.length} 个原始候选。`, 'muted'));
      } else {
        item.append(element('p', `${rows.filter(row => row.status === 'passed').length} 通过 · ${rows.filter(row => row.status === 'failed').length} 未通过 · ${rows.filter(row => row.status === 'unknown').length} 未记录判定`, 'muted'));
      }
      if (replay.stage === 'after_ik') item.append(element('p', replay.candidate_filters === undefined
        ? '后置筛选未归档：此处仅原始 IK 结果，最终可用性未记录。'
        : '此处显示已归档 IK 后筛选的最终可用性；原始 IK 结果和筛选证据保留在详情。缺失、重复或损坏的筛选判定保持未知。', 'muted'));
      const controls = element('div', '', 'evidence-candidate-controls');
      const cloudSource = element('select'); cloudSource.setAttribute('aria-label', '点云证据来源');
      const cloudSources = candidateCloudSources(replay);
      for (const [index, source] of cloudSources.entries()) {
        const option = element('option', source.label); option.value = String(index); cloudSource.append(option);
      }
      cloudSource.value = '0';
      const sourceNote = element('p', cloudSources[0]?.description ?? '此阶段未归档可查看的点云。', 'evidence-source-note');
      if (replay.completion_provenance && Object.keys(replay.completion_provenance).length) {
        const provenance = replay.completion_provenance;
        const count = value => Number.isInteger(value) && value >= 0 ? value : '未归档';
        const distance = value => Number.isFinite(value) ? `${value} m` : '未归档';
        const details = element('details', '', 'completion-provenance');
        details.append(element('summary', '高度补全来源与点数（归档原文）'),
          element('p', `补全集：实测 ${count(provenance.measured_point_count)} 点 + 构造 ${count(provenance.synthetic_point_count)} 点；高度先验 ${distance(provenance.height_prior_m)}；支撑面 Z ${distance(provenance.support_z_m)}。`),
          element('pre', JSON.stringify(provenance, null, 2), 'candidate-detail'));
        item.append(details);
      } else if (replay.graspgen_input_source === 'height_completed') {
        item.append(element('p', '已标记使用高度补全，但补全来源细节未归档。', 'muted'));
      }
      if (replay.graspgen_input_sampling) {
        const sampling = replay.graspgen_input_sampling;
        const count = value => Number.isInteger(value) && value >= 0 ? value : '未归档';
        const spacing = Number.isFinite(sampling.spacing_m) ? `${sampling.spacing_m * 1000} mm` : '未归档';
        const details = element('details', '', 'graspgen-sampling-provenance');
        details.append(element('summary', 'GraspGen 专用表面采样（归档原文）'),
          element('p', `原补全集 ${count(sampling.source_geometry_point_count)} 点，另加 ${count(sampling.added_surface_point_count)} 个先验表面点，实际提交 ${count(sampling.actual_point_count)} 点。点间距 ${spacing}；这些新增点不是实测深度，也不改变地图体素。`),
          element('pre', JSON.stringify(sampling, null, 2), 'candidate-detail'));
        item.append(details);
      }
      const filter = element('select'); filter.setAttribute('aria-label', '候选结果筛选');
      for (const [value, label] of [['all', '全部候选'], ['passed', '通过'], ['failed', '未通过'], ['unknown', '未记录判定']]) {
        const option = element('option', label); option.value = value; filter.append(option);
      }
      const select = element('select'); select.setAttribute('aria-label', '选择候选编号');
      const draw = element('button', '打开 3D 点云与候选', 'button');
      draw.disabled = cloudSources.length === 0;
      const display = element('div');
      const details = element('pre', '', 'candidate-detail');
      let candidateViewer = null;
      let selectedRows = rows;
      cloudSource.addEventListener('change', () => {
        cloudOperations.set(display, ++cloudOperation);
        viewers.get(display)?.dispose();
        viewers.delete(display);
        candidateViewer = null;
        display.replaceChildren();
        sourceNote.textContent = `${cloudSources[Number(cloudSource.value)]?.description ?? '点云未归档'} 点击打开 3D 查看此来源。`;
      });
      const visibleRows = () => select.value === '' ? selectedRows
        : selectedRows.filter(row => String(row.index) === select.value);
      function refreshRows() {
        selectedRows = rows.filter(row => filter.value === 'all' || row.status === filter.value);
        select.replaceChildren();
        details.textContent = '';
        const all = element('option', `全部 ${selectedRows.length} 个`); all.value = ''; select.append(all);
        for (const row of selectedRows) {
          const eligibility = replay.stage === 'after_ik' ? ` · 最终可用 ${row.eligible === null ? '未知' : row.eligible ? '是' : '否'}` : '';
          const origin = Number.isInteger(row.graspgenIndex) ? ` · 原始 #${row.graspgenIndex} · ${row.rollDeg}°` : '';
          const option = element('option', `#${row.index}${origin} · ${STATUS_NAMES[row.status]}${eligibility}${Number.isFinite(row.score) ? ` · score ${row.score.toFixed(4)}` : ''}`);
          option.value = String(row.index); select.append(option);
        }
      }
      filter.value = 'all'; refreshRows();
      filter.addEventListener('change', () => { refreshRows(); candidateViewer?.setCandidates(selectedRows); });
      select.addEventListener('change', () => {
        const chosen = selectedRows.filter(row => String(row.index) === select.value);
        candidateViewer?.setCandidates(select.value === '' ? selectedRows : chosen);
        details.textContent = chosen.length ? JSON.stringify(chosen[0], null, 2) : '';
      });
      draw.addEventListener('click', async () => {
        display.replaceChildren();
        const source = cloudSources[Number(cloudSource.value)];
        if (!source) return;
        sourceNote.textContent = source.description;
        const rendered = await renderCloud(runId, source.reference, visibleRows(), display, operation,
          source.transform, source.label);
        if (rendered) {
          candidateViewer = rendered;
          candidateViewer.setCandidates(visibleRows());
        }
      });
      item.append(element('p', '绿色为该阶段返回通过，红色为未通过，黄色为未知。工具线框仅标示候选位姿；后续碰撞、轨迹和执行验证另有记录。', 'muted'));
      controls.append(cloudSource, filter, select, draw);
      item.append(controls, sourceNote, display, details);
      candidates.append(item);
    }
    if (paths.length && onFile) {
      const files = section(`原始 JSON · ${paths.length} 个`);
      for (const path of paths) {
        const button = element('button', path, 'stage-button');
        button.addEventListener('click', () => onFile(path)); files.append(button);
      }
    }
  }
  return { show, clear, dispose: clear };
}
