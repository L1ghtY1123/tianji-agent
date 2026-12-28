// Display names come only from archived objects. They never rebind an instance.
import { SKILL_LABELS } from '../../task/action-names.js';
export { SKILL_LABELS };
export const REPLAY_CAMERAS = [['2', '左腕相机'], ['3', '头部相机'], ['1', '右腕相机']];

export function archivedEntityLabels(events = []) {
  const labels = new Map();
  for (const event of events) {
    const progress = event.data?.task_progress;
    if (!progress) continue;
    for (const records of [progress.scene_entities, progress.entities, progress.objects]) {
      for (const entity of Array.isArray(records) ? records : Object.values(records ?? {})) {
        const label = entity.description || entity.name;
        if (entity.id && label && !labels.has(entity.id)) labels.set(entity.id, label);
      }
    }
  }
  return labels;
}

// Translate known catalogue and detector phrases only. Never rewrite free-form user descriptions.
const entityNames = {
  'black rectangular housing': '黑色壳体', 'blue rectangular bin': '蓝色料盒',
  'table surface': '桌面', 'central white tabletop': '中间白色桌面',
  'pink wrapped object': '粉色包装物', 'pink object': '粉色物体', 'pink object at right': '右侧粉色物体',
  'second pink object': '第二件粉色物体', 'black mechanical part': '黑色机械件',
  'black hollow part': '黑色中空零件', 'black hollow workpiece': '黑色中空工件',
  'black upright part': '直立黑件', 'black recessed part': '带凹槽黑件', 'black part on tabletop': '桌面上的黑件',
  'black cad workpiece from the pink wrapping': '粉色包装内的黑色工件', 'near black part': '近处黑件', 'far black part': '远处黑件',
  'blue bin': '蓝盒', 'blue box': '蓝盒', 'blue open bin': '蓝色敞口盒', 'blue box container': '蓝盒',
  'blue storage bin': '蓝色收纳盒', 'blue container': '蓝色容器', 'blue plastic bin': '蓝色塑料盒',
  'blue left bin': '左侧蓝盒', 'left blue bin': '左侧蓝盒', 'blue right bin': '右侧蓝盒',
  'right blue bin': '右侧蓝盒', 'right blue box': '右侧蓝盒', 'right blue container': '右侧蓝色容器',
  table: '桌面', 'gray table': '灰色桌面', 'gray tabletop': '灰色桌面', 'gray work table': '灰色工作台',
  'gray table surface': '灰色桌面', 'gray central tabletop': '中央灰色桌面',
  'white tabletop': '白色桌面', 'white table': '白色桌面', 'white table surface': '白色桌面', 'white work table': '白色工作台',
};

export function objectLabel(text) {
  const key = typeof text === 'string' && text.toLowerCase();
  return Object.hasOwn(entityNames, key) ? entityNames[key] : text;
}

export function displayEntityName(id, labels, fallback = '未命名物体') {
  const label = labels instanceof Map ? labels.get(id) : labels?.[id];
  return typeof label === 'string' && label.trim() ? objectLabel(label.trim().replace(/[。.]$/, '')) : fallback;
}

// A programmed release point is not a visually measured landing point.
export function placementSummary(review, object) {
  const target = object(review.target_id);
  const relations = review.relations ?? [];
  const tableGoal = review.destination_id === 'table-position-A';
  const goal = tableGoal ? relations.find(r => r.relation === 'on' && r.value === true)
    : relations.find(r => r.reference_id === review.destination_id);
  const place = goal ? object(goal.reference_id) + (goal.relation === 'in' ? ' 内' : ' 上')
    : tableGoal ? '桌面上' : object(review.destination_id);
  if (review.status === 'yes' && goal?.value === true) return target + ' 已确认在' + place + '。';
  if (review.status === 'yes') return target + ' 的放置验收通过。';
  if (review.status === 'no') return target + ' 的放置验收未通过。';
  return '暂时无法确认' + target + ' 是否在' + place + '。';
}

export function sourceLabel(scene) {
  if (scene?.missing_previous_ids?.length) return '未确认待处理物体 ' + scene.missing_previous_ids.map(id => '#' + id).join('、') + ' 的去向';
  if (scene?.source_state === 'NOT_COVERED') return '未看全取件区，无法确认是否已清空';
  if (scene?.source_state === 'EMPTY_CONFIRMED') return '来源区内已没有待搬物体';
  if (scene?.source_state !== 'HAS_MATCH') return;
  const count = scene.source_match_count;
  return Number.isInteger(count) ? '来源区还剩 ' + count + ' 件' : '来源区还有待搬物体，数量未确认';
}

export function stationLabel(id, review) {
  const camera = {'1': '右腕相机', '2': '左腕相机', '3': '头部相机'}[review?.camera];
  const state = {REMOVED: '已从 A 位取走', PRESENT: '仍在 A 位', UNKNOWN: '是否已从 A 位取走尚未确认'}[review?.state];
  if (state) return [camera, '物体 #' + id + ' ' + state].filter(Boolean).join(' · ');
}

const factNames = {
  // These state keys occur in archived skill events.
  plan_ready:'抓取轨迹已就绪', verified:'持物已核验',
  task_grounded:'任务对象已绑定', observed:'已取得观测', objects_ready:'物体测量已就绪',
  grasp_view_ready:'已有抓取视图', capture_ready:'采集帧可用', more_inputs:'仍有待处理物体',
  target_selected:'已选定目标', source_support_current:'来源支撑已核实', scene_available:'碰撞图可用',
  destination_selected:'已选定目的地', destination_ready:'目的地可用', placement_zone_ready:'放置区域已就绪',
  arm_selected:'已选定执行臂', arms_evaluated:'已评估双臂', same_arm_transfer_ready:'可用同一臂搬运',
  grasp_candidates_generated:'已生成抓姿', grasps_ready:'抓姿已筛选', grasp_plan_ready:'抓取轨迹已就绪',
  lifted:'已抬升', grasp_verified:'持物已核验', place_plan_ready:'放置轨迹已就绪',
  place_execution_completed:'放置动作已完成', release_verified:'开爪已核实', place_verification_completed:'本件交付已验收',
  observation_pose_ready:'已到观测位', vla_pose_ready:'已到拆包初始位', unpack_pending:'等待拆包验收',
  unpack_verified:'拆包已验收', task_verified:'整项任务已验收',
  compiled_task:'Graph 已编译', rgb_triplet:'本次三相机图像', roles_bound:'任务角色已绑定',
  instance_measurement:'同帧实例测量', return_survey:'当前三图与动作回执',
  scene_update_input:'当前测量与场景来源一致', scene_updated:'场景与本次测量及用途一致',
  global_map_published:'实例几何与观测一致', local_map_published:'头部深度已融合',
  mapping_input:'建图测量与来源有效', map_published:'当前帧地图已发布',
  scene_observed:'当前场景观测', current_measurement:'本帧测量', no_held_target:'无在手物体',
  no_pending_release:'没有待验收的释放', remaining_known:'已判明是否还有余件', selection_known:'选件结果',
  target_measured:'本件当前测量', source_matched:'取件来源符合要求', destination_bound:'目的地已绑定',
  arm_bound:'搬运执行臂已绑定', collision_scene:'已发布碰撞场景', grasp_pool:'本件抓姿候选',
  filtered_pool:'抓姿筛选结果', grasp_path:'绑定本件的抓取轨迹', lift_completed:'已闭爪抬升',
  holding_target:'执行臂持有本件', release_region:'已测量的释放区域', place_path:'本件带载轨迹',
  placement_candidates:'可用的放置位姿', demo_delivery_recorded:'A 位到位张爪已登记',
  gripper_open:'本臂到位全开', retreat_completed:'释放后上撤完成', opening_bound:'本次开爪回执已核对',
  return_map:'回位避障场景', observation_pose:'双臂到观测位且双爪全开', target_at_destination:'本件到达指定位置',
  pink_on_table:'本件粉色物体在桌面上', unpack_input_bound:'拆包输入已绑定',
  unpack_ready:'拆包位已就绪且双臂下使能', process_stopped:'VLA 策略已结束',
  unpacked_product:'本件已拆包且产物已绑定', goal_confirmed:'任务单和完成条件已验收',
  task_text:'已提供任务文本', task_route:'任务路由',
  authorized_caller:'允许此步骤调用模型', unresolved_need:'仍有问题要核实', current_triplet:'已取得三路 RGB 图像', post_action_frame:'图像拍于动作完成后',
  executing_wrist:'执行臂腕图', one_question:'单个命题', bound_target:'已确定物体和目的地',
  graph:'任务 Graph', boxes:'物体位置框', identity:'各视角中的同一物体', roles:'目标、来源和目的地', support:'物体在何处',
  object_poses:'物体的 6D 放置位姿', measured_placement:'已测量物体和支撑面',
  delivery_identity:'是否为刚才搬运的物体', placement:'是否放到指定位置', source_census:'来源区是否有余件', station_review:'上件是否已从 A 位取走', next_target:'下一件在哪里', visual_conditions:'其他视觉要求',
  unpack_input:'拆包输入核验', unpack_result:'拆包结果', object_held:'持物判断', predicate:'命题判断', branch:'分支选择',
};

export function factSummary(names, observed, verifyBy = {}) {
  return names.map(name => {
    const label = factNames[name] ?? name;
    const by = verifyBy[name]?.map(skill => SKILL_LABELS[skill] ?? skill).join('或');
    if (by) return label + '（由' + by + '确认）';
    if (!observed || !Object.hasOwn(observed, name)) return label;
    const state = observed[name];
    if (state === true) return '✓ ' + label;
    return label + (state === false ? '（不成立）' : '（缺证）');
  }).join('　');
}
