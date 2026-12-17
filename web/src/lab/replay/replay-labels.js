// Display names come only from archived objects. They never rebind an instance.
import { SKILL_LABELS } from '../../task/action-names.js';
export { SKILL_LABELS };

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

export function displayEntityName(id, labels, fallback = '未命名物体') {
  const label = labels instanceof Map ? labels.get(id) : labels?.[id];
  return typeof label === 'string' && label.trim() ? label.trim().replace(/[。.]$/, '') : fallback;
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
  compiled_task:'任务图已编译', rgb_triplet:'本次三相机图像', roles_bound:'任务角色已绑定',
  instance_measurement:'同帧实例测量', collision_parent:'同一环境的父图', return_depth:'动作绑定的头部深度',
  global_map_published:'全局图与本次测量一致', local_map_published:'局部深度已融合，可回位',
  mapping_input:'建图测量与来源有效', map_published:'当前帧地图已发布',
  scene_observed:'当前场景观测', current_measurement:'本帧测量', no_held_target:'无在手物体',
  no_pending_release:'没有待验收的释放', remaining_known:'是否还有余件', selection_known:'选件结果',
  target_measured:'本件当前测量', source_matched:'取件来源符合要求', destination_bound:'目的地已绑定',
  arm_bound:'搬运执行臂已绑定', collision_scene:'已发布碰撞场景', grasp_pool:'本件抓姿候选',
  filtered_pool:'抓姿筛选结果', grasp_path:'绑定本件的抓取轨迹', lift_completed:'已闭爪抬升',
  holding_target:'执行臂持有本件', release_region:'已测量的释放区域', place_path:'本件带载轨迹',
  placement_candidates:'可用的放置位姿', demo_delivery_recorded:'A 点到位张爪已登记',
  gripper_open:'本臂到位全开', retreat_completed:'释放后上撤完成', opening_bound:'本次开爪回执已核对',
  return_map:'回位避障场景', observation_pose:'双臂到观测位且双爪全开', target_at_destination:'本件到达指定位置',
  pink_on_table:'本件粉色物体在桌面上', unpack_input_bound:'拆包输入已绑定',
  unpack_ready:'拆包位已就绪且双臂下使能', process_stopped:'VLA 策略已结束',
  unpacked_product:'本件已拆包且产物已绑定', goal_confirmed:'任务单和完成条件已验收',
  authorized_caller:'调用来源获准', unresolved_need:'存在待核验信息', current_triplet:'当前三路 RGB',
  executing_wrist:'执行臂腕图', one_question:'单个命题', bound_target:'目标和目的地已绑定',
  graph:'任务图', boxes:'实例框', identity:'身份关联', roles:'任务角色', support:'支撑关系',
  object_poses:'物体六维放置位姿', measured_placement:'目标与支撑面实测几何',
  delivery_identity:'本件原 ID 关联', placement:'放置判断', source_census:'来源清点', next_target:'下一件定位', visual_conditions:'附加视觉条件',
  unpack_input:'拆包输入核验', unpack_result:'拆包结果', object_held:'持物判断', predicate:'命题判断', branch:'分支选择',
};

export function factSummary(names, observed, verifyBy = {}, visual = false) {
  return names.map(name => {
    const label = factNames[name] ?? name;
    const by = verifyBy[name]?.map(skill => SKILL_LABELS[skill] ?? skill).join('或');
    if (by) return label + '（由' + by + '确认）';
    if (!observed || !Object.hasOwn(observed, name)) return label;
    const state = observed[name];
    if (state === true) return '✓ ' + label;
    return label + (state === false ? '（不成立）' : visual ? '（未判明）' : '（缺证）');
  }).join('　');
}
