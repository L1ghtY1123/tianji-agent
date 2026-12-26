// Display names only. Policy IDs and archived events retain their original values.
export const SKILL_LABELS = {
  ground_task: '绑定物体', bind_next_transfer: '绑定下一件', observe_scene: '采集场景',
  check_remaining_inputs: '清点余件', select_target: '选择目标', identify_target: '确认目标',
  identify_destination: '确定目的地', update_scene: '组装碰撞场景',
  perceive_placement_zone: '生成放置位姿', choose_arm: '选择执行臂', generate_grasps: '生成抓姿',
  filter_grasp_poses: '筛选抓姿', plan_grasp: '规划抓取', execute_grasp: '抓取抬升',
  verify_grasp: '验握', plan_place: '规划放置', execute_place: '放置上撤', verify_release: '核验松爪',
  verify_placement: '验放', verify_task_completion: '核验任务', move_to_observe: '回观测位',
  prepare_unpack: '拆包准备', vla_unpack: 'VLA 拆包', verify_unpack: '验收拆包',
  build_scene: '构建场景', route_task: '任务路由', initial_scene: '首帧定位', compile_task: '在线编排与定位', initialize_task_geometry: '测量场景',
  initial_visibility_check: '核对可见性', verify_place: '验放', return_to_initial_pose: '回初始位',
  prepare_failure_return: '准备回位', observe_after_failure: '重新观测',
  build_failure_scene: '回位建图', return_after_failure: '回位并停止',
  clear_obstructing_arm: '阻挡臂让位',
  // Labels for completed experiments only. Archived event IDs stay intact.
  global_map: '更新碰撞场景', local_map: '更新碰撞场景', refresh_recovery_map: '更新回位避障',
};

const traceLabels = {
  compile: '编排任务', ground: '绑定实例和角色', observe: '观测场景', select_observed_target: '选择已观测目标',
  assign_instances: '关联实例', evaluate_reachability: '评估可达性', evaluate_arms: '评估双臂',
  validate_execution: '核对执行状态', prepare_placement: '准备放置', prepare_carrying: '建立 Attachment',
  clear_carrying: '清理 Attachment', detach_carrying: '解除 Attachment', plan_dual_observation_motion: '规划双臂回位',
  validate_dual_observation: '核对双臂回位', plan_grasp_batch: 'cuRobo 批量规划抓取', plan_place_batch: 'cuRobo 批量规划放置',
  open_gripper: '张开夹爪', grasp_sequence: '执行抓取轨迹', grasp_close: '闭合夹爪', grasp_lift: '抓取 · Lift',
  prepare_attachment: '准备 Attachment', place_sequence: '执行放置轨迹', place_open: '开爪释放',
  place_retreat: '放置后上撤', place_detach: '解除 Attachment', observe_pose_A: 'A 臂回观测位', observe_pose_B: 'B 臂回观测位',
  recovery_open_gripper: '恢复时张开夹爪',
};

export function eventName(title) {
  return traceLabels[title] ?? SKILL_LABELS[title] ?? title;
}

const templates = {
  observe_map_v1: '观测与建图', task1: 'task 1 搬运', single_arm_transfer_v1: '单臂搬运',
  transfer_from_observation_v1: '抓取放置', return_observe_v1: '回观测位',
  next_input_map_v1: '下一件场景', unpack_v1: 'VLA 拆包', ground_task_v1: '绑定物体',
};

// Historical runs keep their original IDs in the archived JSON.
export function templateId(value) {
  return value === 'demo' || value === 'pink_left_bin_to_a_v1' ? 'task1' : value;
}

export function skillName(skill, {arguments: args = {}, template_id: template} = {}) {
  if (templateId(template) === 'task1') {
    if (skill === 'perceive_placement_zone') return '设置放置点';
    if (skill === 'verify_release') return '核验松爪';
    if (skill === 'identify_destination') return '选定 A 位';
  }
  if (skill === 'update_scene' && args.bind_target) return '绑定抓取场景';
  if (skill === 'build_scene' && args.exclusion_state === 'selected') return '抓取建图';
  if (skill === 'observe_scene') {
    if (args.analysis_scope === 'return_motion') return args.capture_mode === 'fresh' ? '补测回位场景' : '测量回位场景';
    if (args.analysis_scope === 'next_input') return '观测下一件';
  }
  return SKILL_LABELS[skill] ?? skill;
}

export function scopeName(scope, template) {
  if (scope.subgraphs) return scope.id;
  if (scope.task) return '物体 #' + scope.input_id;
  return templates[templateId(template)] ?? '自定义流程';
}
