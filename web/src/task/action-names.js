// Action names are for people. Policy IDs remain stable for routing and archived experiments.
export const SKILL_LABELS = {
  ground_task: 'Bind Object IDs',
  observe_scene: 'Scan Scene',
  check_remaining_inputs: 'Check Remaining Items',
  select_target: 'Select Next Item',
  identify_target: 'Confirm Target ID',
  identify_destination: 'Set Destination',
  global_map: 'Build Global Map',
  local_map: 'Update Local Map',
  build_scene: 'Build Map',
  perceive_placement_zone: 'Request Place Poses',
  choose_arm: 'Select Arm',
  generate_grasps: 'Generate Grasps',
  filter_grasp_poses: 'Filter Grasps',
  plan_grasp: 'Plan Grasp Path',
  execute_grasp: 'Grasp & Lift',
  verify_grasp: 'Verify Grasp',
  plan_place: 'Plan Placement Path',
  execute_place: 'Place & Retract',
  verify_release: 'Check Gripper Open',
  verify_placement: 'Verify Delivery',
  move_to_observe: 'Move to View Pose',
  prepare_unpack: 'Prepare to Unpack',
  vla_unpack: 'Run VLA Unpacking',
  verify_unpack: 'Verify Unpacking',
  verify_task_completion: 'Verify Task Goals',
  compile_task: 'Plan Task',
  initialize_task_geometry: 'Measure Scene',
  initial_visibility_check: 'Check Visibility',
  verify_place: 'Check Place', return_to_initial_pose: 'Return to Start',
  prepare_failure_return: 'Prepare Return', observe_after_failure: 'Rescan',
  build_failure_scene: 'Map Return', return_after_failure: 'Return & Stop',
};

const templates = {
  observe_map_v1: 'Scan & Map',
  return_observe_v1: 'Return to View Pose',
  demo: 'Demo',
  pink_left_bin_to_a_v1: 'Pink to A',
  transfer_from_observation_v1: 'Pick & Place',
  ground_task_v1: 'Match Task Objects',
  next_input_map_v1: 'Map Next Pick',
  single_arm_transfer_v1: 'Scan, Pick & Place',
  unpack_v1: 'Unpack & Verify',
};

const roots = {
  transfer_once: 'Move One Item',
  transfer_one_from_collection: 'Pick One & Move',
  transfer_each: 'Move Items in Turn',
  unpack_once: 'Unpack & Move',
  unpack_each: 'Unpack Each',
};

export function skillName(skill, {arguments: args = {}, template_id: template} = {}) {
  if (template === 'demo' || template === 'pink_left_bin_to_a_v1') {
    if (skill === 'perceive_placement_zone') return 'Set A Position';
    if (skill === 'verify_release') return 'Check Opening at A';
    if (skill === 'identify_destination') return 'Select Point A';
  }
  if (skill === 'build_scene') return args.exclusion_state === 'selected' ? 'Map Grasp' : 'Map Scene';
  if (skill === 'observe_scene') {
    if (args.analysis_scope === 'return_motion') return 'Read Return Depth';
    if (args.analysis_scope === 'next_input') return 'Scan Next Item';
  }
  if (skill === 'prepare_unpack' && args.input_mode === 'released') return 'Verify Handoff & Prep';
  return SKILL_LABELS[skill] ?? skill;
}

export function scopeName(scope, template) {
  if (scope.subgraphs?.some(s => s.template_id === 'demo')) return 'Pink to A';
  if (scope.subgraphs?.some(s => s.template_id === 'pink_left_bin_to_a_v1')) return 'Pink Demo';
  if (scope.task) return 'Item ' + scope.input_id;
  return templates[template] ?? roots[scope.id] ?? (scope.subgraphs ? 'Task' : 'Subtask');
}
