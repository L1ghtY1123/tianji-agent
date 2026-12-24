"""Read the evidence for a skill from its bound state. Never predict facts from a plan."""


def evaluate(controller, context, names, *, result=None):
    """True and False require evidence. None means the proposition is still unresolved."""
    state = controller.state
    generation, target, arm = state.get('generation'), state.get('target_id'), state.get('arm')
    frame = context.get('latest_capture') or {}
    scene = context.get('observation') or {}
    record = controller.task_progress.records.get(target, {}) if controller.task_progress else {}
    result = result or {}

    def current(item):
        return bool(item.get('observation_id') and item.get('generation') == generation
                    and item['observation_id'] == frame.get('observation_id'))

    def bound(item):
        return bool(target and item.get('target_id') == target and item.get('generation') == generation)

    def value(name):
        if name == 'compiled_task':
            return context.get('initial_plan') is not None
        if name == 'rgb_triplet':
            return (current(frame) and set(frame['views']) == {'1', '2', '3'}
                    and all(v.get('rgb') is not None for v in frame['views'].values()))
        if name == 'roles_bound':
            return controller.task_spec is not None and state['facts'].get('task_grounded')
        if name == 'scene_observed':
            return current(scene)
        if name == 'current_measurement':
            return bool(result.get('observation_id') and result['observation_id'] == frame.get('observation_id'))
        if name == 'recovery_bound':
            scope = context.get('recovery_view') or {}
            trigger = state['current_step'].get('trigger') or {}
            return bool(trigger.get('source') == 'recovery' and trigger.get('fault_invocation_id')
                        and trigger['fault_invocation_id'] == scope.get('fault_invocation_id')
                        and scope.get('generation') == generation and scope.get('target_id') == target
                        and not state.get('partial_execution_failure') and not state['facts'].get('unpack_pending')
                        and not context.get('pending_transfer') and not context.get('release_receipt'))
        if name == 'arm_obstructed':
            obstruction = (context.get('recovery_view') or {}).get('obstruction') or {}
            return bool(arm in ('A', 'B') and obstruction.get('stationary_arm') == arm
                        and obstruction.get('blocking_arm') == ('B' if arm == 'A' else 'A')
                        and obstruction.get('cleared_endpoints') and obstruction.get('blocked_count')
                        and obstruction['blocked_count'] == len((context.get('grasps') or {}).get('candidates', ())))
        if name == 'arm_cleared':
            obstruction = context['recovery_view']['obstruction']
            return bool(result.get('execution_id') and result.get('gripper_open_verified') is True
                        and result.get('stationary_arm_verified') is True
                        and result.get('arms') == [obstruction['blocking_arm']]
                        and result.get('after_time', 0) > context['recovery_view']['after_time'])
        if name == 'no_held_target':
            return not (context.get('holding') or controller.holding_state)
        if name == 'no_pending_release':
            verification = context.get('place_verification') or {}
            return (not context.get('release_receipt') or verification.get('placement_outcome') == 'visually_confirmed')
        if name == 'remaining_known':
            completed = controller.task_progress.completed_input_ids()
            if (not (result.get('release_id') or result.get('process_id'))
                    or result.get('completed_ids') != sorted(completed)):
                return False
            task = controller.task_spec
            if task.scope != 'all':
                more = bool(set(task.target_refs) - completed) if task.scope == 'ids' else len(completed) < task.quantity
                return result.get('status') == ('success' if more else 'empty')
            survey = context['delivery_view'].get('source_presence', {}).get('evidence', {})
            expected = 'EMPTY_CONFIRMED' if result.get('status') == 'empty' else 'HAS_MATCH'
            return bool(current(survey) and survey.get('request_hash') and survey.get('status') == expected)
        if name == 'selection_known':
            return result.get('status') == 'empty' or bool(result.get('selected_id'))
        if name == 'target_measured':
            return bool(target and current(scene) and any(o['id'] == target for o in scene.get('objects', ())))
        if name == 'source_matched':
            proof = record.get('observed_support') or {}
            return current(proof) and bound(proof) and (not proof.get('requested_source_id') or proof.get('status') == 'yes')
        if name == 'destination_bound':
            destination = state.get('destination_id')
            return bool(destination and record.get('destination_id') == destination and context.get('destination'))
        if name == 'arm_bound':
            evaluated = context.get('reachability_evaluations', {}).get(arm, {})
            return (arm in ('A', 'B') and controller.task_progress.bound_arm() == arm
                    and evaluated.get('reachable') is True and evaluated['target_id'] == target
                    and evaluated['destination_id'] == state.get('destination_id'))
        if name == 'instance_measurement':
            world = scene.get('mapping_world') or {}
            return (current(scene) and scene.get('collision_parent') is None
                    and isinstance(scene.get('visual_identity'), dict) and 'objects' in scene
                    and set(scene.get('views', ())) == {'1', '2', '3'}
                    and all(view.get('depth_m') is not None for view in scene['views'].values())
                    and world.get('run_id') == controller.run_id
                    and all(world.get(k) and world[k] == frame.get(k)
                            for k in ('session_id', 'bridge_instance_id', 'geometry_revision')))
        if name == 'collision_parent':
            memory = controller.spatial_memory
            source = memory.scene or {}
            world = source.get('mapping_world') or {}
            return bool(memory.initialized and source.get('global_observation_id') and source.get('scene_token')
                        and source.get('generation') == frame.get('generation') == generation
                        and world.get('run_id') == controller.run_id
                        and all(world.get(k) and world[k] == frame.get(k)
                                for k in ('session_id', 'bridge_instance_id', 'geometry_revision')))
        if name == 'return_depth':
            if not current(frame) or frame.get('views', {}).get('3', {}).get('depth_m') is None:
                return False
            view = context.get('delivery_view') or {}
            if state['facts'].get('unpack_pending') or view.get('processed_input_id'):
                proof = context.get('_process_depth_evidence') or {}
                if state['facts'].get('unpack_pending'):
                    action = context.get('processing_action') or {}
                    matches = bound(proof) and proof.get('process_id') == action.get('process_id') and value('process_stopped')
                else:
                    matches = (proof.get('process_id') == view.get('process_id')
                               and proof.get('target_id') == view['processed_input_id']
                               and controller._delivery_view_ready(context))
            else:
                proof = context.get('_release_depth_evidence') or {}
                matches = proof.get('receipt_id') == (context.get('release_receipt') or {}).get('receipt_id')
            parent = scene.get('collision_parent') or {}
            return bool(matches and current(scene) and current(proof) and parent.get('scene_token')
                        and proof.get('parent_scene_token') == parent['scene_token'])
        if name == 'collision_scene':
            memory = controller.spatial_memory
            published = memory.scene or {}
            return bool(memory.initialized and not memory.refresh_required and published.get('scene_token')
                        and published['scene_token'] == memory.motion_binding.get('scene_token')
                        and published.get('generation') == generation
                        and published.get('database_revision') == memory.database_revision
                        and published.get('coverage', {}).get('objects_complete') is True)
        if name in {'global_map_published', 'local_map_published'}:
            published = controller.spatial_memory.scene
            if (not current(published) or result.get('scene_token') != published.get('scene_token')
                    or published.get('mapping_world') != scene.get('mapping_world')):
                return False
            scope = published.get('mapping_strategy', {}).get('requested_scope')
            if name == 'global_map_published':
                mode = state['current_step']['arguments'].get('exclusion_state', 'selected')
                return (scope == 'global' and published.get('global_observation_id') == frame['observation_id']
                        and published.get('exclusion_state') == mode
                        and (mode == 'observation' or bool(target and published.get('target_id') == target)))
            from ..robot_skills.return_pose import observation_motion_scene_ready

            parent = scene.get('collision_parent') or {}
            work = published.get('mapping_diagnostics', {}).get('workspace_mapping', {})
            return bool(scope == 'local' and parent.get('scene_token') and published.get('global_observation_id')
                        and published.get('exclusion_state') == 'observation'
                        and published.get('object_layers', {}).get('previous_scene_token') == parent['scene_token']
                        and work.get('camera_ids') == ['3'] and work.get('integrated')
                        and work.get('observation_id') == frame['observation_id']
                        and observation_motion_scene_ready(context, collision=controller.spatial_memory.collision_snapshot()))
        if name == 'grasp_pool':
            pool = context.get('generated_grasps') or {}
            return current(pool) and bound(pool)
        if name == 'filtered_pool':
            return 'candidates' in (context.get('grasps') or {}) and bool(context.get('grasp_sampling_input'))
        if name == 'grasp_path':
            plan = context.get('plan') or {}
            return bool(plan.get('input_binding') and plan.get('phases'))
        if name == 'lift_completed':
            lift = context.get('grasp_execution') or {}
            return (bound(lift) and lift.get('arm') == arm and lift.get('owner_id') == controller.run_id
                    and lift.get('completed') is True)
        if name == 'holding_target':
            if result.get('grasp_state') == 'empty':
                return False
            holding = context.get('holding') or {}
            if holding.get('verified') is True:
                return (holding.get('instance_id') == target and holding.get('arm') == arm
                        and holding.get('generation') == generation and holding.get('state') == 'held')
            return None
        if name in {'release_region', 'placement_candidates'}:
            zone = context.get('placement_zone') or {}
            from ..planning.place import DEMO_POLICY, HEIGHT_OFFSETS_M, OBJECT_POLICY
            evidence = zone.get('semantic_evidence') or {}
            binding = evidence.get('binding') or {}
            rows = zone.get('release_candidates')
            if (not target or not zone.get('intent') or binding.get('target_id') != target
                    or binding.get('destination_id') != state.get('destination_id') or zone.get('generation') != generation):
                return False
            # Lifting changes the live camera epoch. The frozen pick frame and the verified attachment
            # must still identify the same task, target and collision scene.
            scene_binding = controller.spatial_memory.motion_binding
            if (not zone.get('scene_token') or zone['scene_token'] != scene_binding.get('scene_token')
                    or zone.get('observation_id') != scene_binding.get('observation_id')
                    or zone['observation_id'] != binding.get('current_identity_observation_id')
                    or scene_binding.get('target_id') != target):
                return False
            holding = context.get('holding')
            if holding:
                if (holding.get('owner_id') != controller.run_id or holding.get('instance_id') != target
                        or holding.get('arm') != arm or any(holding.get(k) != zone[k]
                            for k in ('generation', 'observation_id', 'scene_token'))):
                    return False
            elif not current(zone):
                return False
            if name == 'release_region' and context.get('pose_request') is not None:
                return zone.get('policy') == OBJECT_POLICY
            if not rows:
                return False
            if zone.get('policy') == DEMO_POLICY:
                return (len(rows) == len(HEIGHT_OFFSETS_M) and all(
                    row.get('height_offset_m') == offset and len(row.get('position_world_m', ())) == 3
                    and (height := row.get('object_height_measurement') or {}).get('observation_id') == zone['observation_id']
                    and height.get('generation') == generation and height.get('instance_id') == target
                    for row, offset in zip(rows, HEIGHT_OFFSETS_M)))
            return bool(zone.get('policy') == OBJECT_POLICY and evidence.get('request_hash')
                        and len(rows) == 4 * len(HEIGHT_OFFSETS_M)
                        and zone.get('T_world_object_at_pick') and all(row.get('T_world_object') for row in rows))
        if name == 'place_path':
            return bool((context.get('place_plan') or {}).get('input_binding')
                        and context.get('place_plan_binding') == {k: state[k] for k in ('target_id', 'destination_id', 'arm')})
        if name in ('gripper_open', 'opening_bound'):
            from ..robot_skills.transfer_receipts import valid_release_receipt
            receipt = context.get('release_receipt') or {}
            return (bound(receipt) and receipt.get('arm') == arm and valid_release_receipt(
                receipt, target, state.get('destination_id'), record.get('release_feedback_id')))
        if name == 'retreat_completed':
            feedback = context.get('place_retreat_feedback') or {}
            release = context.get('release_feedback_sample') or {}
            return (feedback.get('generation') == generation and feedback.get('session_id') == release.get('session_id')
                    and feedback.get('time', -1) >= release.get('time', 0))
        if name == 'return_map':
            return state['facts'].get('observation_motion_scene_ready')
        if name == 'observation_pose':
            return controller._observation_view_ready(context)
        if name == 'target_at_destination':
            proof = record.get('placement_review') or {}
            if (not bound(proof) or proof.get('release_feedback_id') != record.get('release_feedback_id')
                    or proof.get('destination_id') != state.get('destination_id')):
                return None
            if proof.get('status') == 'no':
                return False
            if proof.get('status') == 'yes' and proof.get('request_hash'):
                return record.get('confirmed_observation_id') == proof.get('observation_id')
            return None
        if name == 'unpack_input_bound':
            return bool(target and target in controller.task_progress.records and 'vla_unpack' in
                        controller.task_progress.object_tasks.get(target, controller.task_spec).processing)
        if name == 'pink_on_table':
            from ..memory.contracts import valid_unpack_input
            from ..workcell.unpack import vla_processing_effect

            staged = context.get('vla_pose_execution') or {}
            before = staged.get('before_unpack') or {}
            item = controller.object_memory.entities().get(target, {})
            return (bound(staged) and item.get('color') == vla_processing_effect()['input']['color']
                    and before.get('generation') == generation
                    and valid_unpack_input(staged.get('input_evidence') or {}, target, generation,
                                           before.get('observation_id')))
        if name == 'unpack_ready':
            from ..workcell.unpack import vla_unpack_configuration

            staged = context.get('vla_pose_execution') or {}
            return (bound(staged) and bool(staged.get('execution'))
                    and staged.get('goal_joints_deg') == vla_unpack_configuration()['preparation_joints_deg'])
        if name == 'process_stopped':
            receipt = context.get('processing_action') or {}
            from ..memory.contracts import valid_timed_unpack
            return (bound(receipt) and receipt.get('completed') is True and bool(receipt.get('process_id'))
                    and valid_timed_unpack(receipt.get('provenance')))
        if name == 'unpacked_product':
            product = context.get('pending_unpack_product') or {}
            return bool(product.get('request_hash') and product.get('id') == result.get('product_id') == target
                        and product.get('process_id') == result.get('process_id'))
        if name == 'goal_confirmed':
            return (bool(result.get('evidence')) and context.get('completion_verification_epoch') == controller.observation_epoch
                    and context.get('completion_verification_ledger_revision') == controller.task_progress.ledger_revision)
        raise ValueError('unknown_skill_fact:' + name)

    return {name: value(name) for name in names}


def check_effects(controller, context, contract, result, status):
    # A command can complete while its physical result still needs a later observation.
    immediate = [name for name in contract.expected_effects if name not in contract.verify_by]
    if status in ('success', 'empty'):
        effects = evaluate(controller, context, immediate, result=result)
    else:
        effects = dict.fromkeys(immediate)
        if 'target_at_destination' in effects or 'holding_target' in effects:
            measured = effects.keys() & {'target_at_destination', 'holding_target'}
            effects.update(evaluate(controller, context, measured, result=result))
    return {**effects, **dict.fromkeys(contract.verify_by)}
