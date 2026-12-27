"""Read the evidence for a skill from its bound state. Never predict facts from a plan."""


def evaluate(controller, context, names, *, result=None, arguments=None):
    """True and False require evidence. None means the proposition is still unresolved."""
    state = controller.state
    generation, target, arm = state.get('generation'), state.get('target_id'), state.get('arm')
    frame = context.get('latest_capture') or {}
    scene = context.get('return_rgbd') or context.get('observation') or {}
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
            return (current(scene) and not scene.get('return_motion') and controller.memory.has_measurement(scene)
                    and context.get('capture_epochs', {}).get(scene['observation_id']) == controller.observation_epoch)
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
            request = scene.get('visual_identity', {}).get('evidence', {}).get('request_hash')
            return bool(request and proof.get('request_hash') == request and current(proof) and bound(proof)
                        and (not proof.get('requested_source_id') or proof.get('status') == 'yes'))
        if name == 'destination_bound':
            destination = state.get('destination_id')
            return bool(destination and record.get('destination_id') == destination and context.get('destination'))
        if name == 'arm_bound':
            evaluated = context.get('reachability_evaluations', {}).get(arm, {})
            return (arm in ('A', 'B') and controller.task_progress.bound_arm() == arm
                    and evaluated.get('reachable') is True and evaluated['target_id'] == target
                    and evaluated['destination_id'] == state.get('destination_id'))
        if name == 'pending_action':
            facts = state['facts']
            if facts.get('attached'):
                return False
            if facts.get('unpack_pending'):
                return value('process_stopped')
            return bool(facts.get('release_verified') and not facts.get('place_verification_completed')
                        and value('opening_bound') and value('retreat_completed'))
        if name == 'return_rgbd':
            proof = scene.get('return_motion') or {}
            if not (value('pending_action') and current(scene) and current(proof) and value('rgb_triplet')
                    and scene.get('capture_only') and scene.get('views') is frame['views']
                    and context['capture_epochs'].get(frame['observation_id']) == controller.observation_epoch
                    and proof.get('source') == 'synchronized_rgbd' and proof.get('camera_ids') == ['1', '2', '3']
                    and proof.get('depth_camera_id') == '3' and proof.get('capture_hash')
                    and proof['capture_hash'] == scene.get('mapping_request_hash') and bound(proof)):
                return False
            if state['facts'].get('unpack_pending'):
                return proof.get('process_id') == context['processing_action']['process_id']
            return proof.get('receipt_id') == context['release_receipt']['receipt_id']
        if name in {'current_measurement', 'scene_update_input'}:
            if name == 'current_measurement' and result.get('observation_id') != frame.get('observation_id'):
                return False
            if context.get('capture_epochs', {}).get(frame.get('observation_id')) != controller.observation_epoch:
                return False
            bind = (arguments or {}).get('bind_target')
            if scene.get('capture_only'):
                return name == 'scene_update_input' and not bind and value('return_rgbd')
            if not value('rgb_triplet') or not value('instance_measurement'):
                return False
            if scene.get('return_motion'):
                return not bind and value('return_survey')
            return not bind or (value('target_measured') and value('source_matched'))
        if name == 'instance_measurement':
            world = scene.get('mapping_world') or {}
            return (current(scene) and controller.memory.has_measurement(scene) and 'objects' in scene
                    and set(scene.get('views', ())) == {'1', '2', '3'}
                    and all(view.get('depth_m') is not None for view in scene['views'].values())
                    and world.get('run_id') == controller.run_id
                    and all(world.get(k) and world[k] == frame.get(k)
                            for k in ('session_id', 'bridge_instance_id', 'geometry_revision')))
        if name == 'return_survey':
            proof = scene.get('return_motion') or {}
            if (not current(proof) or proof.get('camera_ids') != ['1', '2', '3']
                    or proof.get('request_hash') != scene['visual_identity']['evidence']['request_hash']):
                return False
            recovery = context.get('recovery_view')
            if recovery:
                return bool(value('recovery_bound') and current(scene) and frame['time'] > recovery['after_time']
                            and recovery.get('observation_id') == frame['observation_id'])
            view = context.get('delivery_view') or {}
            if state['facts'].get('unpack_pending') or view.get('processed_input_id'):
                if state['facts'].get('unpack_pending'):
                    action = context.get('processing_action') or {}
                    matches = bound(proof) and proof.get('process_id') == action.get('process_id') and value('process_stopped')
                else:
                    matches = (proof.get('process_id') == view.get('process_id')
                               and proof.get('target_id') == view['processed_input_id']
                               and controller._delivery_view_ready(context))
            else:
                matches = proof.get('receipt_id') and proof['receipt_id'] == (context.get('release_receipt') or {}).get('receipt_id')
            return bool(matches and current(scene))
        if name == 'collision_scene':
            return controller.memory.collision.motion_scene_ready(generation)
        if name == 'scene_updated':
            published = controller.memory.collision.scene
            if (not current(published) or not value('return_rgbd' if scene.get('capture_only') else 'instance_measurement')
                    or result.get('scene_token') != published.get('scene_token')
                    or published.get('validated_database_revision') != controller.memory.revision
                    or published.get('mapping_world') != scene.get('mapping_world')):
                return False
            bind = state['current_step']['arguments'].get('bind_target')
            return bool((not bind or value('target_measured') and value('source_matched'))
                        and controller.memory.collision.instance_scene_ready(scene, target_id=target if bind else None))
        if name == 'grasp_pool':
            pool = context.get('generated_grasps') or {}
            return (current(pool) and bound(pool)
                    and context.get('_grasp_generation_input') == controller.grasp_generation_input(context))
        if name == 'filtered_pool':
            return ('candidates' in (context.get('grasps') or {}) and value('grasp_pool')
                    and (context.get('grasp_sampling_input') or {}).get('binding') == controller.grasp_filter_input(context))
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
            from ..planning.place import TASK1_POLICY, HEIGHT_OFFSETS_M, OBJECT_POLICY
            evidence = zone.get('semantic_evidence') or {}
            binding = evidence.get('binding') or {}
            rows = zone.get('release_candidates')
            if (not target or not zone.get('intent') or binding.get('target_id') != target
                    or binding.get('destination_id') != state.get('destination_id') or zone.get('generation') != generation):
                return False
            from .placement import placement_inputs

            if (zone.get('observation_id') != binding.get('current_identity_observation_id')
                    or evidence.get('placement_inputs') != placement_inputs(controller, record, zone)):
                return False
            holding = context.get('holding')
            if holding:
                # Only the motion stage requires a token and the verified attachment.
                motion = controller.memory.collision.motion_binding
                if (holding.get('owner_id') != controller.run_id or holding.get('instance_id') != target
                        or holding.get('arm') != arm or not holding.get('scene_token')
                        or motion.get('target_id') != target or motion.get('scene_token') != holding['scene_token']
                        or any(not holding.get(k) == zone[k] == motion.get(k) for k in ('generation', 'observation_id'))):
                    return False
            elif not current(zone):
                return False
            if name == 'release_region' and context.get('pose_request') is not None:
                return zone.get('policy') == OBJECT_POLICY
            if not rows:
                return False
            if zone.get('policy') == TASK1_POLICY:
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
            from ..robot.transfer_receipts import valid_release_receipt
            receipt = context.get('release_receipt') or {}
            return (bound(receipt) and receipt.get('arm') == arm and valid_release_receipt(
                receipt, target, state.get('destination_id'), record.get('release_feedback_id')))
        if name == 'retreat_completed':
            feedback = context.get('place_retreat_feedback') or {}
            release = context.get('release_feedback_sample') or {}
            return (feedback.get('generation') == generation and feedback.get('session_id') == release.get('session_id')
                    and feedback.get('time', -1) >= release.get('time', 0))
        if name == 'return_map':
            from ..robot_skills.return_pose import observation_motion_scene_ready

            published = context['scene_observation']
            return observation_motion_scene_ready(context, collision=controller.memory.collision.collision_snapshot(published))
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
            from ..workcell.unpack import valid_unpack_input

            if not target or not current(frame) or target not in controller.task_progress.records:
                return False
            task = controller.task_progress.object_tasks.get(target, controller.task_spec)
            released = bool(task.work_area_ref)
            if ('vla_unpack' not in task.processing or
                    (arguments or {}).get('input_mode', 'released') != ('released' if released else 'observed')):
                return False
            if released:
                review = record.get('placement_review') or {}
                binding = {'table_release_feedback_id': record.get('release_feedback_id'),
                           'observed_input': review.get('observed_input')}
            else:
                binding = {'observed_input': record.get('observed_support')}
            return valid_unpack_input(binding, target, generation, frame['observation_id'])
        if name == 'pink_on_table':
            from ..workcell.unpack import valid_unpack_input
            from ..workcell.unpack import vla_processing_effect

            staged = context.get('vla_pose_execution') or {}
            before = staged.get('before_unpack') or {}
            item = controller.memory.objects.entities().get(target, {})
            return (bound(staged) and item.get('color') == vla_processing_effect()['input']['color']
                    and before.get('generation') == generation
                    and valid_unpack_input(staged.get('input_evidence') or {}, target, generation,
                                           before.get('observation_id')))
        if name == 'unpack_ready':
            from ..workcell.unpack import vla_unpack_configuration

            staged = context.get('vla_pose_execution') or {}
            measured = (staged.get('execution') or {}).get('measured_start') or {}
            return (bound(staged) and measured.get('generation') == generation
                    and measured['session_id'] == staged['before_unpack']['session_id']
                    and measured['arms_idle'] and not measured['active_commands']
                    and measured['enable_state'] == {'A': 0, 'B': 0}
                    and staged.get('goal_joints_deg') == vla_unpack_configuration()['preparation_joints_deg'])
        if name == 'process_stopped':
            receipt = context.get('processing_action') or {}
            from ..workcell.unpack import valid_timed_unpack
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
