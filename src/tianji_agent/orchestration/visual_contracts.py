"""The planner and both model clients use the same information contracts."""

from ..perception.errors import VisualDecisionError
from ..task_graph.decisions import ChoiceRequest


def visual_needs(registry, *skills):
    return list(dict.fromkeys(need for name in skills for need in registry.contracts[name].visual_needs))


def endpoint_for(needs):
    if not needs:
        raise ValueError('visual_call_without_information_need')
    if len(needs) == 1 and needs[0] in ('object_held', 'task_route'):
        return '/v1/decisions'
    return '/v1/responses'


# The same permission table is published to the compiler and enforced at the HTTP boundary.
GROUNDING_CALLERS = ('observe_scene', 'check_remaining_inputs', 'ground_task', 'verify_placement')
VISUAL_CALL_POLICY = {
    'route_task': {'expected_effects': ['task_route'], 'callers': ('route_task',),
        'call_when': 'One text-only choice before capture. Select one complete fixed task or online.'},
    'initial_scene': {'expected_effects': ['boxes', 'identity', 'roles', 'support'], 'callers': ('initial_scene',),
        'call_when': 'Local graph selected. Bind roles, transfer parameters and per-instance CAD IDs or null in the first triplet without authoring a graph.'},
    'compile_task': {'expected_effects': ['graph', 'boxes', 'identity', 'roles', 'support'], 'callers': ('compile_task',),
        'call_when': 'First synchronized triplet only. Return graph, inventory with per-camera boxes and per-instance CAD IDs or null, identity, roles, support, order and source census together.'},
    'locate_and_assign_instances': {'expected_effects': ['boxes', 'identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target'],
        'call_when': 'A task measurement or source census needs missing boxes. A return capture never requests localization. Include identity and roles in the same answer. ground_task only during recovery.'},
    'scene_identity_and_roles': {'expected_effects': ['identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target'],
        'call_when': 'Current boxes exist but role or history bindings are missing. Reuse a matching assignment. ground_task only during recovery.'},
    'propose_object_poses': {'expected_effects': ['object_poses'], 'callers': ('perceive_placement_zone', 'plan_place'),
        'call_when': 'Request four object poses once target, destination, CAD/OBB, support and the triplet are bound. No collision scene required. Skip task1. Only plan_place recovery uses the verified attachment to request a replacement set.'},
    'verify_unpacking': {'expected_effects': ['unpack_result', 'boxes', 'identity'], 'callers': ('verify_unpack',),
        'optional_effects': ['roles', 'support', 'source_census', 'next_target', 'visual_conditions'],
        'call_when': 'Only after bound VLA stop and measured return to observation. Compare pre-policy RGB and a new post-return triplet. Bind the new black CAD part on the work table. Include required next inputs and final conditions when processing ends the round.'},
    'evaluate_graph_condition': {'expected_effects': ['branch'], 'callers': ('router',),
        'call_when': 'A verbatim independent branch condition needs a current post-action triplet. A router cannot capture.'},
    'verify_task_visual_conditions': {'expected_effects': ['visual_conditions'], 'callers': ('verify_task_completion',),
        'call_when': 'Group only unresolved extra visual requirements explicitly requested by the user. Reuse any placement-frame judgments already present.'},
    'verify_grasp_held': {'expected_effects': ['object_held'], 'callers': ('verify_grasp',),
        'call_when': 'The lift is complete and measured opening is below 300 counts.'},
}

# A successful visual operation resolves a question. Its answer may be negative.
for purpose, rule in VISUAL_CALL_POLICY.items():
    rule['preconditions'] = ['authorized_caller', 'unresolved_need',
        'task_text' if purpose == 'route_task' else 'executing_wrist' if purpose == 'verify_grasp_held' else 'current_triplet']
    rule['endpoint'] = endpoint_for(rule['expected_effects'])
    if rule['endpoint'] == '/v1/decisions':
        rule['preconditions'].append('one_question')
    if purpose == 'verify_grasp_held':
        rule['preconditions'].extend(['after_lift', 'low_opening'])
    if purpose == 'propose_object_poses':
        rule['preconditions'].extend(['bound_target', 'measured_placement'])
    if purpose in ('locate_and_assign_instances', 'scene_identity_and_roles'):
        rule['verify_placement'] = {
            'call_when': 'After release, retreat and measured return to observation, review the same item on a new triplet. For task1, direct support on the white worktable is sufficient. This verdict also supplies any required unpack input.',
            'preconditions': ['bound_target', 'post_action_frame', 'post_return_frame'],
            'expected_effects': ['placement', 'delivery_identity'],
            'optional_effects': ['unpack_input', 'visual_conditions'],
        }
    if purpose == 'verify_unpacking':
        rule['preconditions'].extend(['post_action_frame', 'post_return_frame'])


def check_request(endpoint, payload, capture, purpose, call):

    from ..robot.contracts import WRIST_CAMERAS
    from ..robot.gripper import position_state

    rule = VISUAL_CALL_POLICY.get(purpose)
    if not rule or not call:
        raise VisualDecisionError('undeclared_visual_call')
    views = capture.get('views', {})
    dated = bool(capture.get('observation_id') and capture.get('generation') is not None
                 and all(v.get('rgb') is not None and v.get('camera_id') == camera
                         and v.get('frame_id') == capture['observation_id']
                         and v.get('robot_generation') == capture['generation'] for camera, v in views.items()))
    needs = call.get('needs', [])
    expected = set(rule['expected_effects'])
    optional = set(rule.get('optional_effects', ()))
    if purpose in ('locate_and_assign_instances', 'scene_identity_and_roles') and call.get('recovery_target_id'):
        expected.remove('roles')
    required = list(rule['preconditions'])
    if call.get('skill') == 'verify_placement' and 'verify_placement' in rule:
        review = rule['verify_placement']
        required.extend(review['preconditions'])
        expected.update(review['expected_effects'])
        optional.update(review['optional_effects'])
    view = call.get('action_view') or {}
    pose = call.get('observation_view') or {}
    arm = call.get('arm')
    wrist = WRIST_CAMERAS.get(arm)
    jaw = capture.get('arms', {}).get(arm, {})
    checks = {
        'authorized_caller': call.get('skill') in rule['callers'],
        'unresolved_need': bool(needs and call.get('trigger') and endpoint_for(needs) == endpoint == rule['endpoint']
                               and expected <= set(needs) <= expected | optional),
        'task_text': capture == {} and len(payload.get('input', [])) == 1
                     and len(payload['input'][0].get('content', ())) == 1
                     and payload['input'][0]['content'][0].get('type') == 'input_text'
                     and bool(payload['input'][0]['content'][0].get('text', '').strip()),
        'current_triplet': dated and set(views) == {'1', '2', '3'} and capture.get('capture_authority') != 'capture_return_rgbd',
        'post_return_frame': bool(capture.get('capture_authority') == call.get('skill')
                                  and pose.get('gripper_open_verified') is True
                                  and pose.get('source') in {'completed_return_motion', 'already_near_observation', 'measured_observation_pose'}
                                  and pose.get('epoch') == view.get('epoch')
                                  and pose.get('session_id') == capture.get('session_id')
                                  and pose.get('generation') == capture.get('generation')
                                  and all(v.get('capture_time', 0) > pose.get('feedback_time', float('inf'))
                                          for v in views.values())),
        'executing_wrist': dated and wrist and set(views) == {wrist} and capture.get('arm') == arm
                           and capture.get('source') == 'gripper_wrist_rgbd',
        'after_lift': bool(wrist and wrist in views and type(call.get('lift_time')) in (float, int)
                           and views[wrist].get('capture_time', 0) > call['lift_time']),
        'low_opening': position_state(jaw.get('gripper_position_counts')) == 'fully_closed',
        'one_question': (len(payload.get('questions', ())) == 1 and len(needs) == 1
                         and payload['questions'][0].get('name') == needs[0]),
        'measured_placement': bool(call.get('object_geometry') in ('CAD', 'OBB')
                                   and call.get('generation') == capture.get('generation')
                                   and call.get('geometry_frame') == capture.get('observation_id')
                                   and (call.get('skill') != 'plan_place'
                                        or call.get('verified_grasp') and call.get('sphere_count', 0) > 0)),
        'bound_target': bool(call.get('target_id') and call.get('destination_id')),
        'post_action_frame': bool(call.get('action_id') and view.get('action_id') == call['action_id']
                                  and view.get('source') == ('policy_stop' if purpose == 'verify_unpacking' else 'retreat')
                                  and view.get('next_capture_id') == capture.get('observation_id')
                                  and view.get('session_id') and view['session_id'] == capture.get('session_id')
                                  and view.get('generation') == capture.get('generation')
                                  and all(v.get('capture_time', 0) > view.get('feedback_time', float('inf'))
                                          for v in views.values())),
    }
    before = {key: checks[key] for key in required}
    if not all(before.values()):
        raise VisualDecisionError('visual_precondition_unmet', evidence={'purpose': purpose, 'preconditions': before})
    return {**call, 'preconditions': before, 'expected_effects': dict.fromkeys(needs)}


def resolved_effects(call, result, initial_assignment=None):
    """Evaluate Known(P) independently of P. An explicit no also resolves P."""

    needs = call['needs']
    if call['skill'] in ('compile_task', 'initial_scene'):
        if not initial_assignment or not getattr(result, 'graph', None):
            return dict.fromkeys(needs)
        call['target_refs'] = [s.ref for s in result.task_selectors if s.selection.role == 'target']
        result = {**initial_assignment, 'camera_boxes': result.scene_inventory}
    review = result.get('placement_review') or result.get('task_conditions') or result
    answers = review.get('judgments', {})
    # Keep the original list of needs intact even for an inconclusive or inapplicable answer.
    effects = dict.fromkeys(needs)
    for need in needs:
        if need == 'graph':
            known = True
        elif need in ('placement', 'object_held', 'task_route', 'unpack_input'):
            key = 'input_on_table' if need == 'unpack_input' else need
            known = answers[key]['status'] in {'PASS', 'FAIL', 'known'}
        elif need in ('branch', 'visual_conditions'):
            checks = [v for k, v in answers.items() if k not in ('placement', 'input_on_table')]
            if not checks:
                raise VisualDecisionError('visual_question_unanswered')
            known = all(v['status'] in ('yes', 'no', 'proposed') for v in checks)
        elif need == 'object_poses':
            known = result['status'] == 'ready' and len(result['poses']) == 4
        elif need == 'unpack_result':
            comparison = result['unpack_comparison']
            known = comparison['verdict'] == 'FAIL' or bool(comparison.get('accepted_group'))
        elif need == 'source_census':
            known = result['source_state'] in ('HAS_MATCH', 'EMPTY_CONFIRMED')
        elif need == 'boxes':
            known = isinstance(result['camera_boxes'], (list, tuple))
        elif need == 'delivery_identity':
            known = any(g['history'] == call['target_id'] for g in result['groups'])
        elif need in ('identity', 'support') and call.get('recovery_target_id'):
            # Resurvey the original item even when there are no new role selectors.
            known = any(g['history'] == call['recovery_target_id'] and (need == 'identity' or g.get('support'))
                        for g in result['groups'])
        elif 'unpack_result' in needs and (need == 'identity' or need == 'support' and 'next_target' not in needs):
            # A verified new product has no historical ID. verify_unpack registers it later.
            comparison = result['unpack_comparison']
            if comparison['verdict'] == 'FAIL':
                continue
            product = comparison.get('accepted_group')
            known = bool(product) and (need == 'identity' or any(
                g['group'] == product and g.get('support') for g in result['groups']))
        elif need in ('identity', 'support') and not result['selector_groups']:
            groups = [group for group in result['groups'] if not call.get('target_id')
                      or group['history'] == call['target_id']]
            known = bool(groups) and all(group['history'] != 'NO_BIND' and (
                need == 'identity' or group.get('support') is not None) for group in groups)
        elif need == 'identity':
            selected = {name for names in result['selector_groups'].values() for name in names}
            known = bool(selected or result['source_state'] == 'EMPTY_CONFIRMED') and all(
                g['history'] != 'NO_BIND' for g in result['groups'] if g['group'] in selected)
        elif need in ('support', 'next_target'):
            targets = {g for ref in call.get('target_refs', ()) for g in result['selector_groups'].get(ref, ())}
            if not targets and (result['source_state'] == 'EMPTY_CONFIRMED' or not call.get('target_refs')):
                continue
            known = bool(targets)
            if need == 'support':
                known = known and all(g.get('support') is not None for g in result['groups'] if g['group'] in targets)
        elif need == 'roles':
            roles = result['selector_groups']
            known = bool(roles and all(roles.values()) or result['source_state'] == 'EMPTY_CONFIRMED')
        else:
            raise VisualDecisionError('unknown_visual_need:' + need)
        effects[need] = True if known else None
    return effects


def condition_result(requests, answers, evidence):
    judgments = {}
    for request in requests:
        value = answers[request.name]
        if isinstance(request, ChoiceRequest):
            judgments[request.name] = {'status': 'unknown' if value == 'unknown' else 'proposed',
                                       'value': value, 'selection_mode': 'proposal'}
        else:
            judgments[request.name] = {'status': value}
    return {'judgments': judgments, 'evidence': {**evidence, 'component': 'responses',
            'questions': [q.model_dump(mode='json') for q in requests], 'answers': answers}}
