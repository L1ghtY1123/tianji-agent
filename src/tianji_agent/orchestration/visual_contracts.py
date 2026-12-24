"""The planner and both model clients use the same information contracts."""

def visual_needs(registry, *skills):
    return list(dict.fromkeys(need for name in skills for need in registry.contracts[name].visual_needs))


def endpoint_for(needs):
    if not needs:
        raise ValueError('visual_call_without_information_need')
    if len(needs) == 1 and needs[0] == 'object_held':
        return '/v1/decisions'
    return '/v1/responses'


# The same permission table is published to the compiler and enforced at the HTTP boundary.
GROUNDING_CALLERS = ('observe_scene', 'check_remaining_inputs', 'select_target', 'verify_task_completion', 'ground_task', 'verify_placement')
VISUAL_CALL_POLICY = {
    'compile_task': {'expected_effects': ['graph', 'boxes', 'identity', 'roles', 'support'], 'callers': ('compile_task',),
        'call_when': 'First synchronized triplet only. Return graph, inventory with per-camera boxes, identity, roles, support, order and source census together.'},
    'locate_and_assign_instances': {'expected_effects': ['boxes', 'identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target', 'station_review'],
        'call_when': 'A new survey or source census needs missing boxes. Include identity and roles in the same answer. ground_task only during recovery.'},
    'scene_identity_and_roles': {'expected_effects': ['identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target', 'station_review'],
        'call_when': 'Current boxes exist but role or history bindings are missing. Reuse a matching assignment. ground_task only during recovery.'},
    'propose_object_poses': {'expected_effects': ['object_poses'], 'callers': ('perceive_placement_zone', 'plan_place'),
        'call_when': 'Request four object poses once target, destination, CAD/OBB, support and scene are bound. Skip demo. Only plan_place recovery uses the verified attachment to request a replacement set.'},
    'verify_unpacking': {'expected_effects': ['unpack_result', 'boxes', 'identity'], 'callers': ('verify_unpack',),
        'optional_effects': ['roles', 'support', 'source_census', 'next_target', 'visual_conditions'],
        'call_when': 'Only after the bound VLA stop. Compare pre-policy RGB and the new triplet. Bind the new black CAD part on the work table. Include required next inputs and final conditions when processing ends the round.'},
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
        'executing_wrist' if purpose == 'verify_grasp_held' else 'current_triplet']
    rule['endpoint'] = endpoint_for(rule['expected_effects'])
    if rule['endpoint'] == '/v1/decisions':
        rule['preconditions'].append('one_question')
    if purpose == 'propose_object_poses':
        rule['preconditions'].extend(['bound_target', 'measured_placement'])
    if purpose in ('locate_and_assign_instances', 'scene_identity_and_roles'):
        rule['verify_placement'] = {
            'preconditions': ['bound_target', 'post_action_frame'],
            'expected_effects': ['placement', 'delivery_identity'],
            'optional_effects': ['unpack_input', 'visual_conditions'],
        }
    if purpose == 'verify_unpacking':
        rule['preconditions'].append('post_action_frame')


def check_request(endpoint, payload, capture, purpose, call):
    from .visual_api import VisualDecisionError

    rule = VISUAL_CALL_POLICY.get(purpose)
    if not rule or not call:
        raise VisualDecisionError('undeclared_visual_call')
    views = capture.get('views', {})
    dated = bool(capture.get('observation_id') and capture.get('generation') is not None
                 and all(v.get('rgb') is not None for v in views.values()))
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
    checks = {
        'authorized_caller': call.get('skill') in rule['callers'],
        'unresolved_need': bool(needs and call.get('trigger') and endpoint_for(needs) == endpoint == rule['endpoint']
                               and expected <= set(needs) <= expected | optional),
        'current_triplet': dated and set(views) == {'1', '2', '3'},
        'executing_wrist': dated and len(views) == 1 and capture.get('source') == 'gripper_wrist_rgbd',
        'one_question': len(payload.get('questions', [])) == 1 and len(needs) == 1,
        'measured_placement': bool(call.get('object_geometry') in ('CAD', 'OBB') and call.get('scene_token')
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
    from .visual_api import VisualDecisionError

    needs = call['needs']
    if 'graph' in needs:
        if not initial_assignment or not getattr(result, 'graph', None):
            return dict.fromkeys(needs)
        call['target_refs'] = [s.ref for s in result.task_selectors if s.selection.role == 'target']
        result = {**initial_assignment, 'camera_boxes': result.scene_inventory}
    review = result.get('placement_review') or result.get('task_conditions') or result
    answers = review.get('judgments', {})
    effects = {}
    for need in needs:
        if need == 'graph':
            known = True
        elif need in ('placement', 'object_held', 'unpack_input'):
            key = 'input_on_table' if need == 'unpack_input' else need
            known = answers[key]['status'] in {'PASS', 'FAIL', 'known'}
        elif need in ('branch', 'visual_conditions'):
            checks = [v for k, v in answers.items() if k not in ('placement', 'input_on_table')]
            if not checks:
                raise VisualDecisionError('visual_question_unanswered')
            known = all(v['status'] in ('yes', 'no', 'proposed') for v in checks)
        elif need == 'object_poses':
            known = bool(result['poses'])
        elif need == 'unpack_result':
            comparison = result['unpack_comparison']
            known = comparison['verdict'] == 'FAIL' or bool(comparison.get('accepted_group'))
        elif need == 'source_census':
            known = result['source_state'] in ('HAS_MATCH', 'EMPTY_CONFIRMED')
        elif need == 'station_review':
            reviews = result.get('station_review') or {}
            known = bool(reviews) and all(item['state'] in ('PRESENT', 'REMOVED') and item['camera']
                                          for item in reviews.values())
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
        elif need in ('identity', 'roles', 'support') and 'delivery_identity' in needs and not result['selector_groups']:
            # A handoff can review a single delivered ID without assigning any new pickup roles.
            continue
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
            known = bool(any(result['selector_groups'].values()) or result['source_state'] == 'EMPTY_CONFIRMED')
        else:
            raise VisualDecisionError('unknown_visual_need:' + need)
        effects[need] = True if known else None
    return effects
