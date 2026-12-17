"""The planner and both model clients use the same information contracts."""

def visual_needs(registry, *skills):
    return list(dict.fromkeys(need for name in skills for need in registry.contracts[name].visual_needs))


def endpoint_for(needs):
    if not needs:
        raise ValueError('visual_call_without_information_need')
    if len(needs) == 1 and needs[0] in ('object_held', 'predicate'):
        return '/v1/decisions'
    return '/v1/responses'


# The same permission table is published to the compiler and enforced at the HTTP boundary.
GROUNDING_CALLERS = ('observe_scene', 'check_remaining_inputs', 'select_target', 'verify_task_completion', 'ground_task', 'verify_placement')
VISUAL_CALL_POLICY = {
    'compile_task': {'expected_effects': ['graph', 'boxes', 'identity', 'roles', 'support'], 'callers': ('compile_task',),
        'call_when': 'First synchronized triplet only. Return graph, inventory, identity, roles, support, order and source census together.'},
    'locate_and_assign_instances': {'expected_effects': ['boxes', 'identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target'],
        'call_when': 'A new survey or source census needs missing boxes. Include identity and roles in the same answer. ground_task only during recovery.'},
    'scene_identity_and_roles': {'expected_effects': ['identity', 'roles', 'support'], 'callers': GROUNDING_CALLERS,
        'optional_effects': ['source_census', 'next_target'],
        'call_when': 'Current boxes exist but role or history bindings are missing. Reuse a matching assignment. ground_task only during recovery.'},
    'propose_object_poses': {'expected_effects': ['object_poses'], 'callers': ('perceive_placement_zone',),
        'call_when': 'Start with the bound CAD/OBB, support and scene. Collect only at plan_place after lift and verified attachment. Skip the left-bin pink-to-A demo.'},
    'verify_unpack_input': {'expected_effects': ['placement', 'unpack_input'], 'callers': ('prepare_unpack',),
        'call_when': 'Only released mode needs to check that the staged input is still on the table before VLA.'},
    'verify_unpacking': {'expected_effects': ['unpack_result', 'boxes', 'identity'], 'callers': ('verify_unpack',),
        'optional_effects': ['source_census'],
        'call_when': 'After confirmed VLA stop at the current pose. Compare before/after, bind product boxes and include any required final source census.'},
    'evaluate_graph_condition': {'expected_effects': ['branch'], 'callers': ('router',),
        'call_when': 'A verbatim independent branch condition needs a current post-action triplet. A router cannot capture.'},
    'verify_task_visual_conditions': {'expected_effects': ['visual_conditions'], 'callers': ('verify_task_completion',),
        'call_when': 'Group only unresolved extra visual requirements explicitly requested by the user. Reuse any placement-frame judgments already present.'},
    'verify_grasp_held': {'expected_effects': ['object_held'], 'callers': ('verify_grasp',),
        'call_when': 'The lift is complete and measured opening alone cannot resolve holding.'},
    'judge_predicate': {'expected_effects': ['predicate'], 'callers': ('router', 'verify_task_completion'),
        'call_when': 'One explicit boolean visual condition remains and its subject is specified.'},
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
    if 'placement' in rule['expected_effects']:
        rule['preconditions'].append('bound_target')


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
    if purpose in ('locate_and_assign_instances', 'scene_identity_and_roles'):
        if call.get('recovery_target_id'):
            expected.remove('roles')
        if call.get('skill') == 'verify_placement':
            expected.update(('placement', 'delivery_identity'))
            optional.add('visual_conditions')
    checks = {
        'authorized_caller': call.get('skill') in rule['callers'],
        'unresolved_need': bool(needs and call.get('trigger') and endpoint_for(needs) == endpoint == rule['endpoint']
                               and expected <= set(needs) <= expected | optional),
        'current_triplet': dated and set(views) == {'1', '2', '3'},
        'executing_wrist': dated and len(views) == 1 and capture.get('source') == 'gripper_wrist_rgbd',
        'one_question': len(payload.get('questions', [])) == 1 and len(needs) == 1,
        'measured_placement': bool(call.get('object_geometry') in ('CAD', 'OBB') and call.get('scene_token')
                                   and call.get('geometry_frame') == capture.get('observation_id')),
        'bound_target': bool(call.get('target_id') and call.get('destination_id')),
    }
    required = list(rule['preconditions'])
    if 'placement' in needs and 'bound_target' not in required:
        required.append('bound_target')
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
    review = result.get('placement_review', result)
    answers = review.get('judgments', {})
    effects = {}
    for need in needs:
        if need == 'graph':
            known = True
        elif need in ('placement', 'object_held', 'unpack_input'):
            key = 'input_on_table' if need == 'unpack_input' else need
            known = answers[key]['status'] in {'yes', 'no', 'known'}
        elif need in ('predicate', 'branch', 'visual_conditions'):
            checks = [v for k, v in answers.items() if k not in ('placement', 'input_on_table')]
            if not checks:
                raise VisualDecisionError('visual_question_unanswered')
            known = all(v['status'] in ('yes', 'no', 'proposed') for v in checks)
        elif need == 'object_poses':
            known = bool(result['poses'])
        elif need == 'unpack_result':
            comparison = result['unpack_comparison']
            known = comparison['verdict'] == 'NOT_UNPACKED' or bool(comparison.get('accepted_group'))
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
        elif need == 'identity' and 'unpack_result' in needs:
            # A verified new product has no historical ID. verify_unpack registers it later.
            comparison = result['unpack_comparison']
            if comparison['verdict'] == 'NOT_UNPACKED':
                continue
            known = bool(comparison.get('accepted_group'))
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
