"""Structural and conservative dataflow checks for executable graphs; no synthesis."""
from collections import deque

from jsonschema import Draft202012Validator

from .graph import required_recoveries
from .subgraph_library import bound_template, library_catalog, template_checks
from .registry import argument_contract, missing_alternatives, replaced_bindings, required_facts


class GraphValidationError(ValueError):
    """Report independent errors while preserving the first error code for callers."""

    def __init__(self, issues, counterexamples=()):
        self.issues = list(dict.fromkeys(issues))
        self.counterexamples = list(counterexamples)
        super().__init__(self.issues[0])


def fact_producers(catalog):
    """Index the same successful effects for graph authoring and error reports."""
    sources = {}
    for skill, contract in catalog.items():
        effects = dict.fromkeys(contract.get('provides', []), True)
        effects.update(contract.get('planning_effects', {}))
        rules = contract.get('argument_rules', ())
        for fact, value in effects.items():
            if value is not None:
                sources.setdefault((fact, value), []).append({'skill': skill, 'arguments': {}})
        for rule in rules:
            for fact, value in rule['effects'].items():
                if value is not None and value != effects.get(fact):
                    sources.setdefault((fact, value), []).append({'skill': skill, 'arguments': rule['when_arguments']})
    return sources


def fact_dependencies(facts, path, nodes, catalog):
    """Explain a rejected path from the same contracts used by the validator."""
    result = {}
    sources = fact_producers(catalog)
    for fact, expected in facts.items():
        producers = sources.get((fact, expected), [])
        last_change = None
        for step in reversed(path):
            identifier, _, outcome = step.rpartition('/')[2].rpartition(':')
            node = nodes.get(identifier, {})
            if node.get('type') != 'skill':
                continue
            contract = argument_contract(catalog[node['skill']], node['arguments'])
            effects = contract.get('planning_effects', {})
            if (outcome != 'success' and fact in contract.get('failure_preserves', [])
                    and fact not in contract.get('failure_effects', {})):
                continue
            changes = {key: None for key in effects}
            if contract.get('invalidates_observation'):
                changes.update(capture_ready=False, initial_capture=False)
                if node['skill'] != 'move_to_observe' or outcome != 'success':
                    changes['task_verified'] = False
            changes.update(dict.fromkeys(contract.get('provides', []), outcome == 'success'))
            if outcome == 'success':
                changes.update({key: value for key, value in effects.items() if value is not None})
            elif outcome in {'failure', 'unknown'}:
                changes.update(contract.get('failure_effects', {}))
            if fact in changes:
                last_change = {'node': identifier, 'skill': node['skill'], 'outcome': outcome,
                               'value': changes[fact]}
                break
        result[fact] = {'last_change': last_change, 'established_by': producers}
    return result


COMPUTATION_FACTS = {
    'choose_arm': 'arms_evaluated', 'generate_grasps': 'grasp_candidates_generated',
    'filter_grasp_poses': 'grasps_ready', 'perceive_placement_zone': 'placement_zone_ready',
    'plan_grasp': 'grasp_plan_ready', 'plan_place': 'place_plan_ready',
}


def _observation_work(node):
    """A graph request that can already have been satisfied on this incoming path."""
    if node['type'] == 'router':
        if node.get('rule') in {'observation_pose', 'unpack_approach'}:
            return None
        # Choice routers also depend on the remaining budget of each branch.
        return None if node.get('choices') else ('visual_condition', node['condition'])
    skill, args = node.get('skill'), node.get('arguments', {})
    if skill == 'capture_return_rgbd':
        return skill, ''
    if skill == 'observe_scene':
        return skill, args.get('analysis_scope', 'scene')
    if skill == 'update_scene':
        return skill, 'pickup' if args.get('bind_target') else 'observation'
    if skill == 'choose_arm':
        return skill, args.get('arm', 'auto')
    if skill in COMPUTATION_FACTS or skill in {'ground_task', 'check_remaining_inputs', 'verify_placement'}:
        return skill, ''
    return None


def _completed_observation_work(completed, node, contract, status, work):
    skill = node['skill']
    if status not in {'success', 'empty'} or contract.get('invalidates_observation'):
        return frozenset()
    if skill in {'ground_task', 'check_remaining_inputs', 'capture_return_rgbd'}:
        return frozenset({work})
    if skill == 'observe_scene':
        evidence = {pair for pair in completed if pair[0] in {'ground_task', 'check_remaining_inputs'}}
        evidence.add(work)
        if work[1] == 'next_input':
            evidence.add(('observe_scene', 'scene'))
        return frozenset(evidence)
    if contract.get('captures_observation'):
        return frozenset()
    # A skill can change the bindings supplied to a visual question.
    effects = contract.get('planning_effects', {})
    invalidated = {name for name, fact in COMPUTATION_FACTS.items() if fact in effects and effects[fact] is not True}
    current = frozenset(pair for pair in completed if pair[0] != 'visual_condition' and pair[0] not in invalidated)
    if skill == 'bind_next_transfer':
        # This skill proves the preceding physical deliveries before it can select the next input.
        return frozenset({('bind_next_transfer', '')})
    if skill in {'select_target', 'identify_target', 'identify_destination'}:
        return frozenset(pair for pair in current if pair[0] not in COMPUTATION_FACTS) - {
            ('update_scene', 'pickup'), ('check_remaining_inputs', '')}
    if work:
        return frozenset(pair for pair in current if pair[0] != skill) | {work}
    return current


def _invocation_conflict(node, facts, completed, single_transfer):
    """Check alternative receipt sources and frame provenance across expanded scopes."""
    if facts.get('vla_pose_ready') and node['type'] in {'skill', 'router'} and node.get('skill') != 'vla_unpack':
        return 'vla_preparation_requires_immediate_start'
    if facts.get('task_verified'):
        # A verified task may only prepare and perform its final, empty-handed return.
        if node['type'] == 'router' and node.get('rule') != 'observation_pose':
            return 'visual_judgment_after_task_verification'
        if node['type'] == 'skill':
            allowed = {'observe_scene': {'analysis_scope': 'return_motion'},
                       'update_scene': {}, 'move_to_observe': {}}
            args = allowed.get(node['skill'])
            if args is None or any(node['arguments'].get(k) != v for k, v in args.items()):
                return 'only_return_after_task_verification'
    if node['type'] == 'router':
        if node.get('rule') == 'unpack_approach':
            return None
        if node.get('rule') == 'observation_pose':
            initial = facts.get('initial_capture') and completed == {('ground_task', '')}
            if not (initial or facts.get('unpack_verified') or facts.get('release_verified')
                    or ('bind_next_transfer', '') in completed
                    or facts.get('task_verified')):
                return 'pose_check_requires_action_receipt'
            return None
        if facts.get('initial_capture'):
            return 'initial_frame_responses_already_used'
        if facts.get('capture_ready') is False:
            return 'fresh_observation_required_before_visual_judgment'
        return None
    skill = node.get('skill')
    if skill == 'update_scene':
        depth = ('capture_return_rgbd', '') in completed or ('observe_scene', 'return_motion') in completed
        if facts.get('task_verified') and not depth:
            return 'return_requires_action_depth'
    if skill == 'move_to_observe':
        if single_transfer and not (facts.get('release_verified') or facts.get('unpack_verified') or facts.get('task_verified')):
            return 'single_transfer_requires_initial_pickup_view'
        if ((facts.get('release_verified') or facts.get('unpack_verified'))
                and ('capture_return_rgbd', '') not in completed and ('observe_scene', 'return_motion') not in completed):
            return 'return_requires_action_depth'
    if skill == 'identify_destination':
        args = node['arguments']
        if (args['release_mode'] == 'container_release') != (args['destination_kind'] == 'container'):
            return 'destination_release_mode_mismatch'
    if skill == 'verify_release' and node['arguments']['release_mode'] != facts.get('bound_release_mode'):
        return 'release_verification_mode_mismatch'
    if skill == 'verify_placement' and facts.get('place_verification_completed'):
        return 'delivery_already_verified'
    return None


def validate_capabilities(graph, catalog, *, task=None, initial_bindings=(), initial_facts=None,
                          single_transfer=False, phase_task1_targets=()):
    # Root obligations are properties of the authored task, never mutations of a skill contract.
    require_completion = bool(task and task.supported)
    product_delivery = bool(task.destination_ref) if task else None
    owned = [s.task for s in graph.subgraphs if s.task is not None]
    delivery_required = require_completion and product_delivery and not owned
    visual_required = require_completion and any(t.visual_completion_conditions for t in (task, *owned))
    data = graph.model_dump()
    scopes = {scope['id']: scope for scope in [data, *data['subgraphs']]}
    all_nodes = {node['id']: node for scope in scopes.values() for node in scope['nodes']}
    issues = []
    counterexamples = {}
    derived = {'$product'} | {key for contract in catalog.values() for key in contract.get('result_bindings', {})}
    def refs(value):
        if isinstance(value, str):
            return {value} if value.startswith('$') else set()
        if isinstance(value, dict):
            return set().union(*(refs(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(refs(item) for item in value))
        return set()
    for scope in scopes.values():
        if require_completion and not any(node['type'] == 'end' for node in scope['nodes']):
            leaves = [node['id'] for node in scope['nodes']
                      if not any(edge['source'] == node['id'] for edge in scope['edges'])]
            issues.append('graph_scope_missing_return:' + scope['id'] + ':leaves=' + ','.join(leaves))
        for node in scope['nodes']:
            if node['type'] == 'skill':
                if node['skill'] not in catalog:
                    issues.append('unknown_skill:' + node['id'] + ':' + node['skill'])
                    continue
                allowed = set(catalog[node['skill']].get('outcomes', ['success', 'failure', 'unknown']))
                for edge in scope['edges']:
                    if edge['source'] == node['id'] and edge['on'] not in allowed:
                        issues.append('skill_outcome_not_declared:' + node['id'] + ':' + edge['on'])
                arguments = node['arguments']
                for error in Draft202012Validator(catalog[node['skill']]['arguments']).iter_errors(arguments):
                    issues.append('invalid_skill_arguments:' + node['id'] + ':' + error.json_path + ':' + error.message)
                unknown = refs(node['arguments']) - derived - {'$target', '$source', '$destination', '$work_area'}
                if unknown:
                    issues.append('invalid_argument_binding:' + node['id'] + ':' + ','.join(sorted(unknown)))
            elif node.get('rule') == 'unpack_approach' and (scope.get('template_id') != 'unpack_v1'
                    or scope['entry'] != node['id'] or not any(n.get('skill') == 'prepare_unpack' for n in scope['nodes'])):
                issues.append('unpack_approach_requires_template:' + node['id'])
    if issues:
        raise GraphValidationError(issues)

    authorized = {route.kind: set(route.sources) for route in graph.recovery_routes}

    templates = library_catalog(catalog) if any(s.get('template_id') for s in scopes.values()) else {}

    def visit(scope, facts, bindings, completed=frozenset(), path=(), root_call=None, delivery=product_delivery):
        contract_scope = bound_template(scope, templates)

        def check_interface(phase, state, trace):
            if initial_facts is None or not contract_scope:
                return True
            checks = template_checks(contract_scope, phase, state)
            if phase == 'success':
                for effect, verifiers in contract_scope.get('verify_by', {}).items():
                    key = 'pending_effect:' + effect
                    checks[key] = state.get(key) == tuple(verifiers)
            missing = sorted(key for key, ok in checks.items() if not ok)
            if not missing:
                return True
            issue = 'subgraph_' + phase + '_unmet:' + scope['id'] + ':' + ','.join(missing)
            issues.append(issue)
            counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'symbolic_path': list(trace),
                'actual': {key: state.get(key, False) for key in missing}, 'requires_any': contract_scope.get('requires_any', [])})
            return False

        if not check_interface('requires', facts, path):
            return []
        nodes = {node['id']: node for node in scope['nodes']}
        routes = {(edge['source'], edge['on']): edge['target'] for edge in scope['edges']}
        pending = deque([(scope['entry'], facts, bindings, completed, path)])
        seen, ends = set(), []
        while pending:
            identifier, state, available, completed, path = pending.popleft()
            signature = (identifier, tuple(sorted(state.items())), tuple(sorted(available)), completed)
            if signature in seen:
                continue
            seen.add(signature)
            if len(seen) > 8192:
                raise ValueError('graph_validation_budget_exceeded')
            node = nodes[identifier]
            kind = node['type']
            if initial_facts is not None:
                conflict = _invocation_conflict(node, state, completed, single_transfer)
                if conflict:
                    issue = conflict + ':' + scope['id'] + '/' + identifier
                    issues.append(issue)
                    counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'node': identifier,
                        'symbolic_path': list(path), 'actual': state})
                    continue
            work = _observation_work(node)
            if work is not None and work in completed:
                calculation = work[0] in COMPUTATION_FACTS or work[0] == 'verify_placement'
                code = 'duplicate_skill_calculation:' if calculation else 'duplicate_observation_work:'
                issue = code + scope['id'] + '/' + identifier + ':' + ':'.join(filter(None, work))
                issues.append(issue)
                counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'node': identifier,
                    'symbolic_path': list(path), 'already_available': list(work)})
            outcomes = []
            if kind == 'end':
                if node['status'] == 'success':
                    if not check_interface('success', state, path):
                        continue
                ends.append((node['status'], state, available, completed, path + (scope['id'] + '/' + identifier,)))
                continue
            pose_check = kind == 'router' and node.get('rule') == 'observation_pose'
            # Keep the action receipt pending across calls until its own reviewer consumes it.
            process = state.get('unpack_pending')
            placement = state.get('place_execution_completed') and not state.get('place_verification_completed')
            if (process or placement) and kind in {'skill', 'router'}:
                step = node.get('skill')
                if not process and not state.get('release_verified'):
                    allowed = step == 'verify_release'
                else:
                    allowed = step == ('verify_unpack' if process else 'verify_placement')
                if not allowed:
                    issues.append('action_requires_immediate_review:' + scope['id'] + '/' + identifier)
                    continue
            if kind == 'skill':
                if node['skill'] == 'capture_return_rgbd':
                    issues.append('return_capture_reserved_for_recovery:' + identifier)
                    continue
                motion_survey_update = node['skill'] == 'update_scene' and bool(
                    completed & {('capture_return_rgbd', ''), ('observe_scene', 'return_motion')})
                if require_completion:
                    call = root_call or identifier
                    task1 = scope.get('template_id') == 'task1' or state.get('pending_task1_review', False)
                    required = required_recoveries(node['skill'], node['arguments'], task1=task1, motion_survey_update=motion_survey_update)
                    for recovery in sorted(required):
                        if call not in authorized.get(recovery, ()):
                            issue = 'missing_recovery_route:' + recovery + ':' + call
                            issues.append(issue)
                            counterexamples.setdefault(issue, {'error': issue, 'root_node_id': call,
                                'required_kind': recovery, 'skill': node['skill'], 'node': identifier,
                                'scope': scope['id'], 'symbolic_path': list(path)})
                phase = state.get('transfer_phase', 1)
                if (state.get('return_for_task1') and node['skill'] in {'identify_target', 'prepare_unpack'}
                        and scope.get('template_id') != 'task1'):
                    issues.append('unnecessary_observation_return:' + scope['id'] + '/' + identifier)
                    continue
                if node['skill'] == 'bind_next_transfer':
                    if node['arguments']['phase'] != phase + 1 or phase >= len(phase_task1_targets):
                        issues.append('transfer_phase_out_of_order:' + identifier)
                        continue
                elif node['skill'] == 'verify_task_completion' and phase < len(phase_task1_targets):
                    issues.append('transfer_phase_unfinished:' + identifier)
                    continue
                elif node['skill'] == 'identify_target' and phase_task1_targets:
                    target = node['arguments']['target_id']
                    if phase > 1 and target != '$selected':
                        issues.append('transfer_phase_requires_selected:' + identifier)
                        continue
                    # A verified product belongs to its own delivery, even when its input required task1.
                    expected = phase_task1_targets[phase - 1]
                    if scope.get('template_id') == 'task1':
                        if target not in expected:
                            issues.append('task1_source_or_scope_mismatch:' + identifier)
                            continue
                    elif expected and target != '$product':
                        issues.append('task1_required:' + identifier)
                        continue
                missing = refs(node['arguments']) & (derived | {'$target'}) - available
                if missing:
                    issue = 'unbound_policy_reference:' + identifier + ':' + ','.join(sorted(missing))
                    issues.append(issue)
                    counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'node': identifier,
                        'symbolic_path': list(path), 'required_bindings': sorted(missing),
                        'available_bindings': sorted(available),
                        'binding_dependencies': {binding: {'established_by': [
                            {'skill': name, 'result_field': contract['result_bindings'][binding]}
                            for name, contract in catalog.items() if binding in contract.get('result_bindings', {})],
                            'reset_by': [name for name, contract in catalog.items()
                                         if binding in replaced_bindings(contract.get('result_bindings', {}), derived)]}
                            for binding in sorted(missing)}})
                contract = catalog[node['skill']]
                contract = argument_contract(contract, node['arguments'], motion_survey_update=motion_survey_update)
                if initial_facts is not None and (missing_any := missing_alternatives(contract, state)):
                    issue = 'planning_requires_any:' + identifier + ':' + ','.join(missing_any)
                    issues.append(issue)
                    counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'node': identifier,
                        'symbolic_path': list(path), 'requires_any': missing_any})
                    continue
                required = required_facts(contract, state)
                next_input = work == ('observe_scene', 'next_input')
                if delivery_required and (next_input or node['skill'] == 'check_remaining_inputs'
                        or node['skill'] == 'verify_task_completion' and task.scope == 'ids'):
                    required['release_verified'] = True
                if require_completion and next_input and task.scope in {'all', 'count'}:
                    required['more_inputs'] = True
                if visual_required and node['skill'] == 'verify_task_completion':
                    required['initial_capture'] = False
                conflicts = [key for key, expected in required.items()
                             if state.get(key, False) != expected]
                if initial_facts is not None and conflicts:
                    issue = 'planning_precondition_not_satisfied:' + identifier + ':' + ','.join(sorted(conflicts))
                    issues.append(issue)
                    counterexamples.setdefault(issue, {'error': issue, 'scope': scope['id'], 'node': identifier,
                        'symbolic_path': list(path), 'required': {key: required[key] for key in conflicts},
                        'actual': {key: state.get(key, False) for key in conflicts},
                        'fact_dependencies': fact_dependencies(
                            {key: required[key] for key in conflicts}, path, all_nodes, catalog)})
                if missing or initial_facts is not None and conflicts:
                    # This path cannot establish effects. Other reachable paths can still be checked.
                    continue
                effects = contract.get('planning_effects', {})
                if node['skill'] == 'verify_unpack' and delivery is not None:
                    effects = {**effects, 'needs_place': delivery}
                produced = set(contract.get('result_bindings', {}))
                retained = available - replaced_bindings(produced, derived)
                statuses = list(contract.get('outcomes', ['success', 'failure', 'unknown']))
                for rule in contract.get('outcome_rules', []):
                    if all(key in state and state[key] == value for key, value in rule['when'].items()):
                        statuses = [status for status in statuses if status in rule['statuses']]
                for status in statuses:
                    changed = {key: value for key, value in state.items() if key not in effects}
                    if contract.get('invalidates_observation'):
                        changed.update(capture_ready=False, initial_capture=False)
                        if node['skill'] != 'move_to_observe' or status != 'success':
                            changed['task_verified'] = False
                    changed.update(dict.fromkeys(contract.get('provides', []), status == 'success'))
                    if status == 'success':
                        changed.update({key: value for key, value in effects.items() if value is not None})
                        if node['skill'] == 'move_to_observe' and not state.get('task_verified'):
                            changed['return_for_task1'] = True
                        elif node['skill'] == 'identify_target':
                            changed.pop('return_for_task1', None)
                        if node['skill'] == 'identify_destination':
                            changed['bound_release_mode'] = node['arguments']['release_mode']
                        elif node['skill'] == 'bind_next_transfer':
                            changed['transfer_phase'] = node['arguments']['phase']
                        elif node['skill'] == 'execute_place' and scope.get('template_id') == 'task1':
                            changed['pending_task1_review'] = True
                        elif node['skill'] == 'verify_placement':
                            changed.pop('pending_task1_review', None)
                        # Every publication on a successful path must serve a compatible motion.
                        if require_completion and node['skill'] == 'update_scene':
                            if 'pending_scene' in state:
                                issues.append('collision_scene_not_consumed:' + state['pending_scene'][0])
                            changed['pending_scene'] = (identifier, work[1])
                        elif 'pending_scene' in state:
                            request, purpose = state['pending_scene']
                            consumers = ('plan_grasp',) if purpose == 'pickup' else ('move_to_observe', 'prepare_unpack')
                            if node['skill'] in consumers:
                                changed.pop('pending_scene')
                            elif node['skill'] == 'observe_scene' or contract.get('invalidates_observation'):
                                issues.append('collision_scene_not_consumed:' + request)
                        # A successful command leaves an obligation across subgraph boundaries.
                        for fact in contract.get('expected_effects', ()):
                            key = 'pending_effect:' + fact
                            verifiers = contract.get('verify_by', {}).get(fact)
                            if verifiers:
                                if key in state:
                                    issues.append('unverified_effect_repeated:' + fact)
                                changed[key] = tuple(verifiers)
                            elif node['skill'] in state.get(key, ()):
                                changed.pop(key, None)
                    else:
                        # A task1 entry survey can prove a batch empty before there is a target to bind.
                        if (node['skill'] == 'select_target' and status == 'empty' and phase_task1_targets
                                and phase_task1_targets[phase - 1]):
                            changed.pop('return_for_task1', None)
                        changed.update({key: state[key] for key in contract.get('failure_preserves', []) if key in state})
                        if status in {'failure', 'unknown'}:
                            for key, value in contract.get('failure_effects', {}).items():
                                if value is None:
                                    changed.pop(key, None)
                                else:
                                    changed[key] = value
                    established = _completed_observation_work(completed, node, contract, status, work)
                    outcomes.append((status, changed, retained | (produced if status == 'success' else set()), established, path))
            elif node.get('rule') == 'unpack_approach':
                # The current joint feedback is available at execution only.
                statuses = ['prepare', 'unknown']
                if state.get('release_verified'):
                    statuses.append('survey')
                elif not state.get('observation_map_ready'):
                    statuses.append('map')
                outcomes = [(s, state, available, completed, path) for s in statuses]
            elif pose_check:
                if state.get('task_verified') and not (state.get('release_verified') or state.get('unpack_verified')):
                    # Initially empty, already observed. There is no action map to return on.
                    statuses = ('yes', 'unknown')
                else:
                    statuses = ('yes', 'no', 'unknown')
                outcomes = [(s, {**state, 'observation_pose_ready': s == 'yes'}, available, completed, path)
                            for s in statuses]
            elif kind == 'router':
                established = completed | {work} if work else completed
                outcomes = [(status, state, available, established, path) for status in (node.get('choices') or ('yes', 'no', 'unknown'))]
            elif kind == 'subgraph':
                child = scopes[node['subgraph_id']]
                child_state, child_bindings = dict(state), set(available)
                if child['task'] is not None:
                    child_bindings = (child_bindings - derived) | {'$target'}
                    for key in ('target_identified', 'destination_bound', 'arm_selected', 'grasp_planned', 'place_planned', 'task_verified'):
                        child_state.pop(key, None)
                owned = child['task'] is not None
                for status, changed, outputs, child_work, child_path in visit(child, child_state, child_bindings,
                        frozenset() if owned else completed, path + (scope['id'] + '/' + identifier + ':call',),
                        root_call or identifier, bool(child['task']['destination_ref']) if owned else delivery):
                    outcomes.append((status, changed, available if owned else outputs, frozenset() if owned else child_work, child_path))
            for status, changed, outputs, established, previous_path in outcomes:
                target = routes.get((identifier, status))
                if target is not None:
                    pending.append((target, changed, outputs, established, previous_path + (scope['id'] + '/' + identifier + ':' + status,)))
                elif require_completion:
                    issues.append('graph_outcome_edge_missing:' + identifier + ':' + status)
        return ends
    final = visit(data, dict(initial_facts or {}), set(initial_bindings))
    successful = [state for status, state, _, _, _ in final if status == 'success']
    if require_completion and not successful:
        issues.append('graph_no_possible_completion')
    for state in successful:
        if require_completion:
            if state.get('return_for_task1'):
                issues.append('observation_return_without_task1')
            if 'pending_scene' in state:
                issues.append('collision_scene_not_consumed:' + state['pending_scene'][0])
            issues.extend('effect_missing_verification:' + key.split(':', 1)[1]
                          for key in state if key.startswith('pending_effect:'))
            for fact in ('observation_pose_ready', 'task_verified'):
                if state.get(fact) is not True:
                    issues.append('completion_fact_not_established:' + fact)
    if single_transfer:
        for scope in (data, *data['subgraphs']):
            for node in scope['nodes']:
                if (node.get('skill') == 'observe_scene'
                        and node['arguments'].get('capture_mode', 'reuse_current') != 'reuse_current'):
                    issues.append('single_transfer_forbids_recapture:' + node['id'])
    if issues:
        raise GraphValidationError(issues, counterexamples.values())
