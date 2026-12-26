"""Execute explicit edges and objects-owned scopes, without changing the declared topology."""
from copy import deepcopy

from ..task_graph.decisions import GraphDecisionRequest, GraphDecisionResult
from ..task_graph.graph import Graph
from ..task_graph.registry import replaced_bindings
from ..task_graph.subgraph_library import contract_entry
from ..planning.timing import measured, timed_stage
from ..task_graph.outcomes import GraphSkillResult
from .diagnostics import result_details
from .execution_state import ExecutionState, PolicyStopped, UnhandledSkillResult, result_status


class NativeGraphExecutor(ExecutionState):
    def __init__(self, *args, scope_checks, contracts, **kwargs):
        super().__init__(*args, **kwargs)
        self.scope_checks = scope_checks
        self.contracts = contracts
        self.pending_effects = {}
        self.graph = None
        self.nonrepeatable_invocations = set()
        self.call_path = []
        self.active_task_template = None

    @measured('graph_trace_publish')
    def event(self, kind, title, data):
        if self.emit is not None:
            self.emit(kind, title, {'graph_id': self.graph['id'], **deepcopy(data)})

    async def run(self, graph):
        self.graph = Graph.model_validate(graph.model_dump() if hasattr(graph, 'model_dump') else graph).model_dump()
        result = await self._scope(self.graph)
        if result_status(result) != 'success':
            raise PolicyStopped(result.get('reason', 'graph_end_failure'), result)
        return deepcopy(self.results)

    def next_consumer(self):
        """Inspect the success continuation. Never run a skill, decide a branch or spend an edge."""
        for scope, origin, counts in reversed(self.call_path):
            edge = next((e for e in scope['edges'] if e['source'] == origin and e['on'] == 'success'), None)
            if not edge or counts.get(edge['id'], 0) >= edge['max_traversals']:
                return None
            node = next(n for n in scope['nodes'] if n['id'] == edge['target'])
            if node['type'] == 'end' and node['status'] == 'success':
                continue
            owner = None
            while node['type'] == 'subgraph':
                child = next(s for s in self.graph['subgraphs'] if s['id'] == node['subgraph_id'])
                if child['input_id']:
                    owner = self.entity_refs.get(child['input_id'], child['input_id'])
                node = contract_entry(child)
            return {**node, 'owner_id': owner}
        return None

    async def _scope(self, scope):
        requirements = self.scope_checks(scope, 'requires')
        if not all(requirements.values()):
            return {'status': 'failure', 'success': False, 'reason': 'subgraph_precondition_unmet',
                    'details': {'scope_id': scope['id'], 'preconditions': requirements}}
        identifier = scope['entry']
        traversals = {}
        effect_sources = {}
        while True:
            if self.check_cancelled is not None:
                self.check_cancelled()
            self.steps += 1
            if self.steps > self.step_limit:
                raise ValueError('policy_execution_budget_exceeded')
            node = next(node for node in scope['nodes'] if node['id'] == identifier)
            self.event('policy_node_started', '开始执行节点', {'subgraph_id': scope['id'], 'node_id': identifier,
                'input_id': scope.get('input_id'), 'root_node_id': self.call_path[0][1] if self.call_path else identifier,
                'template_id': scope.get('template_id')})
            kind = node['type']
            if kind == 'skill':
                # Distinct authored calls may reuse a physical operation. A loop
                # back through the same call path must not replay that operation.
                invocation = (self.bindings.get('$current', self.bindings.get('$selected', self.bindings.get('$target'))),
                              tuple(origin for _, origin, _ in self.call_path), identifier)
                if invocation in self.nonrepeatable_invocations:
                    raise ValueError('completed_action_replay_refused:' + identifier)
                arguments = self.bind(node['arguments'])
                contract = self.contracts[node['skill']]
                if not contract.repeatable:
                    self.nonrepeatable_invocations.add(invocation)
                outputs = self.result_bindings.get(node['skill'], {})
                for name in replaced_bindings(outputs, self.output_names):
                    self.bindings.pop(name, None)
                self.call_path.append((scope, identifier, traversals))
                try:
                    outcome = await self.invoke(node['skill'], arguments)
                finally:
                    self.call_path.pop()
                if not isinstance(outcome, GraphSkillResult):
                    raise TypeError('typed_graph_skill_result_required')
                result = outcome.payload()
                status = outcome.status
                if status in {'success', 'empty'} and not outcome.confirmed_for(contract):
                    status = 'unknown'
                    result = {'status': status, 'success': False, 'reason': 'node_effect_unconfirmed'}
                if status in {'success', 'empty'}:
                    for effect in result['completion']['effects']:
                        if node['skill'] in self.pending_effects.get(effect, ()):
                            del self.pending_effects[effect]
                        effect_sources[effect] = identifier
                    for effect, verifiers in contract.verify_by.items():
                        if effect in self.pending_effects:
                            raise ValueError('unverified_effect_repeated:' + effect)
                        self.pending_effects[effect] = verifiers
                        effect_sources[effect] = identifier
                if status == 'success':
                    for name, field in outputs.items():
                        if result.get(field) is None:
                            raise ValueError('declared_result_binding_missing:' + identifier + ':' + field)
                        self.bindings[name] = deepcopy(result[field])
            elif kind == 'subgraph':
                child = next(child for child in self.graph['subgraphs'] if child['id'] == node['subgraph_id'])
                self.call_path.append((scope, identifier, traversals))
                try:
                    result = await self._subgraph(child)
                finally:
                    self.call_path.pop()
                status = result_status(result)
                if status == 'success':
                    effect_sources.update(result['completion'].get('effect_sources', {}))
            elif kind == 'router':
                if self.judge is None:
                    raise ValueError('policy_judge_missing')
                choices = tuple(node.get('choices') or ())
                branches = []
                if choices:
                    branches = [{'outcome': edge['on'], 'target': next(item for item in scope['nodes']
                                if item['id'] == edge['target']), 'remaining_traversals': max(0,
                                edge['max_traversals'] - traversals.get(edge['id'], 0))}
                                for edge in scope['edges'] if edge['source'] == identifier]
                request = GraphDecisionRequest(condition=node['condition'], rule=node.get('rule', 'visual'), bindings=deepcopy(self.bindings),
                    choices=choices, branches=deepcopy(branches), last_result=deepcopy(self.last_result))
                judgment = await self.judge(request)
                if not isinstance(judgment, GraphDecisionResult):
                    raise TypeError('typed_graph_decision_result_required')
                verdict = judgment.payload()
                if choices:
                    if verdict.get('status') not in {'proposed', 'unknown'}:
                        raise ValueError('invalid_policy_judgment:' + identifier)
                    status = verdict.get('value') if verdict['status'] == 'proposed' else 'unknown'
                    if status not in choices:
                        raise ValueError('undeclared_router_choice:' + identifier)
                else:
                    if verdict.get('status') not in {'yes', 'no', 'unknown'}:
                        raise ValueError('invalid_policy_judgment:' + identifier)
                    status = verdict['status']
                if node.get('rule') == 'observation_pose' and status == 'yes':
                    effect_sources['observation_pose'] = identifier
                result = {**deepcopy(verdict), 'success': status != 'unknown'}
            else:
                result = {'status': node['status'], 'success': node['status'] == 'success', 'reason': node['reason']}
                status = node['status']
                if status == 'success':
                    checks = self.scope_checks(scope, 'success', effect_sources, self.pending_effects)
                    if scope is self.graph:
                        checks['all_effects_verified'] = not self.pending_effects
                    if scope is not self.graph:
                        checks['path_completed'] = bool(traversals)
                    if scope.get('input_id') is not None:
                        checks['target_verified'] = await self.after_target(self.bind(scope['input_id']))
                    result['completion'] = {'end_node': identifier, 'preconditions': requirements, 'checks': checks,
                        'effect_sources': effect_sources,
                        'verify_by': {k: v for k, v in self.pending_effects.items() if k in effect_sources}}
                    if not all(checks.values()):
                        status = 'unknown'
                        result.update(status=status, success=False, reason='scope_completion_unconfirmed',
                                      details={'scope_id': scope['id'], 'checks': checks})
            self.results[identifier] = deepcopy(result)
            self.last_result = deepcopy(result)
            outcome = {}
            if status in {'failure', 'unknown'}:
                outcome = {'producer': 'skill:' + node['skill'] if kind == 'skill' else
                    'graph_condition' if kind == 'router' else 'subgraph_return' if kind == 'subgraph' else
                    'scope_completion_check' if status != node['status'] else 'responses_declared_end',
                    'reason': result.get('reason'), 'failure_source': result.get('failure_source') or 'task',
                    'details': result_details(result)}
                if result.get('required_evidence'):
                    outcome['required_evidence'] = result['required_evidence']
            event = {'subgraph_id': scope['id'], 'node_id': identifier,
                     'input_id': scope.get('input_id'), 'status': status, 'reason': result.get('reason')}
            if outcome:
                event['outcome_evidence'] = outcome
            if kind == 'router':
                event['judgment'] = deepcopy(result)
            if result.get('completion'):
                event['completion'] = result['completion']
            if status in {'failure', 'unknown'}:
                self.event('policy_node', '节点未通过', event)
                failed = {**result, 'node_id': identifier}
                if kind == 'skill':
                    if result.get('skill') and result['skill'] != node['skill']:
                        failed.update(interrupted_skill=node['skill'], interrupted_arguments=arguments)
                    failed.setdefault('skill', node['skill'])
                    failed.setdefault('arguments', arguments)
                raise PolicyStopped(result.get('reason') or status, failed)
            if kind == 'end':
                self.event('policy_node', '完成出口检查', event)
                return result
            with timed_stage('graph_edge_selection'):
                selected = next((edge for edge in scope['edges']
                             if edge['source'] == identifier and edge['on'] == status), None)
            if selected is None:
                self.event('policy_node', '节点缺少有效出口', {**event, 'status': 'failure', 'reason': 'unhandled_skill_result'})
                raise UnhandledSkillResult(identifier, result)
            count = traversals.get(selected['id'], 0)
            if count >= selected['max_traversals']:
                failure = {'status': 'failure', 'success': False,
                    'reason': 'graph_edge_budget_exhausted', 'error_code': 'graph_edge_budget_exhausted',
                    'target_id': self.bindings.get('$target'),
                    'details': {'scope_id': scope['id'], 'edge_id': selected['id'],
                                'traversals': count, 'max_traversals': selected['max_traversals']}}
                self.event('policy_node', '分支次数已耗尽', {**event, 'status': 'failure', 'reason': failure['reason']})
                self.event('policy_scope_exhausted', '任务图边的执行次数已耗尽', failure)
                raise PolicyStopped(failure['reason'], failure)
            traversals[selected['id']] = count + 1
            if kind == 'router':
                event['completion'] = {'decision': status, 'next_node': selected['target']}
            self.event('policy_node', '节点完成', {**event, 'edge_id': selected['id']})
            self.event('policy_edge', '进入下一步', {'subgraph_id': scope['id'], 'edge_id': selected['id'],
                'source': identifier, 'target': selected['target'], 'on': selected['on'],
                'traversal': traversals[selected['id']], 'max_traversals': selected['max_traversals']})
            identifier = selected['target']

    async def _subgraph(self, scope):
        if scope['task'] is None:
            return await self._scope(scope)
        task = self.bind_task(scope['task'])
        identifier = self.bind(scope['input_id'])
        targets = list(self.resolve_target_ids()) if self.resolve_target_ids else self.target_ids
        pending = self.is_target_pending is None or self.is_target_pending(identifier)
        if not pending:
            return {'status': 'success', 'success': True, 'skipped': True, 'input_id': identifier,
                    'completion': {'already_completed': identifier}}
        if identifier not in targets:
            return {'status': 'unknown', 'success': False, 'reason': 'subgraph_target_not_bound', 'input_id': identifier}
        outer_bindings = deepcopy(self.bindings)
        grounded_at_entry = bool(self.entity_refs)
        previous_template = self.active_task_template
        self.active_task_template = scope['task']
        self.bindings = {key: value for key, value in self.bindings.items() if key not in self.output_names}
        self.bindings.update({'$target': identifier, '$source': task['source_ref'],
            '$destination': task['destination_ref'], '$work_area': task.get('work_area_ref')})
        try:
            if self.object_task_context:
                await self.object_task_context(deepcopy(task))
            if self.before_target:
                await self.before_target(identifier, targets.index(identifier))
            self.event('object_task_started', '开始处理当前物体', {'subgraph_id': scope['id'], 'input_id': identifier, 'task_spec': task})
            result = await self._scope({**scope, 'input_id': identifier})
            if result_status(result) == 'success':
                self.event('object_task_completed', '当前物体处理完成', {'subgraph_id': scope['id'], 'input_id': identifier})
            return result
        finally:
            self.active_task_template = previous_template
            self.bindings = outer_bindings
            if self.entity_refs and not grounded_at_entry:
                for key in self.scope_variables:
                    value = self.bindings.get(key)
                    if isinstance(value, str) and value in self.entity_refs:
                        self.bindings[key] = self.bind(value)
            if self.object_task_context:
                await self.object_task_context(None)
