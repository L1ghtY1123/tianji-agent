"""Compare pickup bindings under permutations of confirmed placements. Reads completed runs only."""
import argparse
import json
import sqlite3
from contextlib import closing, contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from tianji_agent.memory.database import ObjectDatabase
from tianji_agent.orchestration.graph_authoring import expand_graph_routes, expand_transfer_root
from tianji_agent.orchestration.responses import BOOTSTRAP_FACTS, _validate_control_flow
from tianji_agent.orchestration.schema import InitialPlan
from tianji_agent.runtime.compiled_task import bind_compiled_task
from tianji_agent.runtime.controller import SKILL_ARGUMENTS
from tianji_agent.runtime.task_ledger import PolicyTaskProgress
from tianji_agent.task_graph.graph import TaskSpec
from tianji_agent.task_graph.registry import Registry
from tianji_agent.workcell.named_positions import validate_placement_language


class Archive(ObjectDatabase):
    """Use the production history decoder with an immutable archive and no database initialization."""

    def __init__(self, path):
        self.path = path

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn


class History:
    def __init__(self, events):
        self.placements = events

    def events(self, kinds):
        if kinds != ['placement_confirmed']:
            raise ValueError('unexpected_replay_read')
        return self.placements


def rejected(call):
    try:
        call()
    except ValueError as exc:
        return str(exc)
    return None


def compile_followup(run, ordinal, catalog):
    # Replay the archived parsed first phase with one authored follow-up. No model inference.
    entries = (run / 'model_calls/calls.jsonl').read_text().splitlines()
    call = next(row for row in map(json.loads, entries) if row['purpose'] == 'compile_task')
    proposal = json.loads((run / call['artifact']).read_bytes())['graph_proposal']
    task = proposal['task']
    who = '第一个' if ordinal == 1 else '最后一个'
    task['instruction'] += f'，再把{who}放进去的黑件放回桌面原位'
    task['then_transfers'] = [{
        'target': {'phase': 1, 'ordinal': ordinal},
        'source_ref': task['destination_ref'], 'destination_ref': task['source_ref'],
        'placement_position': '空间关系', 'placement_quote': '放回桌面原位',
        'placement_conditions': [{'relation': 'same_position', 'at': 'initial',
                                  'reference_ref': '$item', 'frame': 'base'}],
        'placement_pose_requests': [],
    }]
    facts = {**BOOTSTRAP_FACTS, 'observation_pose_ready': True}
    root = expand_transfer_root({'template': 'from_task'}, task, selectors=proposal['task_selectors'],
                                initial_facts=facts)
    proposal['graph'] = expand_graph_routes(root, catalog=catalog)
    plan = InitialPlan.model_validate(proposal)
    validate_placement_language(plan)
    _validate_control_flow(plan, catalog, facts)
    # Keep the operator words and the entire graph fixed, corrupt only the compiled ordinal.
    wrong = deepcopy(proposal)
    wrong['task']['then_transfers'][0]['target']['ordinal'] = -ordinal
    conflict = rejected(lambda: validate_placement_language(InitialPlan.model_validate(wrong)))
    return plan, sha256(plan.graph.model_dump_json().encode()).hexdigest(), conflict


def compare(run, data, plans):
    result = json.loads((run / 'result.json').read_bytes())
    run_id = result['run_id']
    archive = Archive(data / 'state/instances' / run_id / 'object-memory.sqlite3')
    entities = {item['id']: item for item in archive.entities()}
    events = archive.events(['placement_confirmed'])
    ledger = result['task_progress']
    ids = ledger['selected_input_ids']
    empty = result['completion_evidence']['judgments']['source_has_remaining_input']['status'] == 'no'
    if (result['status'] != 'succeeded' or result['task_spec']['scope'] != 'all' or not empty
            or len(ids) != 2 or [e['id'] for e in events] != ids or len(set(ids)) != 2):
        raise ValueError('requires_two_confirmed_deliveries_from_one_closed_batch')

    # The only intervention is swapping which complete event occupies each sequence position.
    # All RGBD, spatial observations, transfer proofs, declarations and initial object IDs are held fixed.
    swapped = [dict(e, sequence=slot['sequence']) for e, slot in zip(reversed(events), events)]
    rows = []
    for ordinal, (plan, graph_hash, conflict) in plans.items():
        # Only the symbolic task and graph are shared. Each episode supplies its own physical IDs.
        if not plan.task.instruction.startswith(result['instruction'] + '，'):
            raise ValueError('initial_instruction_mismatch')
        binding = bind_compiled_task(plan, {'identifiers': result['task_bindings']['entity_ref_bindings'],
                                           'entities': {}, 'unresolved_proposals': []}, {})
        spec = TaskSpec.model_validate(binding['task_spec'])
        if any(getattr(spec, k) != result['task_spec'][k] for k in ('source_ref', 'destination_ref')):
            raise ValueError('role_binding_mismatch')
        for treatment, history in (('recorded', events), ('swapped', swapped)):
            progress = PolicyTaskProgress(spec.instruction, 'collection')
            progress.configure_task(spec, ids)
            progress.records = {item['id']: item for item in deepcopy(ledger['objects'])}
            def bind(phase, source_empty, log=history):
                return progress.next_transfer(History(log), phase, source_empty, run_id=run_id, entities=entities)

            active = bind(2, empty)
            selected = active.task_spec.target_refs[0]
            other = next(i for i in ids if i != selected)
            expected_order = ids if treatment == 'recorded' else ids[::-1]
            index = 0 if ordinal == 1 else -1
            active.select({'id': selected})
            def check(identifier):
                active.check_transfer('execute_grasp', identifier, active.task_spec.destination_ref)

            rows.append({
                'graph_sha256': graph_hash, 'ordinal': ordinal, 'history': treatment,
                'expected': expected_order[index], 'fixed_id': ids[index],
                'event_list': history[index]['id'], 'bound_id': selected,
                'historical_position_id': active.task_spec.placement_conditions[0].reference_ref,
                'inverted_ordinal': conflict,
                'accepted_error': rejected(lambda: check(selected)),
                'wrong_id': rejected(lambda: check(other)),
                'premature': rejected(lambda: bind(2, False)),
                'out_of_order': rejected(lambda: bind(3, empty)),
                # The next pickup is requested before the second confirmation reaches the log.
                'missing_confirmation': rejected(lambda: bind(2, empty, history[:1])),
                'proof': active.phase_history[-1]['event'],
            })
    return {'run_id': run_id, 'source_order': ids, 'cases': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Archived directories, current symbolic plan first')
    parser.add_argument('--data', type=Path, default=Path('data'))
    options = parser.parse_args()
    registry = Registry()
    registry.argument_models.update(SKILL_ARGUMENTS)
    plans = {rank: compile_followup(options.runs[0], rank, registry.describe()) for rank in (1, -1)}
    print(json.dumps([compare(p, options.data, plans) for p in options.runs],
                     ensure_ascii=False, indent=2))
