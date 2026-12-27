"""Read completed experiment archives and compare their evidence with the installed Agent.

Run inside the Agent environment. No model, device, planner or simulator is constructed.
An old run may have a valid recorded route but insufficient evidence for today's contracts.
"""
import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from tianji_agent.memory.contracts import GeometryMeasurement
from tianji_agent.workcell.unpack import valid_product_creation
from tianji_agent.memory.measurements import CollisionMeasurementRequired, GeometryState, collision_models
from tianji_agent.perception.instances.bindings import bound_identity_coverage_source
from tianji_agent.orchestration.visual_contracts import check_request
from tianji_agent.perception.errors import VisualDecisionError
from tianji_agent.robot.transfer_receipts import valid_delivery_receipt
from tianji_agent.runtime.memory import measured_scene_entities
from tianji_agent.runtime.scene_publication import EMPTY_HAND_KINDS
from tianji_agent.runtime.task_ledger import PolicyTaskProgress
from tianji_agent.task_graph.registry import Registry


def read(run, relative):
    path = (run / relative).resolve()
    if not path.is_relative_to(run):
        raise ValueError('artifact_outside_experiment')
    return json.loads(path.read_text(encoding='utf-8'))


def payload(run, event):
    return read(run, event['artifact']) if event.get('artifact') else event['data']


def recorded_edges(program):
    return {(scope['id'], edge['id']): edge
            for scope in [program, *program['subgraphs']] for edge in scope['edges']}


def database_history(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        rows = db.execute('SELECT revision,entity_id,state_json FROM object_changes ORDER BY revision')
        return [(rev, str(key), json.loads(raw)) for rev, key, raw in rows]


def scene_inputs(decision, states, geometry, frames, identities, surveys):
    """Read original timestamps from each measurement's exposure, never from a later scene."""
    frame = decision['observation_id']
    generation = decision['generation']
    if decision.get('input_source') == 'synchronized_rgbd':
        proof = surveys.get(frame, {})
        if (decision.get('bind_target') is not False or proof.get('generation') != generation
                or proof.get('camera_ids') != ['1', '2', '3'] or proof.get('depth_camera_id') != '3'
                or not proof.get('capture_hash') or proof['capture_hash'] != decision.get('request_hash')
                or set(frames.get(frame, {}).get('views', {})) != {'1', '2', '3'}):
            return 'unconfirmed_return_capture'
    else:
        identity = identities.get(frame)
        if not identity or not decision.get('request_hash'):
            return 'no_bound_request'
        if (not bound_identity_coverage_source({'observation_id': frame, 'generation': generation,
                                                'visual_identity': identity})
                or decision['request_hash'] != identity['evidence']['request_hash']):
            return 'unconfirmed_association'
    if decision.get('bind_target') is False:
        states = {key: row for key, row in states.items() if row['kind'] in EMPTY_HAND_KINDS}
    for key, (_, ref) in geometry.latest.items():
        if key not in states:
            continue
        origin = frames.get(ref['observation_id'])
        if not origin or ref['camera_id'] not in origin['views']:
            return 'missing_measurement_frame'
        view = origin['views'][ref['camera_id']]
        stamp = view.get('capture_time')
        if (stamp is None or view['frame_id'] != ref['observation_id']
                or view['robot_generation'] != ref['generation'] or ref.get('capture_time_s', stamp) != stamp):
            return 'measurement_source_mismatch'
        ref.setdefault('capture_time_s', stamp)
    try:
        models = collision_models(states, geometry, frame=frame, generation=generation)
    except CollisionMeasurementRequired as exc:
        return exc.code + '/' + ','.join(sorted(set(exc.details['reasons'].values())))
    except ValueError as exc:
        return str(exc).partition(':')[0]
    return 'with_retained' if any(not row['current'] for row in models['geometry_sources'].values()) else 'current'


def replay_geometry_snapshot(snapshot, counts, findings, eid):
    """Replay stale display samples against the saved committed physical facts."""
    progress = snapshot.get('task_progress', {})
    entities = snapshot.get('temporal_memory', {}).get('entities', {})
    stale_records = [item for item in progress.get('objects', ()) if item.get('position') is not None
                     and (entity := entities.get(item['id'])) and entity.get('transport_status')
                     and not entity.get('geometry_reference')]
    if stale_records:
        ledger = PolicyTaskProgress(progress['instruction'], progress['scope'])
        ledger.register_entities(entities, progress['membership'])
        for record in stale_records:
            counts['ledger_stale_position'] += 1
            key = record['id']
            frame = record['last_seen_observation_id']
            ledger.observe({key}, frame, searched_ids={key})
            row = ledger.records[key]
            if (row['last_seen_observation_id'] == frame and 'position' not in row
                    and 'last_observed_position' not in row):
                counts['ledger_position_withheld'] += 1
            else:
                findings.append([eid, 'duplicate_ledger_position'])
    measurements = {}
    for key, entity in entities.items():
        row = progress.get('scene_entities', {}).get(key, {})
        if (entity.get('geometry_reference') or entity.get('kind') in {'table', 'marker'}
                or not entity.get('transport_status') or row.get('position') is None
                or row.get('geometry_status') != 'measured'):
            continue
        counts['stale_position_presented'] += 1
        measurements[key] = GeometryMeasurement(observation_id=row['observation_id'],
            geometry_status='measured', position=tuple(row['position']))
    if measurements:
        updated = measured_scene_entities(entities, measurements, progress['scene_objects_observation_id'])
        for key in measurements:
            if updated[key]['geometry_status'] == 'missing' and 'position' not in updated[key]:
                counts['stale_position_withheld'] += 1
            else:
                findings.append([eid, 'stale_position_republished'])


def review(run, state_dir, contracts):
    manifest = read(run, 'manifest.json')
    result = read(run, 'result.json')
    identifier = manifest['id']
    if manifest.get('finalized') is not True:
        raise ValueError('experiment_not_finalized')
    if result['run_id'] != identifier or not identifier.isalnum():
        raise ValueError('experiment_identity_mismatch')
    history = database_history(state_dir / identifier / 'object-memory.sqlite3')
    states, revisions, geometry = {}, 0, GeometryState()
    frames, identities, releases, surveys = {}, {}, {}, {}
    final_rows = {key: row for _, key, row in history}
    deliveries = {receipt['release_feedback_id']: receipt for _, _, row in history
                 for receipt in (row.get('container_entry'), row.get('surface_release'))
                 if receipt and receipt.get('placement_observation') and receipt.get('release_feedback_id')}
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    for e in events:
        if e['kind'] == 'observation_recorded':
            frame = read(run, e['data']['observation_artifact'])['capture']
            frames[frame['observation_id']] = frame
    counts, reasons, findings = Counter(), Counter(), []
    for row in final_rows.values():
        if row.get('asset_id'):
            counts['asset/' + row['asset_id'] + '/' + str(row.get('asset_source'))] += 1
    if any(index != revision for index, (revision, _, _) in enumerate(history, 1)):
        raise ValueError('non_contiguous_memory_history')
    edges, entered, starts = {}, {}, {}
    for event in events:
        kind, name, info = event['kind'], event['title'], event['data']
        eid, invocation = event['id'], event.get('invocation_id')
        if kind == 'skill_program':
            program = payload(run, event)
            edges = recorded_edges(program)
            counts['graphs'] += 1
        elif kind == 'policy_node':
            entered[info['subgraph_id'], info['node_id']] = info['status']
        elif kind == 'policy_edge':
            edge = edges.get((info['subgraph_id'], info['edge_id']))
            if (not edge or any(edge[k] != info[k] for k in ('source', 'target', 'on', 'max_traversals'))
                    or entered.get((info['subgraph_id'], info['source'])) != info['on']
                    or not 1 <= info['traversal'] <= edge['max_traversals']):
                findings.append([eid, 'edge_mismatch'])
            counts['edges'] += 1
        elif kind == 'skill_start':
            if invocation in starts:
                findings.append([eid, 'overlapping_skill_call'])
            starts[invocation] = name
            counts['skills_started'] += 1
            if name in contracts and 'preconditions' in info:
                if set(contracts[name].preconditions) <= set(info['preconditions']):
                    counts['skill_preconditions_recorded'] += 1
                    if all(info['preconditions'][key] is True for key in contracts[name].preconditions):
                        counts['skill_preconditions_true'] += 1
                else:
                    reasons['preconditions/' + name] += 1
        elif kind in ('skill_error', 'task_failure') and 'failure_report' in info:
            counts['task_failures'] += 1
            if kind == 'skill_error':
                counts['task_report_tagged_as_skill'] += 1
        elif kind in ('skill_error', 'skill_complete') and starts.get(invocation) == name:
            del starts[invocation]
            if kind == 'skill_error':
                counts['skill_errors'] += 1
                continue
            counts['skills_completed'] += 1
            if info.get('status') not in {'success', 'empty'}:
                continue
            contract = contracts.get(name)
            effects = info.get('expected_effects')
            if not contract or not isinstance(effects, dict):
                counts['effect_unavailable'] += 1
            elif (effects.keys() == set(contract.expected_effects)
                  and all(value is True for k, value in effects.items() if k not in contract.verify_by)):
                counts['effect_matches'] += 1
            else:
                reasons['effect/' + name] += 1
            if name == 'verify_release':
                receipt = payload(run, event)['result']
                if receipt.get('feedback_id'):
                    releases[receipt['feedback_id']] = event.get('target_id')
            if name == 'verify_placement':
                proof = payload(run, event)['result'].get('placement_observation') or {}
                if not proof.get('release_feedback_id') or not proof.get('retreat_feedback_time'):
                    counts['placement_no_retreat_proof'] += 1
                    continue
                target = proof['target_id']
                receipt = deliveries.get(proof['release_feedback_id'])
                frame = frames.get(proof['observation_id'])
                if (releases.get(proof['release_feedback_id']) == target and receipt
                        and valid_delivery_receipt(receipt, target, proof['destination_id'], proof['release_feedback_id'])
                        and receipt['placement_observation']['request_hash'] == proof['request_hash']
                        and frame and frame['session_id'] == proof['session_id']
                        and set(frame['views']) == {'1', '2', '3'}
                        and all(v['capture_time'] > proof['retreat_feedback_time'] for v in frame['views'].values())):
                    counts['placements_bound'] += 1
                else:
                    findings.append([eid, 'placement_evidence_mismatch'])
            if name == 'verify_unpack':
                result_ids = payload(run, event)['result']
                source, product = result_ids['input_entity_id'], result_ids['product_id']
                output = final_rows[product]
                proof = output['creation_evidence']
                if (final_rows[source]['status'] == 'consumed' and final_rows[source]['output_entity_id'] == product
                        and output['input_entity_id'] == source and proof['process_id'] == result_ids['process_id']):
                    counts['product_lineage'] += 1
                    if not valid_product_creation(proof, source, result_ids['process_id']):
                        reasons['product_evidence/' + str(proof.get('verdict'))] += 1
                    else:
                        counts['product_evidence'] += 1
                else:
                    findings.append([eid, 'unpack_lineage_mismatch'])
        elif kind in ('skill_complete', 'skill_error'):
            findings.append([eid, 'unmatched_skill_end'])
        elif kind == 'objects_snapshot':
            replay_geometry_snapshot(payload(run, event), counts, findings, eid)
        elif kind == 'vision_model_call':
            counts['model_calls'] += 1
            counts['purpose/' + info['purpose']] += 1
            frame = frames.get(info.get('observation_id'), {})
            if not info.get('artifact') or not info.get('model_call'):
                counts['request_unavailable'] += 1
                continue
            artifact = read(run, info['artifact'])
            if any(artifact.get(k) != info.get(k) for k in ('request_hash', 'purpose', 'observation_id', 'endpoint')):
                findings.append([eid, 'model_call_mismatch'])
                continue
            call = artifact['model_call']
            recorded = call.get('expected_effects') or {}
            if set(recorded) != set(call['needs']):
                counts['model_effect_keys_differ'] += 1
            elif all(value is True for value in recorded.values()):
                counts['model_all_questions_resolved'] += 1
            else:
                counts['model_partial_or_inapplicable'] += 1
            try:
                check_request(artifact['endpoint'], artifact['request'], frame, info['purpose'], call)
            except VisualDecisionError as exc:
                unmet = [k for k, ok in exc.evidence.get('preconditions', {}).items() if not ok]
                reasons['request/' + info['purpose'] + '/' + (','.join(unmet) or str(exc))] += 1
            else:
                counts['request_matches'] += 1
        elif kind == 'visual_identity':
            identity = payload(run, event)
            identities[identity['evidence']['observation_id']] = identity
        elif kind == 'return_geometry_scope' and info.get('source') == 'synchronized_rgbd':
            surveys[info['observation_id']] = payload(run, event)
        elif kind == 'collision_scene_decision':
            decision = payload(run, event)
            if decision['operation'] != 'global':
                counts['scene_' + decision['operation']] += 1
                continue
            version = decision['database_revision']
            if not revisions <= version <= len(history):
                findings.append([eid, 'database_revision_invalid'])
                continue
            changes = []
            for revision, key, row in history[revisions:version]:
                changes.append({'revision': revision, 'entity_id': key, 'state': row, 'previous': states.get(key)})
                states[key] = row
            geometry.apply(changes)
            revisions = version
            status = scene_inputs(decision, states, geometry, frames, identities, surveys)
            counts['map_' + status] += 1
            if status not in ('current', 'with_retained', 'no_bound_request'):
                reasons['map/' + status] += 1
        elif kind == 'collision_scene_archived' and info.get('snapshot_artifact'):
            snapshot = read(run, info['snapshot_artifact'])
            if any(snapshot.get(k) != info.get(k) for k in ('scene_token', 'observation_id')):
                findings.append([eid, 'scene_snapshot_mismatch'])
            workspace = snapshot.get('mapping_diagnostics', {}).get('workspace_mapping', {})
            counts['historical_cells_' + str(workspace.get('historical_cells_retained'))] += 1
    if starts:
        findings.append([list(starts), 'unfinished_call'])
    if result['status'] == 'succeeded':
        terminal = next((e['data'] for e in reversed(events) if e['kind'] == 'policy_node'), {})
        success_nodes = {n['id'] for n in program['nodes'] if n['type'] == 'end' and n.get('status') == 'success'}
        if (terminal.get('status') != 'success' or terminal.get('subgraph_id') != program['id']
                or terminal.get('node_id') not in success_nodes):
            findings.append(['end', 'successful_run_without_successful_end'])
    return {'run': identifier, 'directory': run.name, 'mode': manifest['runtime_mode'], 'status': result['status'],
            'counts': counts, 'differences': reasons, 'findings': findings}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('runs', type=Path, nargs='*', help='Completed experiment directories, default all with results')
    options = parser.parse_args()
    directories = options.runs or sorted(
        p.parent for p in (options.data / 'experiments').glob('*/*/result.json')
        if read(p.parent.resolve(), 'manifest.json').get('finalized') is True)
    registry = Registry()
    for directory in directories:
        print(json.dumps(review(directory.resolve(), options.data / 'state/instances', registry.contracts),
                         ensure_ascii=False), flush=True)
