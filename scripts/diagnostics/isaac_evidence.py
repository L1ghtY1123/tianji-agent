"""Extract a paper trial's recorded decisions, without scoring physical success from model answers."""
import argparse
import hashlib
import json
from pathlib import Path


def extract(path):
    def read(name):
        return json.loads((path / name).read_bytes())

    def digest(name):
        with (path / name).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    def rows(name):
        with (path / name).open(encoding='utf-8') as stream:
            yield from (json.loads(line) for line in stream if line.strip())

    manifest, result = read('manifest.json'), read('result.json')
    if manifest['runtime_mode'] != 'simulation' or manifest['id'] != result['run_id']:
        raise ValueError('Expected a finalized simulation archive with matching run IDs.')
    metrics = result['metrics']
    timeline, proposals, flags = [], [], []
    for event in rows('events.jsonl'):
        kind, title, data = event['kind'], event['title'], event['data']
        row = dict(event_id=event['id'], t_s=event['t_s'], target_id=event.get('target_id'))
        if kind == 'placement_poses_ready':
            proposals.append(dict(row, count=data.get('generated_count'), wait_s=data.get('wait_s'),
                                  request_hash=data.get('request_hash')))
        if kind == 'algorithm_error':
            details = data.get('details') or {}
            flags.append(dict(row, algorithm=title, message=data.get('error'), phase=details.get('phase'),
                              first_invalid_index=details.get('first_invalid_index'),
                              first_world_collision=details.get('first_world_collision')))
        if kind == 'skill_complete' and title in ('verify_grasp', 'plan_place', 'verify_placement', 'bind_next_transfer'):
            skill = data['result']
            info = skill.get('selection_evidence') or {}
            timeline.append(dict(row, skill=title, status=data.get('status'), selected_id=skill.get('selected_id'),
                                 candidate_index=info.get('candidate_index')))
    calls = []
    for call in rows('model_calls/calls.jsonl'):
        detail = read(call['artifact'])
        body = detail.get('request') or {}
        usage = (detail.get('response') or {}).get('usage') or {}
        row = {key: call.get(key) for key in ('purpose', 'observation_id', 'elapsed_s', 'request_hash', 'error')}
        row.update(model=body.get('model'), input_tokens=usage.get('input_tokens'),
                   output_tokens=usage.get('output_tokens'))
        if call['purpose'] == 'propose_object_poses':
            state = json.loads(body['input'][1]['content'][0]['text'])
            row.update({k: state.get(k) for k in ('target_id', 'destination_id', 'current_pose', 'placement_goal')})
        calls.append(row)
    return dict(run_id=manifest['id'], instruction=manifest['instruction'], video=manifest['video_status'],
                recording_complete=manifest['recording_complete'], status=result['status'],
                error=result.get('error_code'), failed_skill=(result.get('failure_report') or {}).get('skill'),
                metrics={k: v for k, v in metrics.items() if k != 'runtime_stages'},
                rgbd=metrics['runtime_stages'].get('rgbd_acquisition'),
                phases=(result.get('task_progress') or {}).get('completed_phases', []),
                timeline=timeline, calls=calls, proposals=proposals, algorithm_errors=flags,
                sha256={name: digest(name)
                        for name in ('result.json', 'events.jsonl', 'model_calls/calls.jsonl')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(json.dumps(extract(parser.parse_args().archive), ensure_ascii=False, indent=2))
