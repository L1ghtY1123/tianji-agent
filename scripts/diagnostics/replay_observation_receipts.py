"""Replay archived single- and dual-arm observation receipts without a robot connection."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

from tianji_agent.planning.observation_motion import observation_poses, observation_view
from tianji_agent.robot.errors import BaseFeedbackError


def replay(event_path):
    event = json.loads(event_path.read_text())
    settings = json.loads((event_path.parents[1] / 'config.json').read_text())['planning_settings']
    goals = observation_poses(settings)
    if event['skill'] != 'move_to_observe' or event['stage'] not in ('observe_pose_A', 'observe_pose_B', 'observe_pose_AB'):
        raise ValueError(f'Expected a completed observation-motion stage in {event_path}')
    moving = list(event['stage'].removeprefix('observe_pose_'))
    outcome = event['result']
    receipt = outcome['execution'] if len(moving) == 1 else outcome
    movement = {'moving_arms': moving, 'movements': outcome, 'already_at_observation_pose': False}

    # The later idle read belongs to the controller, outside the archived motor stage.
    # Reproduce it as a fixture, using recorded post-motion joints when available.
    feedback = {'session_id': receipt['expected_session_id'], 'generation': receipt['generation'],
                'active_commands': [], 'time': 1.0,
                'arms': outcome.get('feedback', {}).get('arms', {a: {'joints_rad': q} for a, q in goals.items()})}
    view = observation_view(feedback, 1, movement=movement, goals=goals)
    if view['execution_id'] != receipt['execution_id'] or view['moving_arms'] != moving:
        raise AssertionError('Valid archived Base receipt lost its execution or arm identity')

    def require_rejection(sample, motion, expected):
        try:
            observation_view(sample, 1, movement=motion, goals=goals)
        except BaseFeedbackError as error:
            if str(error) == expected:
                return
            raise
        raise AssertionError(f'Invalid evidence accepted, expected {expected}')

    for key, bad in (('ok', False), ('state', 'failed'), ('physical_completion_confirmed', False),
                     ('target_reached', False), ('dispatch_uncertain', True), ('execution_id', ''),
                     ('expected_session_id', 'stale-session'), ('arms', []), ('generation', receipt['generation'] + 1)):
        altered = deepcopy(outcome)
        (altered['execution'] if len(moving) == 1 else altered)[key] = bad
        require_rejection(feedback, {**movement, 'movements': altered}, 'observation_return_execution_unconfirmed')
    require_rejection({**feedback, 'active_commands': ['base_motion_active']}, movement,
                      'observation_view_requires_idle_base_feedback')
    for arm in ('A', 'B'):
        drift = deepcopy(feedback)
        drift['arms'][arm]['joints_rad'][0] = goals[arm][0] + math.radians(3.1)
        require_rejection(drift, movement, 'observation_return_pose_unconfirmed')
    print(f"{event_path}: {''.join(moving)} accepted, invalid receipts and feedback rejected")
    return len(moving)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', nargs='+', type=Path, help='motor-stage result files under an experiment’s artifacts/')
    args = parser.parse_args()
    if {replay(path) for path in args.events} != {1, 2}:
        parser.error('Supply at least one completed single-arm and one dual-arm stage')
