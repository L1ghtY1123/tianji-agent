"""Join checked phase trajectories on one time axis with scheduled gripper commands."""
import math

import numpy as np


CONTROLLER_DT_S = .02


def controller_points(positions, dt):
    """Sample the joint-linear path on the 20 ms position controller clock."""
    rows = np.asarray(positions, dtype=float)
    if (rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all()
            or not math.isfinite(dt) or dt <= 0):
        raise ValueError('invalid_controller_path')
    if dt == CONTROLLER_DT_S or len(rows) == 1:
        return rows
    times = np.arange(len(rows)) * dt
    count = math.ceil(times[-1] / CONTROLLER_DT_S - 1e-9) + 1
    if count > 100001:
        raise ValueError('controller_path_too_large')
    ticks = np.minimum(np.arange(count) * CONTROLLER_DT_S, times[-1])
    ticks[-1] = times[-1]
    return np.column_stack([np.interp(ticks, times, column) for column in rows.T])


def build_sequence(phases, order, *, gripper_events, gripper_transition_s):
    positions, timestamps, events = [], [], []
    elapsed = 0.
    for phase in order:
        command = phases[phase]
        path = np.asarray(command['positions_rad'], dtype=float)
        dt = float(command['dt'])
        if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2
                or not np.isfinite(path).all() or not np.isfinite(dt) or dt <= 0):
            raise ValueError('invalid_sequence_phase:' + phase)
        if positions and not np.allclose(positions[-1], path[0], atol=1e-6, rtol=0):
            raise ValueError('sequence_phase_discontinuity:' + phase)
        start = 1 if positions else 0
        positions.extend(path[start:])
        timestamps.extend(elapsed + np.arange(start, len(path)) * dt)
        elapsed += (len(path) - 1) * dt
        if phase in gripper_events:
            event = {**gripper_events[phase], 'time_s': elapsed, 'phase': phase}
            events.append(event)
            # Base waits for measured completion at this waypoint before the next segment.
            if gripper_transition_s > 0:
                elapsed += gripper_transition_s
                positions.append(path[-1])
                timestamps.append(elapsed)
    return {'positions_rad': np.asarray(positions).tolist(),
            'times_s': np.asarray(timestamps).tolist(), 'events': events}
