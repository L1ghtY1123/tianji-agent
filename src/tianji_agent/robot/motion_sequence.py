"""Package consecutive cuRobo phases without changing their samples."""

import numpy as np


def build_sequence(phases, order):
    positions = []
    dt = phases[order[0]]['dt']
    for name in order:
        command = phases[name]
        path = command['positions_rad']
        if command['dt'] != dt or not np.isfinite(dt) or dt <= 0 or len(path) < 2:
            raise ValueError('invalid_sequence_phase:' + name)
        if positions and not np.allclose(positions[-1], path[0], atol=1e-6, rtol=0):
            raise ValueError('sequence_phase_discontinuity:' + name)
        positions.extend(path)
    return {'positions_rad': positions, 'dt': dt, 'duration_s': (len(positions) - 1) * dt}
