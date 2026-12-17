"""CCS M6 V4.0 arm limits. Inputs use radians and seconds, diagnostics use degrees."""
from functools import lru_cache
import math
import xml.etree.ElementTree as ET

import numpy as np

from ..paths import PROJECT_ROOT


# Marvin SDK ccs_m6_40.MvKDCfg, model 1017. A and B have identical PNVA and BD rows.
SDK_BOUNDS_DEG = ((-170, 170), (-120, 120), (-170, 170), (-145, 60),
                  (-170, 170), (-60, 60), (-90, 90))
SDK_VELOCITY_DEG_S = 180.
SDK_ACCELERATION_DEG_S2 = (450., 450., 900., 900., 900., 900., 900.)


def wrist_bound_deg(j6_deg):
    """All four BD quadrants reduce to this symmetric J7 envelope on this profile."""
    return 110.5 - 1.025 * np.abs(j6_deg)


@lru_cache(maxsize=1)
def arm_limits():
    model = ET.parse(PROJECT_ROOT / 'assets/marvin_urdf/marvin_with_grippers.urdf')
    limits = {}
    for arm, suffix in (('A', 'L'), ('B', 'R')):
        rows = []
        for index, (lo, hi) in enumerate(SDK_BOUNDS_DEG, 1):
            name = f'Joint{index}_{suffix}'
            entry = model.find(f"joint[@name='{name}']/limit")
            if entry is None:
                raise ValueError('joint_limit_missing:' + name)
            low, high, velocity = (float(entry.attrib[k]) for k in ('lower', 'upper', 'velocity'))
            if not all(math.isfinite(x) for x in (low, high, velocity)) or velocity <= 0:
                raise ValueError('joint_limit_invalid:' + name)
            low, high = max(low, math.radians(lo)), min(high, math.radians(hi))
            if low >= high:
                raise ValueError('joint_limit_intersection_empty:' + name)
            rows.append((low, high, min(velocity, math.radians(SDK_VELOCITY_DEG_S))))
        limits[arm] = tuple(rows)
    return limits


def first_violation(arm, positions_rad, *, times_s=None):
    """Validate the actual command rows without clipping them or changing the path."""
    q = np.asarray(positions_rad, dtype=float)
    if arm not in ('A', 'B') or q.ndim != 2 or q.shape[1:] != (7,) or not len(q) or not np.isfinite(q).all():
        raise ValueError('joint_limits_require_finite_N_by_7_path')
    limits = np.asarray(arm_limits()[arm])
    lower, upper, speed = limits.T
    wrist = np.deg2rad(wrist_bound_deg(np.rad2deg(q[:, 5])))
    low = np.broadcast_to(lower, q.shape).copy()
    high = np.broadcast_to(upper, q.shape).copy()
    low[:, 6] = np.maximum(low[:, 6], -wrist)
    high[:, 6] = np.minimum(high[:, 6], wrist)
    invalid = np.argwhere((q < low) | (q > high))
    if len(invalid):
        i, j = map(int, invalid[0])
        kind = 'wrist_coupling' if j == 6 and lower[j] <= q[i, j] <= upper[j] else 'position'
        return {'arm': arm, 'kind': kind, 'joint': j + 1, 'first_invalid_index': i,
                'command_point_count': len(q), 'joint_positions_deg': np.rad2deg(q[i]).tolist(),
                'value_deg': math.degrees(q[i, j]), 'lower_deg': math.degrees(low[i, j]),
                'upper_deg': math.degrees(high[i, j])}
    if times_s is None or len(q) < 2:
        return None
    times = np.asarray(times_s, dtype=float)
    if times.shape != (len(q),) or not np.isfinite(times).all():
        raise ValueError("joint_limits_require_finite_timestamps")
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError('joint_limits_require_increasing_times')
    velocity = np.diff(q, axis=0) / dt[:, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1])[:, None] * .5)
    for order, (kind, values, cap) in enumerate((
            ('velocity', velocity, speed),
            ('acceleration', acceleration, np.deg2rad(SDK_ACCELERATION_DEG_S2))), 1):
        failed = np.argwhere(np.abs(values) > cap + 1e-9)
        if len(failed):
            i, j = map(int, failed[0])
            return {'arm': arm, 'kind': kind, 'joint': j + 1, 'first_invalid_index': i + order,
                    'command_point_count': len(q), 'value': math.degrees(values[i, j]),
                    'limit': math.degrees(cap[j]), 'unit': 'deg/s' if order == 1 else 'deg/s^2'}
    return None
