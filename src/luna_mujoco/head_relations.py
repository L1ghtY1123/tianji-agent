"""Directional language in the head RGBD image. World coordinates remain metric planning inputs."""
import numpy as np

from .association_depth import MINIMUM_DEPTH_FRACTION, MINIMUM_DEPTH_POINTS
from .association_geometry import DEPTH_TOLERANCE_M

# x and y are normalized image coordinates; z is optical depth in metres.
DIRECTIONS = (('left_of', 'right_of'), ('above', 'below'), ('in_front_of', 'behind'))
DIRECTION_AXES = {name: (axis, sign) for axis, pair in enumerate(DIRECTIONS)
                  for name, sign in zip(pair, (-1, 1))}


def head_position_text(bounds):
    if bounds is None:
        return ''
    x, y = np.mean(np.asarray([bounds[0][:2], bounds[1][:2]], float), axis=0)
    side = '左半幅' if x < .5 else ('右半幅' if x > .5 else '中线')
    return f'头图中心 x={x:.0%}, y={y:.0%}（{side}）'


def head_bounds(view, mask):
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        return None
    h, w = mask.shape
    rows, cols = np.nonzero(mask)
    lower = [float(cols.min() / w), float(rows.min() / h), None]
    upper = [float((cols.max() + 1) / w), float((rows.max() + 1) / h), None]
    if view.get('depth_m') is not None:
        depth = np.asarray(view['depth_m'])
        valid = mask & np.isfinite(depth) & (depth > 0)
        if 'valid_depth' in view:
            valid &= np.asarray(view['valid_depth'], dtype=bool)
        if 'robot_mask' in view:
            valid &= ~np.asarray(view['robot_mask'], dtype=bool)
        count = np.count_nonzero(valid)
        if count >= MINIMUM_DEPTH_POINTS and count >= MINIMUM_DEPTH_FRACTION * len(rows):
            lower[2], upper[2] = np.quantile(depth[valid], [.02, .98]).tolist()
    return [lower, upper]


def head_bounds_from_world(view, bounds):
    """Express eight measured world-bound corners in the head direction frame."""
    from itertools import product

    corners = np.asarray(list(product(*np.asarray(bounds, dtype=float).T)))
    pose = np.asarray(view['T_world_camera'])
    local = (corners - pose[:3, 3]) @ pose[:3, :3]
    if np.any(local[:, 2] <= 0):
        return None
    k = view['intrinsics']
    uv = (local[:, :2] / local[:, 2:3] * [k['fx'], k['fy']] + [k['cx'], k['cy']]) / [k['width'], k['height']]
    coordinates = np.column_stack((uv, local[:, 2]))
    return [coordinates.min(axis=0).tolist(), coordinates.max(axis=0).tolist()]


def axis_order(subject, reference, axis):
    a, b = subject.get('head_bounds'), reference.get('head_bounds')
    if a is None or b is None or any(row[axis] is None for row in (*a, *b)):
        return None
    margin = DEPTH_TOLERANCE_M if axis == 2 else 0.
    if a[1][axis] + margin < b[0][axis]:
        return -1
    if a[0][axis] > b[1][axis] + margin:
        return 1
    return None


def measured_relations(subject, others):
    relations = {}
    for identifier, other in others.items():
        labels = []
        for axis, names in enumerate(DIRECTIONS):
            order = axis_order(subject, other, axis)
            if order is not None:
                labels.append(names[0] if order < 0 else names[1])
        if labels:
            relations[identifier] = labels
    return relations
