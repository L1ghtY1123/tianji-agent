"""Shared calibrated projection, image bounds and depth tolerances in metres."""
import numpy as np


DEPTH_TOLERANCE_M = .015
CROSS_VIEW_TOLERANCE_M = .025  # Same-capture camera correspondence, in calibrated world metres.
TABLE_CONTACT_TOLERANCE_M = .025


def bounds_iou(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    overlap = np.maximum(0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]))
    intersection = float(np.prod(overlap))
    union = float(np.prod(a[1] - a[0]) + np.prod(b[1] - b[0]) - intersection)
    return intersection / union if union > 0 else None


def project_samples(points, view):
    height, width = view['depth_m'].shape
    transform = np.asarray(view['T_world_camera'])
    local = (np.asarray(points) - transform[:3, 3]) @ transform[:3, :3]
    indices = np.flatnonzero(np.isfinite(local).all(axis=1) & (local[:, 2] > 0))
    local = local[indices]
    k = view['intrinsics']
    columns = np.rint(local[:, 0] * k['fx'] / local[:, 2] + k['cx']).astype(int)
    rows = np.rint(local[:, 1] * k['fy'] / local[:, 2] + k['cy']).astype(int)
    inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    return indices[inside], rows[inside], columns[inside], local[inside, 2]
