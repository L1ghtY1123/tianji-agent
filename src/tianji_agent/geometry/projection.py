"""Project a 3D point or a calibrated image box to a common horizontal coordinate."""
import numpy as np


def horizontal_image_position(view, boxes, measured_center):
    """Return normalized image x. A wrist-only measurement uses the same calibrated frame."""
    if '3' in boxes:
        left, _, right, _ = boxes['3']
        return (left + right) / 2
    pose = np.asarray(view['T_world_camera'])
    local = (np.asarray(measured_center) - pose[:3, 3]) @ pose[:3, :3]
    if not np.isfinite(local).all() or local[2] <= 0:
        return None
    camera = view['intrinsics']
    return (camera['fx'] * local[0] / local[2] + camera['cx']) / camera['width']
