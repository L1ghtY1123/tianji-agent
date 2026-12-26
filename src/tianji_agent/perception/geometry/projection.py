"""Shared calibrated projection, image bounds and depth tolerances in metres."""
import numpy as np


DEPTH_TOLERANCE_M = .015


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


def _station_footprints(capture, receipt, table):
    region = receipt['placement_region']
    xy = np.asarray(region.get('polygon_world_xy_m'), dtype=float)
    normal = np.asarray(table.get('normal'), dtype=float)
    offset = table.get('plane_offset_m')
    if (xy.shape != (4, 2) or normal.shape != (3,) or not np.isfinite(xy).all()
            or not np.isfinite(normal).all() or normal[2] <= 0 or offset is None or not np.isfinite(offset)):
        return
    z = (-offset - xy @ normal[:2]) / normal[2]
    if abs(float(z.mean()) - region['floor_z_m']) > DEPTH_TOLERANCE_M:
        return
    corners = np.column_stack((xy, z))
    for camera in ('3', '2', '1'):
        view = capture.get('views', {}).get(camera)
        if view is None:
            continue
        ids, rows, cols, _ = project_samples(corners, view)
        if len(ids) != 4 or len(set(zip(rows, cols))) != 4:
            continue
        yield camera, rows, cols


def station_polygons(capture, receipt, table):
    polygons = {}
    for camera, rows, cols in _station_footprints(capture, receipt, table):
        height, width = capture['views'][camera]['depth_m'].shape
        polygons[camera] = np.rint(np.column_stack((cols / width, rows / height)) * 1000).astype(int).tolist()
    return polygons
