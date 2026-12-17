"""Measured objects geometry without hidden-surface completion."""
import numpy as np
from scipy.spatial import cKDTree

from .cameras import deproject_view
from ..errors import PerceptionError


def table_height_at(table, xy):
    """World Z of the measured top plane at a world XY location."""
    xy = np.asarray(xy, dtype=float)
    normal = np.asarray(table.get('normal', [0., 0., 1.]), float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or normal[2] <= 1.e-6:
        raise ValueError('table_plane_cannot_define_support_height')
    offset = table.get('plane_offset_m')
    if offset is None:
        center = table.get('model', {}).get('pose', table.get('position', [0., 0.]))
        offset = -np.dot(normal, [*center[:2], table['surface_height_m']])
    return -(xy @ normal[:2] + offset) / normal[2]


def table_surface_mask(points, table, tolerance_m):
    """Restrict plane removal to the measured XY extent of the table."""
    model = table.get('model')
    center = model['pose'] if model else table['position']
    size = model['dims'] if model else table['size']
    xy = points[:, :2]
    inside = np.all(np.abs(xy - center[:2]) <= np.asarray(size[:2]) / 2 + tolerance_m, axis=1)
    normal_z = table.get('normal', [0., 0., 1.])[2]
    return inside & (np.abs(points[:, 2] - table_height_at(table, xy)) * normal_z <= tolerance_m)


def supported_surface_points(points):
    """Require four nearby samples within 2 cm, including the sample itself."""
    points = np.asarray(points)
    keep = np.isfinite(points).all(axis=1)
    if not keep.any():
        return keep
    selected = points[keep]
    supported = np.zeros(len(selected), dtype=bool)
    # Four samples in a box with a diagonal below 2 cm are mutual neighbours.
    # RGBD scan order usually puts adjacent surface pixels in the same group.
    grouped_count = len(selected) // 4 * 4
    groups = selected[:grouped_count].reshape(-1, 4, 3).astype(np.float64, copy=False)
    extent = np.ptp(groups, axis=1)
    close = np.einsum('ij,ij->i', extent, extent) < .02 ** 2
    supported[:grouped_count] = np.repeat(close, 4)
    unresolved = np.flatnonzero(~supported)
    if len(unresolved):
        tree = cKDTree(selected)
        fourth = tree.query(selected[unresolved], k=[4], distance_upper_bound=np.nextafter(.02, np.inf))[0]
        supported[unresolved] = fourth[:, 0] <= .02
    keep[np.flatnonzero(keep)] = supported
    return keep


def _locally_supported_plane(points, *, normal, offset):
    """Check neighbourhoods before selecting a thin band of plane inliers."""
    points = np.asarray(points)
    local = points[np.abs(points @ normal + offset) <= .03]
    if len(local) < 16:
        return np.empty((0, 3))
    # Wider-band samples still contribute to each neighbourhood. Only points
    # within the final inlier band need their own query and eigendecomposition.
    centres = local[np.abs(local @ normal + offset) <= .006]
    distance, indices = cKDTree(local).query(centres, k=16)
    dense = distance[:, -1] <= .02
    neighbours = local[indices[dense]]
    centred = neighbours - neighbours.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centred, centred) / 16
    values, vectors = np.linalg.eigh(covariance)
    supported = ((values[:, 1] > 1e-6) & (values[:, 0] <= .1 * values[:, 1])
                 & (np.abs(vectors[:, :, 0] @ normal) >= np.cos(np.deg2rad(5))))
    return centres[dense][supported]


def fit_objects_table(view, bbox, excluded, *, minimum_normal_z=1.e-6):
    """Bounded RANSAC on measured depth inside an initial RGB table rectangle."""
    rows, columns = np.indices(view['depth_m'].shape)
    height, width = rows.shape
    selected = ((columns >= bbox[0] * width) & (columns < bbox[2] * width)
                & (rows >= bbox[1] * height) & (rows < bbox[3] * height) & ~excluded)
    points = deproject_view(view, selected)
    points = points[(points[:, 0] >= 0) & (points[:, 0] <= 1.1)
                    & (np.abs(points[:, 1]) <= 1.) & (points[:, 2] > .1) & (points[:, 2] <= 1.6)]
    if len(points) < 100:
        raise PerceptionError('demo_objects_table_unobservable')
    rng = np.random.default_rng(0)
    sample = points if len(points) <= 6000 else points[rng.choice(len(points), 6000, replace=False)]
    best_count, best = 0, None
    for _ in range(256):
        triplet = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(triplet[1] - triplet[0], triplet[2] - triplet[0])
        magnitude = np.linalg.norm(normal)
        if magnitude < 1e-8:
            continue
        normal = normal / magnitude * (1 if normal[2] >= 0 else -1)
        if normal[2] <= minimum_normal_z:
            continue
        offset = -float(normal @ triplet[0])
        count = int(np.count_nonzero(np.abs(sample @ normal + offset) <= .006))
        if count > best_count:
            best_count, best = count, (normal, offset)
    if best is None:
        raise PerceptionError('demo_objects_table_unobservable')
    normal, offset = best
    # Near-height returns can be a vertical container wall. Require local plane support
    # in the selected camera before measuring tabletop height and extent.
    surface = _locally_supported_plane(points, normal=normal, offset=offset)
    if len(surface) < 100:
        raise PerceptionError('demo_objects_table_unobservable')
    seed_support = {'source': 'measured_local_plane_neighbourhood',
        'input_point_count': len(points), 'accepted_point_count': len(surface),
        'local_support_radius_m': .02, 'local_support_neighbours': 16,
        'normal_tolerance_deg': 5., 'distance_threshold_m': .006}
    z = float(np.median(surface[:, 2]))
    low, high = surface.min(axis=0), surface.max(axis=0)
    if np.any(high[:2] - low[:2] < .02):
        raise PerceptionError('demo_objects_table_footprint_insufficient')
    center = (low[:2] + high[:2]) / 2
    from scipy.spatial import ConvexHull
    footprint = surface[ConvexHull(surface[:, :2]).vertices, :2].tolist()
    depth = max(.30, z)
    return {'model': {'pose': [*center.tolist(), z - depth / 2, 1., 0., 0., 0.],
                      'dims': [*(high[:2] - low[:2]).tolist(), depth]},
            'surface_polygon_world_xy_m': footprint, 'surface_height_m': z, 'normal': normal.tolist(),
            'plane_offset_m': -float(np.median(surface @ normal)), 'inlier_count': len(surface),
            'source': 'initial_objects_ransac_table',
            'fit': {'iterations': 256, 'distance_threshold_m': .006,
                    'input_point_count': len(points), 'sample_limit': 6000,
                    'seed_surface_support': seed_support},
            'downward_extent_m': depth, 'downward_extent_source': 'measured_footprint_to_world_ground'}
