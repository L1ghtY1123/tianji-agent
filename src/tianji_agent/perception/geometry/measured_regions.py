"""A rectangle inside the measured horizontal floor's convex extent."""

import numpy as np

from .observation_geometry import observed_object
from scipy.spatial import ConvexHull, QhullError, cKDTree


def _largest_supported_rectangle(mask, dx, dy):
    heights = np.zeros(mask.shape[1], dtype=int)
    best, rectangle = 0., None
    for row, supported in enumerate(mask):
        heights = np.where(supported, heights + 1, 0)
        stack = []
        for column in range(len(heights) + 1):
            height = heights[column] if column < len(heights) else 0
            start = column
            while stack and stack[-1][1] > height:
                left, previous = stack.pop()
                width_m, height_m = (column - left - 1) * dx, (previous - 1) * dy
                area = width_m * height_m
                if min(width_m, height_m) >= .03 - 1e-9 and area > best:
                    best, rectangle = area, (left, column - 1, row - previous + 1, row)
                start = left
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return rectangle


def supported_floor_rectangle(points_xy):
    """Use the measured plane extent, independent of camera sampling density.

    Occlusion and sparse sampling do not cut holes in a box's planar floor.
    Obstacles remain in the three-dimensional collision map. The rectangle
    stays inside the observed hull; no unobserved outer boundary is added.
    """
    points = np.unique(np.asarray(points_xy, dtype=float), axis=0)
    if len(points) < 30:
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    vertices = points[hull.vertices]
    edges = np.roll(vertices, -1, axis=0) - vertices
    angles = np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2), 10))
    choices = []
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        extent = np.ptp(vertices @ rotation, axis=0)
        choices.append((float(np.prod(extent)), angle, rotation))
    _, _, rotation = min(choices, key=lambda item: (round(item[0], 10), item[1]))
    local = points @ rotation
    lower, upper = local.min(axis=0), local.max(axis=0)
    spacing = float(np.median(cKDTree(local).query(local, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0 or spacing > .015:
        return None
    count = np.clip(np.ceil((upper - lower) / spacing).astype(int) + 1, 2, 256)
    axes = [np.linspace(lower[i], upper[i], count[i]) for i in range(2)]
    x, y = np.meshgrid(*axes)
    nodes = np.column_stack((x.ravel(), y.ravel()))
    world = nodes @ rotation.T
    supported = np.all(world @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)
    dx, dy = [axis[1] - axis[0] for axis in axes]
    rectangle = _largest_supported_rectangle(supported.reshape(x.shape), dx, dy)
    if rectangle is None:
        return None
    left, right, top, bottom = rectangle
    corners = np.array([[axes[0][left], axes[1][top]], [axes[0][right], axes[1][top]],
                        [axes[0][right], axes[1][bottom]], [axes[0][left], axes[1][bottom]]]) @ rotation.T
    return {'polygon_world_xy_m': corners.tolist(), 'method': 'plane_hull_inscribed_rectangle',
            'sample_spacing_m': spacing,
            'grid_step_xy_m': [float(dx), float(dy)], 'minimum_side_m': .03,
            'measured_floor_point_count': len(points)}


def _region_hull(polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("placement_requires_measured_region_polygon")
    try:
        return ConvexHull(points)
    except QhullError as error:
        raise ValueError("placement_requires_measured_region_polygon") from error


def region_contains_xy(points, polygon):
    """Test measured XY references against a measured convex region, without pose inference."""
    hull = _region_hull(polygon)
    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    return np.all(xy @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)


SURFACE_SUPPORT_DISTANCE_M = .015


def _points(entity, reason):
    points = np.asarray(entity.get('points_world_m', []), float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
        raise ValueError(reason + ':' + entity['id'])
    return points


def measured_mask_points(observation, target):
    source = target.get('point_sources') or {}
    if (source.get('instance_id') != target['id'] or source.get('frame') != 'world'
            or any(source.get(k) != observation[k] for k in ('observation_id', 'generation'))):
        raise ValueError('target_measurement_stale')
    return _points(target, 'measured_object_geometry_required')


def measured_object_region(observation, identifier):
    """An observed horizontal top, with point coverage; never modify its collision entity."""
    entity = observed_object(observation, identifier)
    points = _points(entity, 'placement_support_geometry_missing')
    # The highest well-populated horizontal band supplies a support proposal.
    # Its bounding rectangle is only a search domain; the interior coverage test
    # below prevents holes and unseen areas from becoming synthetic support.
    bands = np.floor(points[:, 2] / .008).astype(int)
    counts = {key: int(np.count_nonzero(bands == key)) for key in np.unique(bands)}
    populated = [key for key, count in counts.items() if count >= 100]
    if not populated:
        raise ValueError('placement_horizontal_surface_unobserved:' + identifier)
    key = max(populated)
    height = float(np.median(points[bands == key, 2]))
    surface = points[np.abs(points[:, 2] - height) <= .004]
    centered = surface - surface.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    normal = vectors[-1]
    if normal[2] < 0:
        normal = -normal
    if normal[2] < np.cos(np.deg2rad(5)):
        raise ValueError('placement_horizontal_surface_unobserved:' + identifier)
    lower, upper = surface[:, :2].min(0), surface[:, :2].max(0)
    if np.any(upper - lower < .02):
        raise ValueError('placement_surface_too_small:' + identifier)
    polygon = [[lower[0], lower[1]], [upper[0], lower[1]], [upper[0], upper[1]], [lower[0], upper[1]]]
    position = [*((lower + upper) / 2).tolist(), height]
    region_id = 'surface-region:' + identifier
    return {'id': region_id, 'kind': 'marker', 'parent_entity_id': identifier,
        'source': 'measured_object_surface', 'visual_membership': 'excluded',
        'roles': ['target_region'], 'position': position, 'color': 'unmarked',
        'placement_reference': {'source': 'measured_object_surface', 'fixed_xy': False,
            'support_entity_id': identifier, 'observation_id': observation['observation_id'],
            'generation': observation['generation'], 'floor_z_m': height, 'position_world_m': position,
            'region_polygon_world_xy_m': polygon,
            'normal': normal.tolist(),
            'plane_offset_m': -float(normal @ surface.mean(axis=0)),
            'measured_support_xy_m': surface[:, :2].tolist(),
            'support_sample_distance_m': SURFACE_SUPPORT_DISTANCE_M,
            'support_scope': 'observed_horizontal_surface_only_not_mass_or_stability_certificate'}}
