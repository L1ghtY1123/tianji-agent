"""Register a catalog bin using the associated surfaces of one RGB-D capture."""
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation


def fit_depth_plane_patch(points, tolerance, rim):
    """Fit a plane to depth cells in the initial catalog-floor frame."""
    if len(points) < 30:
        return None
    if rim:
        # A strip of sidewall below the crest can span the image and mimic a tilted lip.
        tree = cKDTree(points)
        neighbors = tree.query(points, k=16)[1]
        local = points[neighbors]
        local -= local.mean(axis=1, keepdims=True)
        cov = np.einsum('nki,nkj->nij', local, local)
        values, vectors = np.linalg.eigh(cov)
        normal = np.abs(vectors[:, :, 0])
        use = (normal[:, 2] > np.max(normal[:, :2], axis=1)) & (values[:, 1] > 0)
        points = points[use]
        if len(points) < 30:
            return None
    cells = np.floor(points[:, :2] / (2 * tolerance)).astype(np.int64)
    # One sort groups XY cells in catalog order and sorts their returns by height.
    order = np.lexsort((points[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    starts = np.r_[0, np.flatnonzero(np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)) + 1]
    counts = np.diff(starts, append=len(order))
    # Use one actual return per cell. Near the rim, walls extend below the lip.
    indices = starts + ((counts - 1) * (.75 if rim else .5)).astype(int)
    samples = points[order[indices]]
    if len(samples) < 6:
        return None
    triples = samples[np.random.default_rng(0).integers(len(samples), size=(192, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    # Distinguish a floor/rim surface from either catalog wall, in bin coordinates.
    valid = (lengths > tolerance**2) & (np.abs(normals[:, 2]) > np.max(np.abs(normals[:, :2]), axis=1))
    if not valid.any():
        return None
    normals = normals[valid] / lengths[valid, None]
    offsets = np.einsum('ij,ij->i', triples[valid, 0], normals)
    residual = np.abs(samples @ normals.T - offsets)
    best = np.minimum(residual, tolerance).sum(axis=0).argmin()
    inliers = residual[:, best] <= tolerance
    for _ in range(3):
        patch = samples[inliers]
        if len(patch) < 6:
            return None
        center = patch.mean(axis=0)
        _, spans, directions = np.linalg.svd(patch - center, full_matrices=False)
        if spans[1] / np.sqrt(len(patch)) <= tolerance:
            return None
        inliers = np.abs((samples - center) @ directions[-1]) <= tolerance
    return patch


def _floor_fit(groups, polygon, rim_height, tolerance, reference_camera):
    """Fit a common inclination without converting inter-camera depth offsets into tilt."""
    if not groups:
        return None
    centered = [patch - patch.mean(axis=0) for _, _, patch in groups]
    samples = np.vstack(centered)
    xy, z = samples[:, :2], samples[:, 2]
    slopes = np.linalg.lstsq(xy, z, rcond=None)[0]
    for _ in range(5):
        residual = np.abs(xy @ slopes - z)
        weights = np.sqrt(np.minimum(1., tolerance / np.maximum(residual, 1.e-12)))
        slopes = np.linalg.lstsq(xy * weights[:, None], z * weights, rcond=None)[0]
    normal = np.r_[-slopes, 1.]
    normal /= np.linalg.norm(normal)
    levels, evidence = {}, []
    for (camera, rim, patch), centered_patch in zip(groups, centered):
        offsets = patch[:, 2] - patch[:, :2] @ slopes - (rim_height / normal[2] if rim else 0.)
        level = float(np.median(offsets))
        design = centered_patch[:, :2]
        # A narrow sliver may fit locally but cannot locate the far edge of the floor.
        delta = polygon - patch[:, :2].mean(axis=0)
        leverage = np.linalg.norm(delta @ np.linalg.pinv(design), axis=1).max()
        scatter = float(np.median(np.abs(offsets - level)))
        kind = 'rim' if rim else 'floor'
        if leverage <= 1. and scatter <= tolerance:
            levels.setdefault(camera, {})[kind] = offsets
        evidence.append({'camera_id': camera, 'surface': kind, 'cell_count': len(patch),
                         'median_plane_error_m': scatter, 'implied_floor_level_m': level,
                         'max_prediction_leverage': float(leverage)})
    cameras = [camera for camera, patches in levels.items() if len(patches) == 1 or
               abs(np.median(patches['rim']) - np.median(patches['floor'])) <= 2 * tolerance]
    if not cameras:
        return None
    supported = [(c, rim, p) for c, rim, p in groups if c in cameras and ('rim' if rim else 'floor') in levels[c]]
    if len(supported) < len(groups):
        # Remove ill-conditioned patches from the inclination estimate as well.
        return _floor_fit(supported, polygon, rim_height, tolerance, reference_camera)
    # Do not invent a height between disagreeing cameras. Prefer corroborating
    # floor/rim evidence, then the registered reference view on equal evidence.
    camera = max(cameras, key=lambda c: (len(levels[c]), c == reference_camera,
                                         sum(len(x) for x in levels[c].values())))
    offsets = levels[camera]
    kind = 'floor' if 'floor' in offsets else 'rim'
    return normal, float(np.median(offsets[kind])), evidence, camera, kind


def _silhouette_planes(view, mask):
    pixels = np.column_stack(np.nonzero(mask))[:, ::-1]
    if len(pixels) < 30:
        return None
    try:
        hull = pixels[ConvexHull(pixels).vertices]
    except QhullError:
        return None
    intrinsics = view['intrinsics']
    uv = (hull - [intrinsics['cx'], intrinsics['cy']]) / [intrinsics['fx'], intrinsics['fy']]
    angles = np.arange(64) * (2 * np.pi / 64)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    support = uv @ directions.T
    contacts = hull[support.argmax(axis=0)]
    h, w = mask.shape
    # An image boundary is not a physical edge of the bin.
    visible = np.all((contacts > 1) & (contacts < [w-2, h-2]), axis=1)
    planes = np.column_stack((directions, -support.max(axis=0)))[visible]
    if len(planes) < 3:
        return None
    planes /= np.linalg.norm(planes, axis=1, keepdims=True)
    world = np.asarray(view['T_world_camera'])
    normals = planes @ world[:3, :3].T
    return np.column_stack((normals, -normals @ world[:3, 3]))


def _align_footprint(pose, floor, geometry, sources, tolerance):
    """Refine in-plane position and heading, validating against independent depth returns."""
    constraints, checks = [], []
    for camera, (points, view, mask) in sources.items():
        planes = _silhouette_planes(view, mask)
        if planes is None or len(points) < 30:
            continue
        constraints.append(planes)
        checks.append((camera, points[np.linspace(0, len(points)-1, min(1024, len(points)), dtype=int)]))
    if not constraints:
        return pose, {'applied': False, 'reason': 'no_visible_outline'}
    planes = np.vstack(constraints)
    mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=False)
    vertices = mesh.vertices[ConvexHull(mesh.vertices).vertices]
    center, normal = floor[:3, 3], floor[:3, 2]
    relative = vertices @ pose[:3, :3].T + pose[:3, 3] - center

    def transform(parameters):
        rotation = Rotation.from_rotvec(normal * parameters[2]).as_matrix()
        origin = center + floor[:3, :2] @ parameters[:2]
        return rotation, origin

    def residual(parameters):
        rotation, origin = transform(parameters)
        return ((relative @ rotation.T + origin) @ planes[:, :3].T + planes[:, 3]).max(axis=0)

    fitted = least_squares(residual, np.zeros(3), loss='soft_l1', f_scale=tolerance)
    if not fitted.success or np.linalg.matrix_rank(fitted.jac) < 3:
        return pose, {'applied': False, 'reason': 'outline_underconstrained'}
    rotation, origin = transform(fitted.x)
    candidate = pose.copy()
    candidate[:3, :3] = rotation @ pose[:3, :3]
    candidate[:3, 3] = rotation @ (pose[:3, 3] - center) + origin
    errors = {}
    for camera, points in checks:
        errors[camera] = [float(np.quantile(mesh.nearest.on_surface((points-p[:3, 3]) @ p[:3, :3])[1], .75))
                          for p in (pose, candidate)]
    accept = all(after <= before for before, after in errors.values())
    return (candidate if accept else pose), {'applied': accept, 'depth_surface_q75_before_after_m': errors,
        'fitted_yaw_deg': float(np.rad2deg(fitted.x[2])), 'fitted_translation_world_m': (origin-center).tolist()}


def _rim_seed(pose, interior, geometry, sources, tolerance):
    """Initialize from the upper shell measured in this capture when the catalog seed fails."""
    object_from_floor, _, rim_height = interior
    floor = pose @ object_from_floor
    patches = []
    for points, _, _ in sources.values():
        if len(points) >= 30:
            upper = points[points[:, 2] >= np.median(points[:, 2])]
            patch = fit_depth_plane_patch(upper, tolerance, rim=True)
            if patch is not None:
                patches.append(patch)
    if not patches:
        return None
    patch = max(patches, key=len)
    center = patch.mean(axis=0)
    normal = np.linalg.svd(patch - center, full_matrices=False)[2][-1]
    normal *= np.sign(normal[2])
    if normal[2] <= 0:
        return None

    if floor[2, 2] > 0:
        # Keep the registered heading and XY when only the surface fit was rejected.
        tangent = floor[:3, 0] - (floor[:3, 0] @ normal) * normal
        if np.linalg.norm(tangent) <= np.finfo(float).eps:
            return None
        tangent /= np.linalg.norm(tangent)
        floor[:3, :3] = np.column_stack((tangent, np.cross(normal, tangent), normal))
        floor[2, 3] += ((center - floor[:3, 3]) @ normal - rim_height) / normal[2]
    else:
        # A downward-facing registration can also swap the long and short edges.
        # Locate the catalog crest's axes and center on the measured rim plane.
        basis = trimesh.geometry.plane_transform(center, normal)
        upper_xy = []
        for points, _, _ in sources.values():
            local = points @ basis[:3, :3].T + basis[:3, 3]
            upper_xy.append(local[np.abs(local[:, 2]) <= 2 * tolerance, :2])
        vertices = (geometry['vertices_m'] - object_from_floor[:3, 3]) @ object_from_floor[:3, :3]
        crest = vertices[np.isclose(vertices[:, 2], rim_height), :2]
        upper_xy = np.vstack(upper_xy)
        if len(upper_xy) < 3 or len(crest) < 3:
            return None
        try:
            measured, spans = trimesh.bounds.oriented_bounds_2D(upper_xy)
            model, sizes = trimesh.bounds.oriented_bounds_2D(crest)
        except (ValueError, QhullError):
            return None
        if np.any(np.sort(spans) + 2 * tolerance < np.sort(sizes)):
            return None
        measured = np.linalg.inv(measured)
        model = np.linalg.inv(model)
        axis = measured[:2, np.argmax(spans)]
        # A rectangular rim measures a line. Keep its sign stable across camera views.
        world_axis = basis[:2, :3].T @ axis
        if world_axis[np.argmax(np.abs(world_axis))] < 0:
            axis = -axis
        cad_axis = model[:2, np.argmax(sizes)]
        angle = np.arctan2(axis[1], axis[0]) - np.arctan2(cad_axis[1], cad_axis[0])
        rotation = Rotation.from_rotvec([0., 0., angle]).as_matrix()[:2, :2]
        frame = np.linalg.inv(basis)
        floor[:3, :2] = frame[:3, :2] @ rotation
        floor[:3, 2] = normal
        floor[:3, 3] = center + frame[:3, :2] @ (measured[:2, 2] - rotation @ model[:2, 2]) - rim_height * normal
    return floor @ np.linalg.inv(object_from_floor)


def _visible_cavity(pose, interior, sources, tolerance):
    """Look for depth returns reached through the measured mouth and inside the CAD cavity."""
    from .cameras import deproject_view

    object_from_floor, polygon, height = interior
    floor = pose @ object_from_floor
    edges = ConvexHull(polygon).equations
    cameras = []
    for camera, (_, view, mask) in sources.items():
        if not np.any(mask):
            continue
        origin = (np.asarray(view['T_world_camera'])[:3, 3] - floor[:3, 3]) @ floor[:3, :3]
        if origin[2] <= height:
            continue
        rows, cols = np.nonzero(mask)
        roi = np.zeros_like(mask, dtype=bool)
        roi[rows.min():rows.max()+1, cols.min():cols.max()+1] = True
        roi &= ~np.asarray(view.get('robot_mask', False), bool)
        points = (deproject_view(view, roi) - floor[:3, 3]) @ floor[:3, :3]
        inside = points[(points[:, 2] >= -tolerance) & (points[:, 2] < height - 2 * tolerance)]
        inside = inside[np.all(inside[:, :2] @ edges[:, :2].T + edges[:, 2] < -tolerance, axis=1)]
        rays = inside - origin
        mouth = origin[:2] + rays[:, :2] * ((height - origin[2]) / rays[:, 2])[:, None]
        through = inside[np.all(mouth @ edges[:, :2].T + edges[:, 2] < -tolerance, axis=1)]
        if fit_depth_plane_patch(through, tolerance, rim=False) is not None:
            cameras.append(camera)
    return cameras


def align_bin_pose(pose, interior, geometry, sources, observation_id, tolerance, reference_camera):
    if interior is None:
        return None
    result = _fit_bin_pose(pose, interior, geometry, sources, observation_id, tolerance, reference_camera)
    if result is not None:
        return result
    seed = _rim_seed(pose, interior, geometry, sources, tolerance)
    if seed is None:
        return None
    result = _fit_bin_pose(seed, interior, geometry, sources, observation_id, tolerance, reference_camera)
    if result is None:
        return None
    corrected, evidence = result
    outline = evidence['outline']
    residuals = outline.get('depth_surface_q75_before_after_m', {})
    index = 1 if outline['applied'] else 0
    measured_views = {camera for camera, (points, _, _) in sources.items() if len(points) >= 30}
    if not residuals or set(residuals) != measured_views or any(pair[index] > tolerance for pair in residuals.values()):
        return None
    cameras = _visible_cavity(corrected, interior, sources, tolerance)
    if not cameras:
        return None
    evidence.update(registration_seed='measured_upper_surface', visible_cavity_camera_ids=cameras,
                    raw_normal_world=(pose @ interior[0])[:3, 2].tolist())
    return corrected, evidence


def _fit_bin_pose(pose, interior, geometry, sources, observation_id, tolerance, reference_camera):
    """Use only current same-ID views. The bin supplies its own floor and rim reference."""
    object_from_floor, polygon, rim_height = interior
    floor = pose @ object_from_floor
    if floor[2, 2] <= 0:
        return None
    edges = ConvexHull(polygon).equations
    vertices = (geometry['vertices_m'] - object_from_floor[:3, 3]) @ object_from_floor[:3, :3]
    crest_xy = vertices[np.isclose(vertices[:, 2], rim_height), :2]
    rim_dist = (crest_xy @ edges[:, :2].T + edges[:, 2]).max(axis=1)
    groups = []
    for camera, (points, _, _) in sources.items():
        local = (points - floor[:3, 3]) @ floor[:3, :3]
        distance = (local[:, :2] @ edges[:, :2].T + edges[:, 2]).max(axis=1)
        bottom = (distance < -2*tolerance) & (np.abs(local[:, 2]) < rim_height/2)
        rim = ((distance > rim_dist.min() - 2*tolerance) & (distance < rim_dist.max() + 2*tolerance)
               & (np.abs(local[:, 2] - rim_height) < rim_height/2))
        for is_rim, selected in ((False, bottom), (True, rim)):
            patch = fit_depth_plane_patch(local[selected], tolerance, is_rim)
            if patch is not None:
                groups.append((camera, is_rim, patch))
    fit = _floor_fit(groups, polygon, rim_height, tolerance, reference_camera)
    if fit is None:
        return None
    local_normal, level, evidence, height_camera, height_surface = fit
    normal = floor[:3, :3] @ local_normal
    if normal[2] <= 0:
        return None
    aligned = floor.copy()
    tangent = floor[:3, 0] - (floor[:3, 0] @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    aligned[:3, :3] = np.column_stack((tangent, np.cross(normal, tangent), normal))
    aligned[2, 3] += level * local_normal[2] / normal[2]
    corrected, outline = _align_footprint(aligned @ np.linalg.inv(object_from_floor), aligned,
                                         geometry, sources, tolerance)
    final_floor = corrected @ object_from_floor
    return corrected, {'source': 'same_capture_catalog_floor_and_rim', 'observation_id': observation_id,
        'camera_ids': sorted({row['camera_id'] for row in evidence}), 'surfaces': evidence, 'outline': outline,
        'height_reference_camera_id': height_camera, 'height_reference_surface': height_surface,
        'tolerance_m': tolerance, 'normal_world': normal.tolist(), 'raw_normal_world': floor[:3, 2].tolist(),
        'floor_origin_world_m': final_floor[:3, 3].tolist()}
