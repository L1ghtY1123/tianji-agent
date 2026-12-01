"""Resolve and verify task-bound spatial predicates in a single calibrated exposure."""
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from .placement import observed_object
from .robot_skills.placement_resolution import digest
from .robot_skills.placement_zone import placement_frames
from .support_geometry import _shape_vertices, measured_relation, registered_cad_bounds

TOLERANCE_M = .005
DIRECTIONS = {'left_of': ('left', 1), 'right_of': ('left', -1), 'in_front_of': ('front', 1),
              'behind': ('front', -1), 'above': ('up', 1), 'below': ('up', -1)}


def _vertices(observation, identifier):
    obj = observed_object(observation, identifier)
    if obj.get('cad'):
        registered_cad_bounds(obj['cad'], identifier, observation)
    points = np.asarray(_shape_vertices(observation, obj), dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError('current_spatial_bounds_missing:' + identifier)
    return points


def _axis(observation, rule):
    name, sign = DIRECTIONS[rule['relation']]
    if name == 'up':
        return np.array([0., 0., float(sign)])
    if rule['frame'] == 'base':
        xy = [1., 0.] if name == 'front' else [0., 1.]
    elif rule['frame'] == 'camera_3':
        xy = placement_frames(observation).get('camera_3', {}).get('axes_world_xy', {}).get(name)
    else:
        anchor = observed_object(observation, rule['reference_ref'])
        cad = anchor.get('cad') or {}
        xy = (cad.get('semantic_axes_world_xy') or {}).get(name) if registered_cad_bounds(cad, anchor['id'], observation) else None
    if xy is None or not np.isfinite(xy).all() or np.linalg.norm(xy) < .1:
        raise ValueError('placement_reference_axis_unobserved:' + name)
    return sign * np.array([*xy, 0.]) / np.linalg.norm(xy)


def _overlap(first, second, shifts):
    """Separating-axis test on convex XY footprints, with edge contact included."""
    accepted = np.ones(len(shifts), dtype=bool)
    for polygon in (first, second):
        for axis in ConvexHull(polygon).equations[:, :2]:
            a, b, translation = first @ axis, second @ axis, shifts[:, :2] @ axis
            accepted &= (a.min() + translation <= b.max() + 1e-6) & (a.max() + translation >= b.min() - 1e-6)
    return accepted


def _criterion(observation, subject, rule, shifts):
    relation, ref = rule['relation'], rule['reference_ref']
    if relation == 'overlaps_region':
        region = observed_object(observation, ref)['placement_reference']
        return _overlap(subject[:, :2], np.asarray(region['region_polygon_world_xy_m']), shifts)
    anchor = _vertices(observation, ref)
    axis = _axis(observation, rule)
    target_limits, reference_limits = subject @ axis, anchor @ axis
    accepted = target_limits.min() + shifts @ axis >= reference_limits.max() - TOLERANCE_M
    accepted &= target_limits.mean() + shifts @ axis > reference_limits.mean() + TOLERANCE_M
    if relation in ('above', 'below'):
        accepted &= _overlap(subject[:, :2], anchor[:, :2], shifts)
    return accepted


def measure_conditions(observation, target, conditions):
    results = []
    for rule in conditions:
        try:
            if rule['relation'] == 'on':
                proof = measured_relation(observation, target, rule['reference_ref'], 'on')
            else:
                subject = _vertices(observation, target)
                match, = _criterion(observation, subject, rule, np.zeros((1, 3)))
                proof = {'status': 'yes' if match else 'no', 'source': 'measured_rgbd_geometry'}
        except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as error:
            proof = {'status': 'unknown', 'reason': str(error)}
        row = {**rule, **proof, 'observation_id': observation['observation_id'],
               'generation': observation['generation'], 'target_id': target}
        row['measurement_digest'] = digest(row)
        results.append(row)
    return results


def resolve_on_support(observation, target, destination, conditions):
    """Pick a supported collision-clear XY satisfying every condition before planning."""
    reference = destination['placement_reference']
    subject = _vertices(observation, target)
    center = (subject.min(axis=0) + subject.max(axis=0)) / 2
    polygon = np.asarray(reference['region_polygon_world_xy_m'], float)
    lower, upper = polygon.min(axis=0), polygon.max(axis=0)
    axes = [np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / .015)) + 1)) for lo, hi in zip(lower, upper)]
    xy = np.array(list(product(*axes)))
    support_id = reference['support_entity_id']
    surface = observation.get('demo_tables', {}).get('tables', {}).get(support_id)
    if surface:
        from .demo_geometry import table_height_at
        heights = np.broadcast_to(table_height_at(surface, xy), (len(xy),))
    else:
        heights = np.full(len(xy), reference['floor_z_m'])
    shifts = np.column_stack((xy - center[:2], heights - subject[:, 2].min()))
    hull = ConvexHull(polygon).equations
    offsets = subject[:, :2] - center[:2]
    clearance = -(xy @ hull[:, :2].T + hull[:, 2] + (offsets @ hull[:, :2].T).max(axis=0)).max(axis=1)
    valid = clearance >= 0
    if reference.get('measured_support_xy_m'):
        samples = cKDTree(reference['measured_support_xy_m'])
        for offset in offsets[ConvexHull(offsets).vertices]:
            valid &= samples.query(xy + offset)[0] <= reference['support_sample_distance_m']
    anchors = []
    for rule in conditions:
        if rule['relation'] == 'on':
            if rule['reference_ref'] != support_id:
                raise ValueError('placement_support_conflict')
        else:
            valid &= _criterion(observation, subject, rule, shifts)
            if rule['relation'] != 'overlaps_region':
                anchors.append(_vertices(observation, rule['reference_ref']).mean(axis=0)[:2])
    # Exclude the occupied footprint of objects crossing the planned height, even when close to the reference.
    for other in observation['objects']:
        if other['id'] in (target, support_id) or other.get('kind') in ('table', 'marker'):
            continue
        shape = _vertices(observation, other['id'])
        vertical = (heights < shape[:, 2].max() - TOLERANCE_M) & (heights + np.ptp(subject[:, 2]) > shape[:, 2].min() + TOLERANCE_M)
        valid &= ~(vertical & _overlap(subject[:, :2], shape[:, :2], shifts))
        gap = np.maximum(shape[:, :2].min(axis=0) - (xy + offsets.max(axis=0)),
                         xy + offsets.min(axis=0) - shape[:, :2].max(axis=0))
        obstacle_clearance = np.linalg.norm(np.maximum(0., gap), axis=1)
        clearance = np.minimum(clearance, np.where(vertical, obstacle_clearance, np.inf))
    if not valid.any():
        raise ValueError('no_supported_placement_satisfies_conditions')
    preferred = np.mean(anchors, axis=0) if anchors else polygon.mean(axis=0)
    distance = np.linalg.norm(xy - preferred, axis=1)
    # Direction constrains a half-space. Maximize available clearance before breaking ties by distance.
    index = np.flatnonzero(valid)[np.lexsort((distance[valid], -clearance[valid]))[0]]
    point = [*xy[index].tolist(), float(heights[index])]
    reference.update(fixed_xy=True, position_world_m=point, floor_z_m=point[2], placement_conditions=conditions)
    destination.update(position=point, position_source='measured_relative_placement')
    return destination
