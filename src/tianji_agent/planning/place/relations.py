"""Filter placement candidates against the requested spatial constraints."""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from ...memory.relations import observation_fact, reference_frame
from ...perception.geometry.object_obb import box_corners
from ...perception.geometry.observation_geometry import observed_object
from .zone import placement_frames
from ...perception.geometry.support_geometry import _shape_vertices, registered_cad_bounds

TOLERANCE_M = .005
DIRECTIONS = {'left_of': ('left', 1), 'right_of': ('left', -1), 'in_front_of': ('front', 1),
              'behind': ('front', -1), 'above': ('up', 1), 'below': ('up', -1)}


def _vertices(observation, identifier):
    obj = observed_object(observation, identifier)
    if obj.get('cad') and not registered_cad_bounds(obj['cad'], identifier, observation):
        raise ValueError('current_spatial_bounds_missing:' + identifier)
    points = np.asarray(_shape_vertices(observation, obj), dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError('current_spatial_bounds_missing:' + identifier)
    return points


def placement_conditions(database, conditions, initial, observation, *, retry=None):
    """A remembered location constrains a goal, never the current planning world."""
    rules = []
    for condition in conditions:
        rule = condition.model_dump()
        rules.append(rule)
        ref = condition.reference_ref
        if condition.at == 'current':
            if condition.relation in DIRECTIONS:
                _vertices(observation, ref)
            continue
        if retry is None:
            frame = reference_frame(database, condition.at, ref, initial, observation['observation_id'])
        else:
            # A recovery grasp must not move the original site of the same transfer.
            saved = next((c for c in retry if all(c.get(k) == v for k, v in rule.items())), {})
            frame = saved.get('historical_reference', {}).get('observation_id')
        geometry = observation_fact(database, frame, ref).get('geometry', {})
        model = geometry.get('cad') or geometry.get('obb') or {}
        if (not frame or model.get('instance_id') != ref or model.get('observation_id') != frame
                or model.get('generation') != geometry.get('generation')):
            raise ValueError('historical_geometry_unconfirmed:' + ref)
        if geometry.get('cad'):
            if not registered_cad_bounds(model, ref, geometry):
                raise ValueError('historical_geometry_unconfirmed:' + ref)
            vertices = np.asarray(model['shape_bounds'].get('hull_vertices_world_m', []))
        elif 'T_world_obb' in model and 'dimensions_m' in model:
            vertices = box_corners(model['T_world_obb'], model['dimensions_m'])
        else:
            raise ValueError('historical_geometry_unconfirmed:' + ref)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4 or not np.isfinite(vertices).all():
            raise ValueError('historical_geometry_unconfirmed:' + ref)
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        rule['historical_reference'] = {'observation_id': frame, 'generation': geometry['generation'],
            'bounds_world_m': [lo.tolist(), hi.tolist()], 'center_world_m': ((hi + lo) / 2).tolist()}
    return rules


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
    historical = rule.get('historical_reference')
    if rule.get('at', 'current') != 'current':
        if not historical:
            raise ValueError('historical_geometry_unconfirmed:' + ref)
        if relation == 'same_position':
            center = (subject[:, :2].min(axis=0) + subject[:, :2].max(axis=0)) / 2
            return np.linalg.norm(center + shifts[:, :2] - historical['center_world_m'][:2], axis=1) <= TOLERANCE_M
        anchor = np.asarray(list(product(*zip(*historical['bounds_world_m']))))
    else:
        anchor = _vertices(observation, ref)
    axis = _axis(observation, rule)
    target_limits, reference_limits = subject @ axis, anchor @ axis
    accepted = target_limits.min() + shifts @ axis >= reference_limits.max() - TOLERANCE_M
    accepted &= target_limits.mean() + shifts @ axis > reference_limits.mean() + TOLERANCE_M
    if relation in ('above', 'below'):
        accepted &= _overlap(subject[:, :2], anchor[:, :2], shifts)
    return accepted


def allowed_placements(observation, subject, shifts, reference):
    accepted = np.ones(len(shifts), dtype=bool)
    for rule in reference.get('placement_conditions', []):
        if rule['relation'] == 'on':
            if rule['reference_ref'] != reference['support_entity_id']:
                raise ValueError('placement_support_conflict')
        else:
            accepted &= _criterion(observation, subject, rule, shifts)
    return accepted
