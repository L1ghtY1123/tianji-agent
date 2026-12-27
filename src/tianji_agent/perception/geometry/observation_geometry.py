"""Measured positions and table evidence, independent of task state."""
from copy import deepcopy

import numpy as np

from .support_geometry import current_table_surface


def current_table_measurements(observation):
    """Summarize same-capture measured planes, without asserting visual identity."""
    tables = observation.get('demo_tables', {})
    capture_id = observation.get('observation_id')
    if not capture_id or tables.get('source_observation_id') != capture_id:
        return {}
    result = {}
    for identifier, measured in tables.get('tables', {}).items():
        entity = observation.get('scene_entities', {}).get(identifier, {})
        height, count = measured.get('surface_height_m'), measured.get('inlier_count')
        if (not current_table_surface(observation, identifier)
                or entity.get('kind') != 'table' or measured.get('source') != 'initial_objects_ransac_table'
                or type(height) not in (int, float) or not np.isfinite(height)
                or type(count) is not int or count <= 0):
            continue
        camera = measured.get('surface_height_camera_id')
        result[identifier] = {
            'id': identifier, 'kind': 'table',
            **{key: deepcopy(entity[key]) for key in ('description', 'color') if key in entity},
            'observation_id': capture_id, 'measurement_source': measured['source'],
            'measurement_scope': 'measured_table_plane',
            'surface_height_m': float(height), 'inlier_count': count,
            'camera_ids': [camera] if camera in observation.get('views', {}) else [],
        }
    return result


def observed_object(observation, identifier):
    matches = [obj for obj in observation.get("objects", []) if obj["id"] == identifier]
    if len(matches) != 1:
        raise ValueError("observed_instance_missing_or_ambiguous:" + str(identifier))
    return matches[0]
