"""Bind the registered physical instance to its measured pose and point source."""
from copy import deepcopy

import numpy as np

from .contracts import ObjectObservation, PositionMeasurement
from .objects import restored_object_record


class GeometryState:
    """Project committed measurements by permanent ID, independently of live pose validity."""

    def __init__(self):
        self.database_revision = 0
        self.revision = 0
        self.latest: dict[str, tuple[int, dict]] = {}
        self.moved = set()
        self.retired = set()
        self.lost = set()

    def apply(self, changes, *, world_key=None):
        geometry_fields = ('kind', 'status', 'asset_id', 'geometry_policy',
                           'last_motion_receipt', 'transport_status', 'container_entry', 'input_entity_id', 'output_entity_id')
        changed = set()
        for change in changes:
            if change['revision'] <= self.database_revision:
                continue
            self.database_revision = change['revision']
            identifier, state = change['entity_id'], change['state']
            if world_key is not None and state.get('world_key') != world_key:
                continue
            previous = change['previous'] or {}
            status = state.get('status')
            if status in {'consumed', 'removed'}:
                self.retired.add(identifier)
                self.latest.pop(identifier, None)
            if status == 'lost':
                self.lost.add(identifier)
            else:
                self.lost.discard(identifier)
            if state.get('kind') == 'marker' and previous.get('status', 'active') == status:
                continue
            geometry = state.get('geometry_reference')
            previous_geometry = previous.get('geometry_reference')
            # Keep the original observation for history without keeping its superseded world pose.
            measured = geometry and geometry != previous_geometry
            if measured and identifier not in self.retired:
                self.latest[identifier] = (change['revision'], deepcopy(geometry))
            if geometry != previous_geometry or any(previous.get(key) != state.get(key) for key in geometry_fields):
                changed.add(identifier)
            if identifier in self.retired or measured:
                self.moved.discard(identifier)
            elif previous_geometry and not geometry:
                self.moved.add(identifier)
        if changed:
            self.revision += 1
        return changed


def measurement_reference(measured, observation):
    """Persist the pose/source fingerprint; raw RGBD and masks stay in their database tables."""
    import hashlib
    import json

    points = np.asarray(measured.get('points_world_m', []), dtype=np.float64)
    camera_id = measured['measurement_camera_selection']['selected_camera_id']
    reference = {'observation_id': observation['observation_id'], 'generation': observation['generation'],
                 'capture_time_s': observation['views'][camera_id]['capture_time'], 'camera_id': camera_id,
                 'points_sha256': hashlib.sha256(points.tobytes()).hexdigest(),
                 'point_count': len(points), 'cad': measured.get('cad'), 'obb': measured.get('obb')}
    if measured.get('local_geometry_change'):
        reference['local_geometry_change'] = measured['local_geometry_change']
    return json.loads(json.dumps(reference, default=lambda value: value.tolist(), allow_nan=False))


def table_reference(table):
    return {'observation_id': table['measurement_observation_id'], 'generation': table['measurement_generation'],
            'camera_id': table['surface_height_camera_id'], 'capture_time_s': table['capture_time_s'],
            'table': deepcopy(table)}


def observation_update(observation, existing):
    entities = deepcopy(existing)
    for identifier, entity in observation.get('scene_entities', {}).items():
        if identifier not in entities:
            entities[identifier] = deepcopy(entity)
    positions = {}
    identity = observation['identity_binding']
    visible = set()
    for group_id, identifier in identity['group_ids'].items():
        proposal = (entities.get(identifier) or {}).get('current_identity_proposal') or {}
        if (proposal.get('source') in {'confirmed_rgbd_group', identity['source']} and proposal.get('group_id') == group_id
                and proposal.get('observation_id') == observation['observation_id']
                and proposal.get('generation') == observation['generation'] and proposal.get('boxes')):
            visible.add(identifier)
    for key, table in observation.get('demo_tables', {}).get('tables', {}).items():
        if key in entities and table.get('measurement_observation_id') == observation['observation_id']:
            entities[key]['geometry_reference'] = table_reference(table)
    for obj in observation['objects']:
        identifier = obj['id']
        if not identifier.isascii() or not identifier.isdecimal():
            continue  # Configured regions have their own spatial configuration.
        entity = entities.get(identifier, {})
        for key in ('id', 'kind', 'color'):
            if key in obj:
                entity.setdefault(key, deepcopy(obj[key]))
        if 'roles' not in entity:
            entity['roles'] = ['container', 'collision'] if obj['kind'] == 'bin' else ['collision']
        if 'segmentation_query' not in entity and obj.get('segmentation_prompt'):
            entity['segmentation_query'] = {
                'kind': obj['kind'], 'color': obj.get('color', 'unknown'), 'prompt': obj['segmentation_prompt']}
        entity['geometry_reference'] = measurement_reference(obj, observation)
        entities[identifier] = entity
        visible.add(identifier)
        position = measured_position(obj)
        if position is not None:
            measurement = entity.get('last_position_measurement') or {}
            extent = (measurement.get('visible_extent_world_m')
                      if measurement.get('observation_id') == observation['observation_id'] else None)
            positions[identifier] = PositionMeasurement(observation_id=observation['observation_id'],
                capture_time_s=observation.get('time'),
                position_world_m=tuple(position.tolist()), visible_extent_world_m=extent, source=obj.get('position_source', 'rgbd_visible_surface'))
    return ObjectObservation(observation_id=observation['observation_id'],
        entities=tuple(restored_object_record(entity) for key, entity in entities.items()
                       if key.isascii() and key.isdecimal()),
        visible_ids=tuple(sorted(visible)), positions=positions, searched_ids=identity['searched_ids'])


def measured_position(obj):
    value = obj.get('position', obj.get('visible_centroid_world'))
    if value is None:
        return None
    position = np.asarray(value, dtype=float)
    return position if position.shape == (3,) and np.isfinite(position).all() else None


class CollisionMeasurementRequired(ValueError):
    code = 'collision_measurement_required'

    def __init__(self, frame, reasons, evidence):
        super().__init__(self.code + ':' + ','.join(sorted(reasons)))
        self.details = {'status': 'unknown', 'observation_id': frame,
                        'missing_entity_ids': sorted(reasons), 'reasons': reasons,
                        'measurement_evidence': {key: value for key, value in evidence.items() if key in reasons}}


def _container_occupancy(key, row, entities, state, stored):
    """Bound a verified, unmeasured delivery by its registered container. This is never a pick pose."""
    from .deliveries import confirmed_deliveries

    receipt = confirmed_deliveries({key: row}).get(key)
    if (row.get('transport_status') != 'confirmed' or not receipt or receipt['source'] != 'bound_container_release'
            or receipt['generation'] != stored['generation'] or row.get('current_region') != receipt['destination_id']):
        return None
    container = receipt['destination_id']
    if (container not in state.latest or container in state.moved or container in state.lost
            or entities[container]['kind'] != 'bin' or entities[container]['status'] != 'active'):
        return None
    reference = state.latest[container][1]
    cad = reference.get('cad') or {}
    bounds = cad.get('shape_bounds') or {}
    if (reference['generation'] != stored['generation'] or not bounds or cad.get('instance_id') != container
            or bounds.get('mesh_sha256') != cad.get('mesh_sha256') or bounds.get('T_world_object') != cad.get('T_world_object')):
        return None
    low, high = (np.asarray(bounds[name], float) for name in ('minimum_world_m', 'maximum_world_m'))
    pose = np.eye(4)
    pose[:3, 3] = (low + high) / 2
    return {'source': 'container_occupancy', 'instance_id': key, 'container_id': container,
            'entry_receipt_id': receipt['receipt_id'], 'release_binding_id': receipt['binding_id'],
            'container_observation_id': reference['observation_id'], 'object_pose_measured': False,
            'frame': 'world', 'dimensions_m': (high - low).tolist(), 'T_world_obb': pose.tolist(),
            'camera_ids': [stored['camera_id']],
            **{k: stored[k] for k in ('observation_id', 'generation', 'camera_id')}}


def collision_inventory(entities, state, *, generation):
    """Resolve obstacle geometry and all gaps without publishing a scene."""
    resolved, missing = {}, {}
    for key, row in entities.items():
        if row['kind'] == 'marker' or row['status'] in {'removed', 'consumed'}:
            continue
        if key not in state.latest:
            missing[key] = 'tracking_lost' if row['status'] == 'lost' else 'unmeasured'
            continue
        revision, stored = state.latest[key]
        if stored['generation'] != generation:
            raise ValueError('collision_measurement_generation_mismatch:' + key)
        bound = None
        if key in state.moved:
            bound = _container_occupancy(key, row, entities, state, stored)
            if not bound:
                missing[key] = 'motion_invalidated_position'
                continue
        resolved[key] = (revision, stored, bound)
    return resolved, missing


def collision_models(entities, state, *, frame, generation, missing_evidence=None):
    resolved, missing = collision_inventory(entities, state, generation=generation)
    if missing:
        raise CollisionMeasurementRequired(frame, missing, missing_evidence or {})
    geometry_objects, tables, sources = [], {}, {}
    for key, (revision, stored, bound) in resolved.items():
        row = entities[key]
        current = stored['observation_id'] == frame
        if row['kind'] == 'table':
            tables[key] = deepcopy(stored['table'])
            kind = 'cuboid'
        else:
            kind = 'cad' if stored.get('cad') and not bound else 'obb'
            geometry = bound or stored.get(kind)
            if (not geometry or geometry.get('instance_id') != key
                    or any(geometry.get(k) != stored[k] for k in ('observation_id', 'generation'))
                    or (kind == 'cad' and geometry['asset_id'] != row['asset_id'])):
                raise ValueError('collision_model_binding_mismatch:' + key)
            geometry_objects.append({'id': key, 'kind': row['kind'], kind: deepcopy(geometry),
                **({'geometry_type': 'obb'} if kind == 'obb' else {}),
                **{k: stored[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')}})
        proposal = row.get('current_identity_proposal') or {}
        boxes = proposal.get('boxes', {}) if proposal.get('observation_id') == frame else {}
        sources[key] = {'box_cameras': sorted(boxes),
                        **({'occupancy': bound} if bound else {}),
                        'geometry': kind, 'asset_id': row.get('asset_id') if kind == 'cad' else None,
                        'asset_source': row.get('asset_source') if kind == 'cad' else None,
                        'current': current, 'visibility': row['visibility'], 'measurement_revision': revision,
                        'position_invalidated': key in state.moved, 'tracking_lost': row['status'] == 'lost',
                        **{k: stored[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')}}
    primary = next(iter(tables), None)
    return {'geometry_sources': sources, 'geometry_objects': geometry_objects,
            'demo_tables': {'tables': tables, 'primary_table_id': primary,
                            'source_observation_id': tables[primary]['measurement_observation_id'] if primary else frame}}
