"""Published collision scene and its source, version and validity state."""
from copy import deepcopy

import numpy as np

from ..memory.contracts import (
    CollisionLifecycle,
    CollisionSnapshot,
    CollisionUpdate,
)


def head_surface(view, mask):
    """Store measured pixels of the last published shape for the fixed head camera."""
    if mask is None or not view or not all(key in view for key in
            ('depth_m', 'valid_depth', 'rgb', 'intrinsics', 'T_world_camera')):
        return None
    valid = np.asarray(mask, bool) & view['valid_depth'] & np.isfinite(view['depth_m']) & (view['depth_m'] > 0)
    if 'robot_mask' in view:
        valid &= ~np.asarray(view['robot_mask'], bool)
    indices = np.flatnonzero(valid).astype(np.int32)
    return {'indices': indices, 'depth': view['depth_m'].ravel()[indices],
            'rgb': view['rgb'].reshape(-1, 3)[indices], 'shape': valid.shape,
            'calibration': view.get('calibration_id'), 'intrinsics': view['intrinsics'],
            'pose': view['T_world_camera']}


def same_head_surface(previous, current):
    from ..perception.geometry.temporal_geometry import DIRECT_COVERAGE

    if (not previous or not current or tuple(previous['shape']) != tuple(current['shape'])
            or any(previous[k] != current[k] for k in ('intrinsics', 'calibration'))
            or not np.allclose(previous['pose'], current['pose'], atol=1e-6, rtol=0)):
        return False
    _, old, new = np.intersect1d(previous['indices'], current['indices'], assume_unique=True, return_indices=True)
    depth = np.abs(previous['depth'][old] - current['depth'][new])
    color = np.abs(previous['rgb'][old].astype(np.int16) - current['rgb'][new]).max(axis=1)
    return np.count_nonzero((depth <= .005) & (color <= 8)) >= max(30, DIRECT_COVERAGE * max(
        len(previous['indices']), len(current['indices'])))


def local_geometry_change(anchor, points):
    """Compare current depth to the last published geometry of this same physical ID."""
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)] if points.ndim == 2 and points.shape[1] == 3 else []
    # A missing face, changed centroid or a different number of pixels is common in a wrist view.
    tolerance_m, minimum_fraction, minimum_pixels = .02, .60, 30
    if len(points) < minimum_pixels:
        return None
    lower, upper = np.asarray(anchor['bounds'])
    beyond_face = np.maximum(np.mean(points < lower - tolerance_m, axis=0),
                             np.mean(points > upper + tolerance_m, axis=0)).max()
    if beyond_face >= minimum_fraction:
        return {'reason': 'surface_beyond_published_bounds', 'fraction': float(beyond_face),
                'reference_observation_id': anchor['observation_id'], 'tolerance_m': tolerance_m}
    return None


class SpatialMemory:
    def __init__(self):
        self._scene: dict = {}
        self._source_observation: dict = {}
        self._initialized = False
        self._refresh_required = False
        self._validated_capture_id: str | None = None
        self._lifecycle = CollisionLifecycle()
        self._database_revision = 0
        self._object_geometry_revision = 0
        self._object_states = {}
        self._geometry_anchors = {}

    def geometry_history(self, generation, *, stopped_parent=None, world=None):
        if self._scene.get('mapping_world') and world is not None and self._scene['mapping_world'] != world:
            return {}
        if self._scene.get('generation') != generation:
            if not self._scene or not stopped_parent:
                return {}
            from .objects import require_parent_generation
            require_parent_generation(self._scene, {**self._scene, 'generation': generation,
                                      'mapping_world': world}, stopped_parent)
        invalid = set(self._lifecycle.invalidated_entity_ids) | set(self._lifecycle.changed_by_operation_ids)
        records = self._scene.get('object_layers', {}).get('entities', {})
        return {key: deepcopy(anchor) for key, anchor in self._geometry_anchors.items()
                if key not in invalid and anchor['observation_id'] == records.get(key, {}).get('last_observation_id')
                and records.get(key, {}).get('status') in {'observed', 'retained'}}


    @property
    def database_revision(self):
        return self._database_revision

    @property
    def object_geometry_revision(self):
        """Changes to object geometry inputs, independent of publishing their measured map."""
        return self._object_geometry_revision

    def synchronize_database(self, changes, *, world_key=None):
        """Apply committed physical state; changed geometry stays blocked until publication."""
        geometry_fields = ('kind', 'status', 'asset_id', 'geometry_policy',
                           'last_motion_receipt', 'transport_status', 'container_entry', 'input_entity_id', 'output_entity_id')
        from ..memory.contracts import valid_product_creation

        def awaiting_product_pose(state):
            proof = (state or {}).get('creation_evidence') or {}
            return (proof.get('verification_source') in {'openai_responses', 'tianji_base_vla'} and state.get('status', 'active') == 'active'
                    and not state.get('last_position_measurement')
                    and valid_product_creation(proof, state.get('input_entity_id'), state.get('process_id'), archived=True))

        from .occupancy import completed_deliveries

        invalid = []
        retired = set(self._lifecycle.retired_entity_ids)
        lost = set(self._lifecycle.lost_entity_ids)
        refresh_anonymous = False
        for change in changes:
            if change['revision'] <= self._database_revision:
                continue
            identifier, state = change['entity_id'], deepcopy(change['state'])
            previous = change['previous']
            self._database_revision = change['revision']
            if world_key is not None and state.get('world_key') != world_key:
                continue
            self._object_states[identifier] = state
            if state.get('status') in {'consumed', 'removed'} or completed_deliveries({identifier: state}):
                retired.add(identifier)
                lost.discard(identifier)
            elif state.get('status') == 'lost':
                lost.add(identifier)
            elif previous and completed_deliveries({identifier: previous}):
                retired.discard(identifier)
            elif previous and previous.get('status') == 'lost':
                lost.discard(identifier)
            geometry_changed = previous is None or any(
                previous.get(key) != state.get(key) for key in geometry_fields)
            if awaiting_product_pose(state):
                # A confirmed identity without measured geometry stays in the anonymous depth map.
                refresh_anonymous |= geometry_changed
            elif state.get('kind') != 'marker' and (geometry_changed or awaiting_product_pose(previous)):
                invalid.append(identifier)
        if retired != set(self._lifecycle.retired_entity_ids) or lost != set(self._lifecycle.lost_entity_ids):
            self.require_entities(self._lifecycle.required_entity_ids, retired, lost)
            refresh_anonymous = True
        if self._scene:
            self._scene.update(database_revision=self._database_revision,
                               object_states=deepcopy(self._object_states))
        if invalid or refresh_anonymous:
            self.invalidate(invalid)

    def accept_attachment(self, identifier, evidence):
        if (evidence.get('attached') is not True or evidence.get('instance_id') != identifier
                or evidence.get('scene_token') != self._scene.get('scene_token')):
            raise ValueError('collision_attachment_source_mismatch')
        record = self._scene.get('object_layers', {}).get('entities', {}).get(identifier)
        if record is not None:
            record.update(status='carried', source='visually_verified_attachment',
                          database_revision=self._database_revision)
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'invalidated_entity_ids': [key for key in self._lifecycle.invalidated_entity_ids if key != identifier]})
        self._object_geometry_revision += 1
        self._refresh_required = (self._scene.get('coverage', {}).get('objects_complete') is not True
                                  or bool(self._lifecycle.invalidated_entity_ids))

    @property
    def scene(self):
        return deepcopy(self._scene)

    @property
    def motion_binding(self):
        return {key: self._scene[key] for key in ('scene_token', 'observation_id', 'target_id', 'generation')
                if key in self._scene}

    @property
    def initialized(self):
        return self._initialized

    @property
    def refresh_required(self):
        return self._refresh_required

    @property
    def validated_capture_id(self):
        return self._validated_capture_id

    def replace_geometry(self, scene, *, previous_scene_token):
        """Commit a bound prediction/invalidation result, without claiming a new observation."""
        if (previous_scene_token != self._scene.get('scene_token')
                or not scene.get('scene_token') or scene.get('generation') != self._scene.get('generation')):
            raise ValueError('collision_geometry_update_source_mismatch')
        self._scene = deepcopy(scene)
        self._scene.update(database_revision=self._database_revision,
                           object_states=deepcopy(self._object_states))

    def mapping_operation(self, observation, *, scope, exclusion_state, target_id, rejected_global_token=None):
        """Reuse or publish within the requested skill. Incompatible measurements never change scope."""
        scene = self._scene
        parent = observation.get('collision_parent')
        world = observation.get('mapping_world')
        if not world or not all(world.get(key) for key in
                                ('run_id', 'session_id', 'bridge_instance_id', 'geometry_revision')):
            raise ValueError('collision_memory_world_continuity_unconfirmed')
        if scene and (scene['generation'] != observation['generation'] or scene.get('mapping_world') != world):
            raise ValueError('collision_memory_world_continuity_unconfirmed')
        if exclusion_state == 'selected':
            if not target_id or not any(obj['id'] == target_id for obj in observation.get('objects', ())):
                raise ValueError('selected_mapping_requires_current_target')
        elif exclusion_state != 'observation' or target_id is not None:
            raise ValueError('collision_mapping_invalid_binding')

        layers = scene.get('object_layers', {})
        entities = layers.get('entities', {})
        frame = observation['observation_id']
        current = (self.initialized and not self.refresh_required and not rejected_global_token
                   and scene.get('mapping_strategy', {}).get('requested_scope') == scope
                   and scene.get('scene_token') and scene.get('observation_id') == frame
                   and scene.get('database_revision') == self.database_revision
                   and scene.get('coverage', {}).get('objects_complete') is True
                   and not scene.get('disabled_obstacle_names')
                   and not self._lifecycle.invalidated_entity_ids and not self._lifecycle.changed_by_operation_ids
                   and set(self._lifecycle.required_entity_ids) <= entities.keys())
        if scope == 'local':
            if (exclusion_state != 'observation' or not self.initialized or not scene.get('global_observation_id')
                    or not parent or not parent.get('scene_token') or observation.get('objects')):
                raise ValueError('local_collision_update_requires_complete_global_parent')
            if current and scene.get('exclusion_state') == 'observation' and (
                    layers.get('previous_scene_token') == parent['scene_token']):
                return 'reuse', 'same_depth_and_parent'
            if parent['scene_token'] != scene.get('scene_token'):
                raise ValueError('local_collision_parent_mismatch')
            return 'local', 'bound_return_depth'

        if scope != 'global' or parent is not None or set(observation.get('views', {})) != {'1', '2', '3'}:
            raise ValueError('global_map_requires_instance_observation')
        if not scene:
            return 'global', 'initial_measurement'
        if scene.get('global_observation_id') != frame:
            return 'global', 'new_instance_measurement'
        if not current:
            return 'global', 'publication_invalid_or_incomplete'
        if exclusion_state == 'selected':
            target = entities.get(target_id, {})
            if target.get('status') != 'observed' or target.get('last_observation_id') != frame:
                return 'global', 'target_requires_measurement'
            if scene.get('exclusion_state') == 'observation':
                return 'select', 'target_measured_in_observation_map'
        if scene.get('exclusion_state') == exclusion_state and scene.get('target_id') == target_id:
            return 'reuse', 'same_measurement_layers_and_binding'
        return 'global', 'scene_binding_changed'

    def select_observed_target(self, scene, *, previous_scene_token, database_revision):
        if (self.refresh_required or self.database_revision != database_revision
                or scene.get('exclusion_state') != 'selected'
                or scene.get('layer_evidence', {}).get('operation') != 'select'
                or scene.get('mapping_world') != self._scene.get('mapping_world')
                or scene.get('coverage', {}).get('objects_complete') is not True
                or scene.get('disabled_obstacle_names')
                or scene.get('observation_id') != self._scene.get('observation_id')
                or scene.get('global_observation_id') != self._scene.get('global_observation_id')
                or scene.get('scene_token') == previous_scene_token):
            raise ValueError('collision_selection_source_changed')
        self.replace_geometry(scene, previous_scene_token=previous_scene_token)
        self._validated_capture_id = scene['observation_id']

    def lifecycle(self):
        return self._lifecycle.model_dump(mode='json', exclude_none=True)

    def collision_snapshot(self):
        return CollisionSnapshot(scene=deepcopy(self._scene),
            observation=deepcopy(self._source_observation),
            refresh_required=self._refresh_required)

    def request_update(self, request: CollisionUpdate):
        if request.requested_scope == 'local' and (not self._initialized or not self._scene.get('scene_token')
                                                   or not self._scene.get('global_observation_id')):
            raise ValueError('local_collision_update_requires_complete_global_parent')
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | request.model_dump())

    def require_entities(self, required_ids, retired_ids, lost_ids=()):
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'required_entity_ids': sorted(set(required_ids) - set(retired_ids) - set(lost_ids)),
            'retired_entity_ids': sorted(set(retired_ids)), 'lost_entity_ids': sorted(set(lost_ids))})

    def invalidate(self, identifiers, *, changed_by_operation=None):
        physical = identifiers if changed_by_operation is None else changed_by_operation
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'invalidated_entity_ids': sorted(set(self._lifecycle.invalidated_entity_ids) | set(identifiers)),
            'changed_by_operation_ids': sorted(set(self._lifecycle.changed_by_operation_ids) | set(physical))})
        if identifiers:
            self._object_geometry_revision += 1
        self._refresh_required = True

    def accept_publication(self, scene, observation, *, exclusion_state, database_revision=None):
        if database_revision is not None and database_revision != self._database_revision:
            raise ValueError('collision_database_revision_changed')
        if (scene.get('observation_id') != observation['observation_id']
                or scene.get('generation') != observation['generation'] or not scene.get('scene_token')
                or scene.get('mapping_world') != observation.get('mapping_world')
                or scene.get('exclusion_state') != exclusion_state):
            raise ValueError('collision_publication_source_mismatch')
        scope = self._lifecycle.requested_scope
        if (scene.get('mapping_strategy', {}).get('requested_scope') != scope
                or scene.get('object_layers', {}).get('previous_scene_token') != self._scene.get('scene_token')):
            raise ValueError('collision_publication_scope_or_parent_changed')
        expected_global = observation['observation_id'] if scope == 'global' else self._scene.get('global_observation_id')
        if not expected_global or scene.get('global_observation_id') != expected_global:
            raise ValueError('collision_publication_global_observation_changed')
        published = scene.get('object_layers', {})
        if set(published.get('lost_entity_ids', ())) != set(self._lifecycle.lost_entity_ids):
            raise ValueError('collision_publication_tracking_loss_mismatch')
        records = published.get('entities', {})
        from .objects import layer_entity

        removed = {key for key, entity in self._object_states.items() if entity.get('status') == 'removed'}
        if (not removed.issubset(published.get('retired_entity_ids', ())) or removed.intersection(records)
                or removed.intersection(scene.get('declared_geometry_ids', ()))
                or any(layer_entity(name) in removed for name in scene.get('collision_layer_bounds', {}).get('layers', {}))):
            raise ValueError('collision_publication_removed_instance_mismatch')
        measured_tables = {identifier for identifier, state in self._object_states.items()
                           if state.get('kind') == 'table' and scene.get('table_collision_enabled') is True}
        remaining = [identifier for identifier in self._lifecycle.invalidated_entity_ids
                     if identifier not in self._lifecycle.retired_entity_ids
                     and identifier not in self._lifecycle.lost_entity_ids
                     and identifier not in measured_tables
                     and records.get(identifier, {}).get('status') not in {'observed', 'contained'}]
        layers = scene.get('collision_layer_bounds', {}).get('layers', {})
        anchors = {key: value for key, value in self._geometry_anchors.items() if key in records and records[key].get('status') != 'contained'}
        for obj in observation.get('objects', []):
            key = obj['id']
            if records.get(key, {}).get('status') != 'observed':
                continue
            layer = layers.get('semantic_instance::' + key, {})
            bounds = np.asarray([layer.get('minimum_world_m'), layer.get('maximum_world_m')], dtype=float)
            points = np.asarray(obj.get('points_world_m', []))
            anchors.pop(key, None)
            if (bounds.shape != (2, 3) or not np.isfinite(bounds).all() or points.ndim != 2
                    or points.shape[1] != 3 or not len(points)):
                continue
            head = observation.get('views', {}).get('3', {})
            sample = head_surface(head, head.get('instance_masks', {}).get(key))
            anchors[key] = {'head_surface': sample, 'observation_id': observation['observation_id'], 'generation': observation['generation'],
                'bounds': bounds.tolist(),
                'cad': deepcopy(obj.get('cad')), 'placement_reference': deepcopy(obj.get('placement_reference'))}
        self._geometry_anchors = anchors
        self._scene = deepcopy(scene)
        self._scene.update(database_revision=self._database_revision,
                           object_states=deepcopy(self._object_states))
        self._source_observation = {key: deepcopy(observation[key]) for key in
                                    ('observation_id', 'generation', 'time') if key in observation}
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'invalidated_entity_ids': remaining,
            'changed_by_operation_ids': sorted(set(self._lifecycle.changed_by_operation_ids) & set(remaining))})
        self._refresh_required = scene.get('coverage', {}).get('objects_complete') is not True or bool(remaining)
        if self._lifecycle.requested_scope == 'global' and not self._refresh_required:
            self._initialized = True
        if exclusion_state != 'observation':
            self._validated_capture_id = observation['observation_id']
