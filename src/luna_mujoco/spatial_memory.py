"""Published collision scene and its source, version and validity state."""
from copy import deepcopy

import numpy as np

from .memory_contracts import (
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
    from .temporal_geometry import DIRECT_COVERAGE

    if (not previous or not current or tuple(previous['shape']) != tuple(current['shape'])
            or any(previous[k] != current[k] for k in ('intrinsics', 'calibration'))
            or not np.allclose(previous['pose'], current['pose'], atol=1e-6, rtol=0)):
        return False
    _, old, new = np.intersect1d(previous['indices'], current['indices'], assume_unique=True, return_indices=True)
    depth = np.abs(previous['depth'][old] - current['depth'][new])
    color = np.abs(previous['rgb'][old].astype(np.int16) - current['rgb'][new]).max(axis=1)
    return np.count_nonzero((depth <= .005) & (color <= 8)) >= max(30, DIRECT_COVERAGE * max(
        len(previous['indices']), len(current['indices'])))


def local_geometry_change(anchor, points, *, obb=None):
    """Compare current depth to the last published geometry of this same physical ID."""
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)] if points.ndim == 2 and points.shape[1] == 3 else []
    # A missing face, changed centroid or a different number of pixels is common in a wrist view.
    tolerance_m, minimum_fraction, minimum_pixels = .02, .60, 30
    if len(points) < minimum_pixels:
        return None
    previous = anchor.get('obb')
    if previous and obb:
        from .placement import box_corners

        corners = box_corners(obb['T_world_obb'], obb['dimensions_m'])
        pose = np.asarray(previous['T_world_obb'])
        local = (corners - pose[:3, 3]) @ pose[:3, :3]
        excess = float((np.abs(local) - np.asarray(previous['dimensions_m']) / 2).max())
        if excess > .001:
            return {'reason': 'measured_obb_extends_past_published_box', 'extension_m': excess,
                    'reference_observation_id': anchor['observation_id']}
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
        self._object_states = {}
        self._geometry_anchors = {}

    def geometry_history(self, generation, *, stopped_parent=None, world=None):
        if self._scene.get('mapping_world') and world is not None and self._scene['mapping_world'] != world:
            return {}
        if self._scene.get('generation') != generation:
            if not self._scene or not stopped_parent:
                return {}
            from .collision_objects import require_parent_generation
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

    def synchronize_database(self, changes, *, world_key=None):
        """Apply committed physical state; changed geometry stays blocked until publication."""
        geometry_fields = ('kind', 'status', 'asset_id', 'geometry_policy',
                           'last_motion_receipt', 'transport_status', 'container_entry', 'input_entity_id', 'output_entity_id')
        invalid = []
        for change in changes:
            if change['revision'] <= self._database_revision:
                continue
            identifier, state = change['entity_id'], deepcopy(change['state'])
            previous = change['previous']
            self._database_revision = change['revision']
            if world_key is not None and state.get('world_key') != world_key:
                continue
            self._object_states[identifier] = state
            geometry_changed = previous is None or any(
                previous.get(key) != state.get(key) for key in geometry_fields)
            if state.get('kind') != 'marker' and geometry_changed:
                invalid.append(identifier)
        if self._scene:
            self._scene.update(database_revision=self._database_revision,
                               object_states=deepcopy(self._object_states))
        if invalid:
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

    def lifecycle(self):
        return self._lifecycle.model_dump(mode='json', exclude_none=True)

    def accept_container_occupancy(self, scene, receipt, *, previous_scene_token):
        record = scene.get('object_layers', {}).get('entities', {}).get(receipt['target_id'], {})
        if (record.get('source') != 'container_contents_pending' or record.get('status') != 'stale'
                or record.get('entry_receipt_id') != receipt['receipt_id']
                or record.get('container_id') != receipt['destination_id']):
            raise ValueError('container_occupancy_publication_mismatch')
        self.replace_geometry(scene, previous_scene_token=previous_scene_token)
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'invalidated_entity_ids': sorted(set(self._lifecycle.invalidated_entity_ids)
                                             | {receipt['target_id']})})
        self._refresh_required = (scene.get('coverage', {}).get('objects_complete') is not True
                                  or bool(self._lifecycle.invalidated_entity_ids))

    def collision_snapshot(self):
        return CollisionSnapshot(scene=deepcopy(self._scene),
            observation=deepcopy(self._source_observation),
            refresh_required=self._refresh_required)

    def request_update(self, request: CollisionUpdate):
        if request.requested_scope == 'local' and (not self._initialized or not self._scene.get('scene_token')):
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
        self._refresh_required = True

    def accept_publication(self, scene, observation, *, exclusion_state, database_revision=None):
        if database_revision is not None and database_revision != self._database_revision:
            raise ValueError('collision_database_revision_changed')
        if (scene.get('observation_id') != observation['observation_id']
                or scene.get('generation') != observation['generation'] or not scene.get('scene_token')
                or scene.get('exclusion_state') != exclusion_state):
            raise ValueError('collision_publication_source_mismatch')
        scope = self._lifecycle.requested_scope
        if (scene.get('mapping_strategy', {}).get('requested_scope') != scope
                or scene.get('object_layers', {}).get('previous_scene_token') != self._scene.get('scene_token')):
            raise ValueError('collision_publication_scope_or_parent_changed')
        published = scene.get('object_layers', {})
        if set(published.get('lost_entity_ids', ())) != set(self._lifecycle.lost_entity_ids):
            raise ValueError('collision_publication_tracking_loss_mismatch')
        records = published.get('entities', {})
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
                'bounds': bounds.tolist(), 'obb': deepcopy(obj.get('obb')),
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
        self._refresh_required = scene.get('coverage', {}).get('objects_complete') is False or bool(remaining)
        if self._lifecycle.requested_scope == 'global' and not self._refresh_required:
            self._initialized = True
        if exclusion_state != 'observation':
            self._validated_capture_id = observation['observation_id']
