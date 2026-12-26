"""Published collision scene and its source, version and validity state."""
from copy import deepcopy

from .objects import matches_geometry
from ..memory.contracts import (
    CollisionLifecycle,
    CollisionSnapshot,
    CollisionUpdate,
)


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
        changed = set()
        moved = set(self._lifecycle.changed_by_operation_ids)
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
            if state.get('status') in {'consumed', 'removed'}:
                retired.add(identifier)
                lost.discard(identifier)
            elif state.get('status') == 'lost':
                lost.add(identifier)
            elif previous and previous.get('status') == 'lost':
                lost.discard(identifier)
            if state.get('kind') == 'marker':
                continue
            geometry = state.get('geometry_reference')
            previous_geometry = (previous or {}).get('geometry_reference')
            if previous is None or geometry != previous_geometry or any(
                    previous.get(key) != state.get(key) for key in geometry_fields):
                changed.add(identifier)
            if state.get('status') != 'active' or geometry and geometry != previous_geometry:
                moved.discard(identifier)
            elif previous_geometry and not geometry:
                moved.add(identifier)
        if retired != set(self._lifecycle.retired_entity_ids) or lost != set(self._lifecycle.lost_entity_ids):
            self._lifecycle = self._lifecycle.model_copy(update={
                'retired_entity_ids': tuple(sorted(retired)), 'lost_entity_ids': tuple(sorted(lost))})
            self.require_entities(self._lifecycle.required_entity_ids)
            refresh_anonymous = True
        if self._scene:
            self._scene['validated_database_revision'] = self._database_revision
        if changed or refresh_anonymous:
            self._lifecycle = self._lifecycle.model_copy(update={'changed_by_operation_ids': tuple(sorted(moved))})
            self.invalidate(changed, physical=False)

    def mark_carried(self, identifier):
        """The verified pick invalidates the object's former static location."""
        record = self._scene.get('object_layers', {}).get('entities', {}).get(identifier)
        if record is not None:
            record.update(status='carried', database_revision=self._database_revision)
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

    def motion_scene_ready(self, generation):
        """Check the published world, including a verified carry, before planned motion."""
        scene = self._scene
        return bool(self.initialized and not self.refresh_required and scene.get('scene_token')
                    and scene.get('observation_id') and scene.get('generation') == generation
                    and scene.get('validated_database_revision') == self.database_revision
                    and scene.get('coverage', {}).get('objects_complete') is True)

    def _measurement_current(self, observation):
        scene = self._scene
        entities = scene.get('object_layers', {}).get('entities', {})
        return bool(self.motion_scene_ready(observation.get('generation'))
                    and scene.get('request_hash')
                    and scene['request_hash'] == observation.get('visual_identity', {}).get('evidence', {}).get('request_hash')
                    and scene.get('mapping_world') == observation.get('mapping_world')
                    and scene.get('observation_id') == observation.get('observation_id')
                    and scene.get('mapping_strategy', {}).get('requested_scope') == 'global'
                    and not scene.get('disabled_obstacle_names')
                    and not self._lifecycle.invalidated_entity_ids and not self._lifecycle.changed_by_operation_ids
                    and set(self._lifecycle.required_entity_ids) <= entities.keys())

    def instance_scene_ready(self, observation, *, target_id=None):
        """Only a publication for this measured frame can supply a target or motion."""
        if not observation or observation.get('return_motion') or not self._measurement_current(observation):
            return False
        scene = self._scene
        frame = observation.get('observation_id')
        if not frame or scene.get('global_observation_id') != frame:
            return False
        if target_id is None:
            return scene.get('exclusion_state') == 'observation'
        record = scene.get('object_layers', {}).get('entities', {}).get(target_id, {})
        return (scene.get('exclusion_state') == 'selected' and scene.get('target_id') == target_id
                and record.get('status') == 'observed' and record.get('last_observation_id') == frame)

    def mapping_operation(self, observation, *, exclusion_state, target_id):
        """Choose the service operation from the bound measurement, never from a graph hint."""
        scene = self._scene
        from ..memory.references import bound_identity_coverage_source

        if not bound_identity_coverage_source(observation):
            raise ValueError('scene_responses_evidence_required')
        world = observation.get('mapping_world')
        if not world or not all(world.get(key) for key in
                                ('run_id', 'session_id', 'bridge_instance_id', 'geometry_revision')):
            raise ValueError('collision_memory_world_continuity_unconfirmed')
        if scene and (scene['generation'] != observation['generation'] or scene.get('mapping_world') != world):
            raise ValueError('collision_memory_world_continuity_unconfirmed')
        if exclusion_state == 'selected':
            if observation.get('return_motion') or not target_id or not any(
                    obj['id'] == target_id for obj in observation.get('objects', ())):
                raise ValueError('selected_mapping_requires_current_target')
        elif exclusion_state != 'observation' or target_id is not None:
            raise ValueError('collision_mapping_invalid_binding')

        layers = scene.get('object_layers', {})
        entities = layers.get('entities', {})
        frame = observation['observation_id']
        current = (self._measurement_current(observation)
                   and scene.get('database_revision') == observation['database_revision'])
        if set(observation.get('views', {})) != {'1', '2', '3'}:
            raise ValueError('scene_update_requires_instance_observation')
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

    def _verified_coverage(self, scene, observation):
        """Match every enabled layer to the exact database snapshot sent for this exposure."""
        bounds = scene.get('collision_layer_bounds', {})
        if (any(bounds.get(key) != scene[key] for key in ('scene_token', 'observation_id', 'generation'))
                or scene.get('database_revision') != observation['database_revision']
                or scene.get('request_hash') != observation['visual_identity']['evidence']['request_hash']):
            raise ValueError('collision_publication_source_mismatch')
        coverage = scene.get('coverage', {})
        layers = bounds.get('layers', {})
        published = scene['object_layers']
        records = published['entities']
        required = set(self._lifecycle.required_entity_ids)
        tables = observation['demo_tables']['tables']
        expected = {'semantic_instance::' + key: key for key in required}
        expected.update({'semantic_table::' + key: key for key in tables})
        active = set(scene.get('collision_object_ids', ()))
        if (set(scene.get('declared_geometry_ids', ())) != required
                or set(published['required_entity_ids']) != required
                or set(published['retired_entity_ids']) != set(self._lifecycle.retired_entity_ids)
                or set(published['lost_entity_ids']) != set(self._lifecycle.lost_entity_ids)
                or (active | records.keys()) - required or layers.keys() - expected.keys() - {'workspace_environment'}
                or scene.get('disabled_obstacle_names')):
            raise ValueError('collision_publication_instance_mismatch')
        missing = set(coverage.get('missing_entity_ids', ())) | (required - active) | (required - records.keys())
        stale = set(coverage.get('stale_entity_ids', ()))
        for name, key in expected.items():
            layer = layers.get(name, {})
            if layer.get('enabled') is not True:
                missing.add(key)
                continue
            reference = observation['scene_entities'][key]['geometry_reference']
            if layer.get('instance_id') != key or not matches_geometry(layer, reference):
                raise ValueError('collision_model_binding_mismatch:' + key)
            if key in required:
                record = records.get(key, {})
                status = 'observed' if reference['observation_id'] == scene['observation_id'] else 'retained'
                if (record.get('status') != status or record.get('source') != 'committed_geometry'
                        or record.get('last_observation_id') != reference['observation_id']
                        or record.get('last_generation') != reference['generation']):
                    stale.add(key)
        head = layers.get('workspace_environment', {})
        workspace = (head.get('enabled') is True and head.get('kind') == 'voxel'
                     and head.get('geometry_source') == 'workspace_tsdf_esdf'
                     and head.get('camera_ids') == ['3']
                     and head.get('observation_id') == observation['observation_id']
                     and head.get('generation') == observation['generation']
                     and head.get('capture_time_s') == observation['views']['3']['capture_time'])
        return {**coverage, 'missing_entity_ids': sorted(missing), 'stale_entity_ids': sorted(stale),
                'workspace_environment_enabled': workspace,
                'objects_complete': coverage.get('objects_complete') is True and workspace and not missing and not stale}

    def select_observed_target(self, scene, observation, *, source_token, database_revision):
        coverage = self._verified_coverage(scene, observation)
        if (self.refresh_required or self.database_revision != database_revision
                or scene.get('exclusion_state') != 'selected'
                or scene.get('layer_evidence', {}).get('operation') != 'select'
                or scene.get('mapping_world') != self._scene.get('mapping_world')
                or not coverage['objects_complete']
                or scene.get('observation_id') != self._scene.get('observation_id')
                or scene.get('global_observation_id') != self._scene.get('global_observation_id')
                or scene.get('generation') != self._scene.get('generation')
                or not source_token or self._scene.get('scene_token') != source_token
                or not scene.get('scene_token') or scene['scene_token'] == source_token):
            raise ValueError('collision_selection_source_changed')
        self._scene = deepcopy(scene)
        self._scene.update(coverage=coverage, validated_database_revision=database_revision)
        self._validated_capture_id = scene['observation_id']

    def lifecycle(self):
        return self._lifecycle.model_dump(mode='json', exclude_none=True)

    def collision_snapshot(self):
        return CollisionSnapshot(scene=deepcopy(self._scene),
            observation=deepcopy(self._source_observation),
            refresh_required=self._refresh_required)

    def request_update(self, request: CollisionUpdate):
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | request.model_dump())

    def require_entities(self, required_ids):
        required = set(required_ids).difference(self._lifecycle.retired_entity_ids, self._lifecycle.lost_entity_ids)
        self._lifecycle = self._lifecycle.model_copy(update={'required_entity_ids': tuple(sorted(required))})

    def invalidate(self, identifiers, *, physical=True):
        self._lifecycle = CollisionLifecycle.model_validate(self._lifecycle.model_dump() | {
            'invalidated_entity_ids': sorted(set(self._lifecycle.invalidated_entity_ids) | set(identifiers)),
            'changed_by_operation_ids': sorted(set(self._lifecycle.changed_by_operation_ids) | (set(identifiers) if physical else set()))})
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
        if (scene.get('mapping_strategy', {}).get('requested_scope') != self._lifecycle.requested_scope
                or scene.get('global_observation_id') != observation['observation_id']):
            raise ValueError('collision_publication_source_mismatch')
        coverage = self._verified_coverage(scene, observation)
        self._scene = deepcopy(scene)
        self._scene.update(coverage=coverage, validated_database_revision=self._database_revision)
        self._source_observation = {key: deepcopy(observation[key]) for key in
                                    ('observation_id', 'generation', 'time') if key in observation}
        self._refresh_required = not coverage['objects_complete']
        if not self._refresh_required:
            self._lifecycle = self._lifecycle.model_copy(update={
                'invalidated_entity_ids': (), 'changed_by_operation_ids': ()})
            self._initialized = True
        self._validated_capture_id = scene['observation_id'] if exclusion_state == 'selected' else None
