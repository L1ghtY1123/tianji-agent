"""Published collision scene and its source, version and validity state."""
from copy import deepcopy

from ..algorithm_clients.errors import AlgorithmError
from ..geometry.collision import matches_geometry, require_published_obb
from .contracts import CollisionSnapshot


class SpatialMemory:
    def __init__(self):
        self._scene: dict = {}
        self._initialized = False
        self._refresh_required = False
        self._validated_capture_id: str | None = None
        self._invalidated_ids = set()
        self._database_revision = 0

    @property
    def invalidated_ids(self):
        return frozenset(self._invalidated_ids)

    def synchronize(self, revision, changed):
        """Keep build provenance immutable across commits that leave the geometry unchanged."""
        self._database_revision = revision
        if changed:
            self.invalidate(changed)
        elif self._scene and not self.refresh_required:
            self._scene['validated_database_revision'] = revision

    def mark_carried(self, identifier):
        """The verified pick invalidates the object's former static location."""
        record = self._scene.get('object_layers', {}).get('entities', {}).get(identifier)
        if not record or self._scene.get('target_id') != identifier or record.get('status') != 'observed':
            self.invalidate([identifier])
            return
        record.update(status='carried', database_revision=self._database_revision)
        self._invalidated_ids.discard(identifier)
        self._refresh_required = (self._scene.get('coverage', {}).get('objects_complete') is not True
                                  or bool(self._invalidated_ids))
        if not self._refresh_required:
            self._scene['validated_database_revision'] = self._database_revision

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
                    and scene.get('validated_database_revision') == self._database_revision
                    and scene.get('coverage', {}).get('objects_complete') is True)

    def _measurement_current(self, observation):
        scene = self._scene
        entities = scene.get('object_layers', {}).get('entities', {})
        return bool(self.motion_scene_ready(observation.get('generation'))
                    and scene.get('request_hash')
                    and scene['request_hash'] == observation.get('mapping_request_hash')
                    and scene.get('mapping_world') == observation.get('mapping_world')
                    and scene.get('observation_id') == observation.get('observation_id')
                    and scene.get('mapping_strategy', {}).get('requested_scope') == 'global'
                    and not scene.get('disabled_obstacle_names')
                    and not any(row.get('status') == 'carried' for row in entities.values()))

    def instance_scene_ready(self, observation, *, target_id=None):
        """Only a publication for this measured frame can supply a target or motion."""
        if not observation or not self._measurement_current(observation):
            return False
        scene = self._scene
        frame = observation.get('observation_id')
        if not frame or scene.get('global_observation_id') != frame:
            return False
        if target_id is None:
            return scene.get('exclusion_state') == 'observation'
        record = scene.get('object_layers', {}).get('entities', {}).get(target_id, {})
        return (not observation.get('return_motion') and scene.get('exclusion_state') == 'selected'
                and scene.get('target_id') == target_id
                and record.get('status') == 'observed' and record.get('last_observation_id') == frame)

    def mapping_operation(self, observation, *, exclusion_state, target_id):
        """Choose the service operation from the bound measurement, never from a graph hint."""
        scene = self._scene
        if not observation.get('mapping_request_hash'):
            raise ValueError('scene_update_input_unconfirmed')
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

        if observation['database_revision'] != self._database_revision:
            raise ValueError('collision_database_revision_changed')
        frame = observation['observation_id']
        if set(observation.get('views', {})) != {'1', '2', '3'}:
            raise ValueError('scene_update_requires_rgbd_triplet')
        if observation.get('capture_only'):
            if target_id or any(s['current'] for s in observation['geometry_sources'].values()):
                raise ValueError('return_survey_binding_unavailable')
            return 'global', 'fresh_rgbd_without_measurement'
        if not scene:
            return 'global', 'initial_measurement'
        if scene.get('global_observation_id') != frame:
            return 'global', 'new_instance_measurement'
        if not self._measurement_current(observation):
            return 'global', 'publication_invalid_or_incomplete'
        coverage = self._verified_coverage(scene, observation, source_revision=scene['database_revision'])
        if not coverage['objects_complete']:
            return 'global', 'publication_invalid_or_incomplete'
        if exclusion_state == 'selected':
            target = scene['object_layers']['entities'].get(target_id, {})
            if target.get('status') != 'observed' or target.get('last_observation_id') != frame:
                return 'global', 'target_requires_measurement'
            if scene.get('exclusion_state') == 'observation':
                return 'select', 'target_measured_in_observation_map'
        if scene.get('exclusion_state') == exclusion_state and scene.get('target_id') == target_id:
            return 'reuse', 'same_measurement_layers_and_binding'
        return 'global', 'scene_binding_changed'

    def _verified_coverage(self, scene, observation, *, source_revision):
        """Match every enabled layer to the exact database snapshot sent for this exposure."""
        bounds = scene.get('collision_layer_bounds', {})
        if (any(bounds.get(key) != scene[key] for key in ('scene_token', 'observation_id', 'generation'))
                or scene.get('database_revision') != source_revision
                or scene.get('request_hash') != observation['mapping_request_hash']):
            raise ValueError('collision_publication_source_mismatch')
        coverage = scene.get('coverage', {})
        layers = bounds.get('layers', {})
        published = scene['object_layers']
        records = published['entities']
        lifecycle = observation['mapping_lifecycle']
        required = set(lifecycle['required_entity_ids'])
        tables = observation['demo_tables']['tables']
        references = {obj['id']: obj for obj in observation['geometry_objects']}
        references.update({key: {**observation['geometry_sources'][key], 'table': table}
                           for key, table in tables.items()})
        expected = {'semantic_instance::' + key: key for key in required}
        expected.update({'semantic_table::' + key: key for key in tables})
        active = set(scene.get('collision_object_ids', ()))
        if (scene.get('declared_geometry_ids') != sorted(required)
                or set(published['required_entity_ids']) != required
                or set(published['retired_entity_ids']) != set(lifecycle['retired_entity_ids'])
                or set(published['lost_entity_ids']) != set(lifecycle['lost_entity_ids'])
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
            reference = references[key]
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
        mapping = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        if (scene.get('unlisted_depth_policy') != 'head_depth_anonymous_tsdf_esdf'
                or mapping.get('observation_id') != observation['observation_id']
                or mapping.get('camera_ids') != ['3'] or mapping.get('integrated') is not True):
            raise AlgorithmError('planner_did_not_confirm_declared_geometry_policy')
        if (mapping.get('historical_cells_retained') is not False
                or mapping.get('depth_filter') != 'robot_and_registered_models'
                or mapping.get('esdf_update') != 'recompute_from_current_head_tsdf'
                or not mapping.get('head_depth_pixels', {}).get('valid_in_workspace')):
            raise AlgorithmError('return_geometry_unconfirmed', code='return_geometry_unconfirmed',
                details={'observation_id': observation['observation_id'], 'head_depth_pixels': mapping.get('head_depth_pixels')})
        if observation.get('capture_only') and (
                mapping['head_depth_pixels'].get('assigned_to_models') != 0
                or not mapping['head_depth_pixels'].get('anonymous')
                or mapping.get('cleared_tsdf_cells_by_model') != {}):
            raise ValueError('return_depth_ownership_unconfirmed')
        workspace = (head.get('enabled') is True and head.get('kind') == 'voxel'
                     and head.get('geometry_source') == 'workspace_tsdf_esdf'
                     and head.get('camera_ids') == ['3']
                     and head.get('observation_id') == observation['observation_id']
                     and head.get('generation') == observation['generation']
                     and head.get('capture_time_s') == observation['views']['3']['capture_time'])
        return {**coverage, 'missing_entity_ids': sorted(missing), 'stale_entity_ids': sorted(stale),
                'workspace_environment_enabled': workspace,
                'verified_entity_ids': sorted(set(expected.values()) - missing - stale),
                'objects_complete': coverage.get('objects_complete') is True and workspace and not missing and not stale}

    def collision_snapshot(self, observation):
        ready = self.instance_scene_ready(observation)
        return CollisionSnapshot(ready=ready, refresh_required=self.refresh_required,
            mapped_entity_ids=self._scene['coverage']['verified_entity_ids'] if ready else ())

    def invalidate(self, identifiers=()):
        self._invalidated_ids.update(identifiers)
        self._refresh_required = True

    def accept_publication(self, scene, observation, *, target_id, source_token=None):
        """Accept a global build or a rebind of the exact scene checked before the RPC."""
        revision = observation['database_revision']
        if revision != self._database_revision:
            raise ValueError('collision_database_revision_changed')
        if (scene.get('ok') is not True or 'target_id' not in scene
                or scene.get('observation_id') != observation['observation_id']
                or scene.get('generation') != observation['generation'] or not scene.get('scene_token')
                or scene.get('mapping_world') != observation['mapping_world']
                or scene.get('exclusion_state') != ('selected' if target_id else 'observation')
                or scene.get('target_id') != target_id
                or scene.get('mapping_strategy', {}).get('requested_scope') != 'global'
                or scene.get('global_observation_id') != observation['observation_id']):
            raise ValueError('collision_publication_source_mismatch')
        source_revision = revision
        if source_token is not None:
            if (not target_id or scene.get('layer_evidence', {}).get('operation') != 'select'
                    or self._scene.get('scene_token') != source_token or scene['scene_token'] == source_token
                    or self._scene.get('exclusion_state') != 'observation'
                    or self._scene.get('validated_database_revision') != revision):
                raise ValueError('collision_selection_source_changed')
            source_revision = self._scene['database_revision']
        coverage = self._verified_coverage(scene, observation, source_revision=source_revision)
        if not coverage['objects_complete']:
            return coverage
        if target_id:
            target = next(obj for obj in observation['geometry_objects'] if obj['id'] == target_id)
            if target.get('obb'):
                require_published_obb(scene, target['obb'])
        # A selection reply updates the binding and keeps the original sensor diagnostics.
        self._scene = deepcopy(scene if source_token is None else {**self._scene, **scene})
        self._scene.update(coverage=coverage, validated_database_revision=revision)
        self._invalidated_ids.clear()
        self._refresh_required = False
        self._initialized = True
        self._validated_capture_id = scene['observation_id'] if target_id else None
        return coverage
