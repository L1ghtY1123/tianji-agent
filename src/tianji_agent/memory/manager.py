"""One experiment's physical facts and their versioned collision projection."""
from copy import deepcopy

from .contracts import (
    CollisionLifecycle, DeliveryObservation, ObjectOperation, ProductRegistration, RegistrationFrame,
)
from .database import ObjectDatabase
from .deliveries import delivery_events
from .measurements import (
    GeometryState, collision_inventory, collision_models, measurement_reference, observation_update, table_reference,
)
from .objects import ObjectMemory, restored_object_record
from .registration import ObjectRegistrar
from .relations import ObjectHistory
from .release import release_memory_changes
from .spatial import SpatialMemory


class MemoryManager:
    """Commit evidence before exposing it. The caller owns control flow and the task ledger."""

    def __init__(self, database=None, *, on_invalidated=None):
        self._database = database
        self._on_invalidated = on_invalidated
        self.objects = ObjectMemory()
        self._geometry = GeometryState()
        self._measurement = None
        self.collision = SpatialMemory()
        self._registrar = ObjectRegistrar(database)
        self.history = ObjectHistory(database)
        if database is not None:
            database.subscribe(self._committed)

    @classmethod
    def open(cls, directory, run_id, *, on_invalidated):
        return cls(ObjectDatabase(directory / run_id / 'object-memory.sqlite3'), on_invalidated=on_invalidated)

    @property
    def opened(self):
        return self._database is not None

    @property
    def revision(self):
        return self._database.revision

    @property
    def geometry_revision(self):
        return self._geometry.revision

    @property
    def invalidated_pose_ids(self):
        """Positions that cannot seed remeasurement, even if a conservative obstacle exists."""
        return frozenset(self._geometry.moved)

    def collision_gaps(self, generation):
        """Check the same committed inventory as scene_input without granting motion."""
        self.synchronize()
        _, missing = collision_inventory(self.objects.entities(), self._geometry, generation=generation)
        return missing

    def bind_world(self, world_key):
        self._registrar.world_key = world_key
        self.synchronize()

    def synchronize(self):
        self._committed(self._database.changes_since(self._geometry.database_revision))

    def _committed(self, changes):
        """Both projections consume the very same committed rows, including retirements."""
        world = self._registrar.world_key
        latest = {row['entity_id']: row['state'] for row in changes
                  if row['revision'] > self._geometry.database_revision and row['state'].get('world_key') == world}
        if latest:
            self.objects.restore(tuple(restored_object_record({**state, 'id': key}) for key, state in latest.items()))
        changed = self._geometry.apply(changes, world_key=world)
        self.collision.synchronize(self._geometry.database_revision, changed)
        if changed and self._on_invalidated:
            self._on_invalidated()

    def invalidate_position(self, identifier):
        """A failed pickup can displace the item without providing a new measurement."""
        self._geometry.moved.add(identifier)
        self._geometry.revision += 1
        self.collision.invalidate([identifier])
        if self._on_invalidated:
            self._on_invalidated()

    def active_entities(self):
        return {key: row for key, row in self.objects.entities().items() if row['status'] == 'active'}

    def reference(self, entities=None):
        return self._database.reference(self.active_entities() if entities is None else entities)

    def record_delivery_observation(self, capture, review: DeliveryObservation, *, expected_revision):
        if ((review.observation_id, review.generation) != (capture['observation_id'], capture['generation'])
                or not review.request_hash or not review.source or not review.identity_source):
            raise ValueError('delivery_identity_frame_mismatch')
        with self._database.transaction():
            if self._database.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            events, cameras, matches, removed = delivery_events(capture, review, self.objects)
            if events:
                self._database.store_capture(capture, cameras)
                self._database.record_many(events)
        return matches, removed

    def record_missing_inputs(self, capture, missing, request_hash, source_state):
        if not missing:
            return
        evidence = {'observation_id': capture['observation_id'], 'generation': capture['generation'],
                    'capture_time': capture['time'], 'request_hash': request_hash,
                    'reason': 'known_input_missing_from_source_survey', 'source_state': source_state}
        with self._database.transaction():
            self._database.store_capture(capture)
            self._database.record_many([(identifier, 'source-unseen:' + capture['observation_id'], 'source_input_unseen',
                {'visibility': 'unseen', 'last_visibility_evidence': evidence}, evidence) for identifier in missing])

    def commit_grounding(self, capture, frame: RegistrationFrame, *, expected_revision, searched_ids=None):
        registration = self._registrar.commit_grounding(capture, frame, expected_revision=expected_revision,
                                                        searched_ids=searched_ids)
        self.objects.observation_id = capture['observation_id']
        return registration

    def commit_observation(self, capture, observation, *, run_id, step):
        if any(observation.get(k) != capture.get(k) for k in ('observation_id', 'generation')):
            raise ValueError('observation_commit_capture_mismatch')
        if self._measurement_key(observation) is None:
            raise ValueError('scene_responses_evidence_required')
        update = observation_update(observation, self.objects.entities())
        proposed = deepcopy(self.objects)
        proposed.observe(update)
        surveyed = set(update.searched_ids) if update.searched_ids is not None else None
        event = run_id + ':' + step['invocation_id'] + ':observation'
        evidence = {'run_id': run_id, 'observation_id': update.observation_id,
                    'status': 'success', 'step': step}
        # Keep the existing archive event name. Only an accepted measurement enters this path.
        events = [(key, event, 'observe_scene', proposed.record(key).model_dump(mode='json', exclude={'id'}), evidence)
                  for key, row in proposed.entities().items()
                  if row['status'] == 'active' and (surveyed is None or key in surveyed)]
        self._database.commit_observation(capture, observation, events)
        self.objects.observation_id = update.observation_id
        key = self._measurement_key(observation)
        # A new head exposure changes anonymous occupancy even when every named object is occluded.
        if key != self._measurement and not self.collision.refresh_required:
            self.collision.invalidate()
            if self._on_invalidated:
                self._on_invalidated()
        self._measurement = deepcopy(key)
        return update.visible_ids

    def record_operation(self, operation: ObjectOperation):
        proposed = deepcopy(self.objects)
        proposed.record_operation(operation)
        record = proposed.record(operation.entity_id)
        self._database.record(record.id, operation.event_key, operation.kind,
                              record.model_dump(mode='json', exclude={'id'}), operation.evidence)
        if operation.kind == 'grasp_verified':
            self.collision.mark_carried(record.id)

    def record_release(self, execution, attempt, result, *, review=None):
        target = execution['target_id']
        entity = self.objects.record(target).model_dump(mode='json', exclude_none=True)
        changes = release_memory_changes(entity, execution, attempt, result)
        if not changes:
            return
        frame = result['visual_evidence']['observation_id']
        if review is None:
            operation = ObjectOperation(entity_id=target, event_key=frame + ':opening',
                kind='release_feedback', observation_id=frame, evidence=result['visual_evidence'], **changes)
        else:
            receipt = result.get('container_entry') or result['surface_release']
            for transfer in changes['transfers']:
                transfer['release_motion_time_s'] = receipt['opening_feedback']['release_feedback_time']
            operation = ObjectOperation(entity_id=target, event_key=frame + ':delivery',
                kind='placement_confirmed', observation_id=review['observation_id'],
                evidence={**review, 'receipt_id': receipt['receipt_id'],
                          'verification_basis': receipt['verification_basis']}, **changes)
        self.record_operation(operation)

    def register_product(self, capture, registration: ProductRegistration):
        evidence = registration.attributes['creation_evidence']
        if any(evidence[k] != capture[k] for k in ('observation_id', 'generation')):
            raise ValueError('product_reference_measurement_mismatch')
        with self._database.transaction():
            self._database.store_capture(capture)
            return self._database.register_product(registration.event_key, registration.attributes)

    def _measurement_key(self, observation):
        identity = observation.get('identity_binding') or {}
        if (not identity.get('request_hash') or not identity.get('association_digest')
                or identity['request_hash'] != observation.get('mapping_request_hash')
                or identity['observation_id'] != observation['observation_id']
                or identity['generation'] != observation['generation']):
            return None
        # Regions can be bound later. Physical instance IDs and the committed association cannot change.
        instances = sorted(o['id'] for o in observation['objects'] if o['kind'] != 'marker')
        return self._geometry.revision, identity, instances

    def has_measurement(self, observation):
        return (self._measurement is not None and self._measurement == self._measurement_key(observation)
                and self.objects.observation_id == observation['observation_id'])

    def has_mapping_input(self, observation):
        """A sensor-only exposure may read committed geometry but cannot supply new measurements."""
        if not observation.get('capture_only'):
            return self.has_measurement(observation)
        return bool(self._geometry.latest and observation.get('mapping_request_hash')
                    and not observation.get('identity_binding') and not observation.get('objects')
                    and not observation.get('demo_tables') and set(observation['views']) == {'1', '2', '3'}
                    and all(not v.get('identity_masks') and not v.get('instance_masks')
                            for v in observation['views'].values()))

    def scene_input(self, observation, *, missing_evidence=None):
        """Use one committed revision for all obstacles. Only this exposure supplies pixels."""
        self.synchronize()
        if not self.has_mapping_input(observation):
            raise ValueError('scene_update_input_unconfirmed')
        revision = self._geometry.database_revision
        records = self.objects.entities()
        active = {key for key, row in records.items() if row['status'] == 'active'}
        frame = observation['observation_id']
        samples = {obj['id']: obj for obj in observation['objects'] if obj['kind'] != 'marker'}
        if len(samples) != sum(obj['kind'] != 'marker' for obj in observation['objects']) or samples.keys() - active:
            raise ValueError('collision_observation_instance_mismatch')
        current_tables = {} if observation.get('capture_only') else observation['demo_tables']['tables']
        if current_tables.keys() - {key for key in active if records[key]['kind'] == 'table'}:
            raise ValueError('collision_observation_table_mismatch')
        models = collision_models(records, self._geometry, frame=frame, generation=observation['generation'],
                                  missing_evidence=missing_evidence)
        for key, source in models['geometry_sources'].items():
            source['mask_cameras'] = sorted(k for k, v in observation['views'].items() if key in v.get('identity_masks', {}))
            stored = records[key].get('geometry_reference')
            if source['geometry'] == 'cuboid':
                if (key in current_tables and stored != table_reference(current_tables[key])
                        or source['current'] and key not in current_tables):
                    raise ValueError('collision_table_not_committed_to_database:' + key)
            else:
                sample = samples.get(key)
                if source['current'] != bool(sample) or (sample and stored != measurement_reference(sample, observation)):
                    raise ValueError('collision_geometry_not_committed_to_database:' + key)
        lifecycle = CollisionLifecycle(
            required_entity_ids=sorted(obj['id'] for obj in models['geometry_objects']),
            retired_entity_ids=sorted(self._geometry.retired))
        return {**observation, **models, 'scene_entities': records, 'database_revision': revision,
                'mapping_lifecycle': lifecycle.model_dump(mode='json', exclude_none=True)}
