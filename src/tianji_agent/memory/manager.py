"""One experiment's physical facts and their versioned collision projection."""
from copy import deepcopy

from .contracts import ObjectOperation, ObjectRetirement, ProductRegistration
from .database import ObjectDatabase
from .deliveries import completed_deliveries, delivery_support
from .measurements import measurement_reference, observation_update, table_reference
from .references import bound_identity_coverage_source
from .objects import ObjectMemory, restored_object_record
from .registration import ObjectRegistrar
from .relations import ObjectHistory
from .release import release_memory_changes
from ..scene.memory import SpatialMemory


class CollisionMeasurementRequired(ValueError):
    code = 'collision_measurement_required'

    def __init__(self, frame, reasons):
        super().__init__(self.code + ':' + ','.join(sorted(reasons)))
        self.details = {'status': 'unknown', 'observation_id': frame,
                        'missing_entity_ids': sorted(reasons), 'reasons': reasons}


class MemoryManager:
    """Commit evidence before exposing it. The caller owns control flow and the task ledger."""

    def __init__(self, database=None, *, on_invalidated=None):
        self._database = database
        self._on_invalidated = on_invalidated
        self.objects = ObjectMemory()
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

    def bind_world(self, world_key):
        self._registrar.world_key = world_key
        self.synchronize()

    def synchronize(self):
        self._committed(self._database.changes_since(self.collision.database_revision))

    def _committed(self, changes):
        """Both projections consume the very same committed rows, including retirements."""
        world = self._registrar.world_key
        latest = {row['entity_id']: row['state'] for row in changes
                  if row['revision'] > self.collision.database_revision and row['state'].get('world_key') == world}
        if latest:
            self.objects.restore(tuple(restored_object_record({**state, 'id': key}) for key, state in latest.items()))
        self.collision.synchronize_database(changes, world_key=world)
        if self.collision.refresh_required and self._on_invalidated:
            self._on_invalidated()

    def active_entities(self):
        return {key: row for key, row in self.objects.entities().items() if row['status'] == 'active'}

    def reference(self, entities=None):
        if entities is not None:
            return self._database.reference(entities)
        entities = self.active_entities()
        settled = completed_deliveries(entities)
        return {**self._database.reference(entities), 'delivery_ids': sorted(settled),
                'completed_box_regions': [r for r in settled.values() if r.get('source') != 'bound_surface_release']}

    def record_delivery_observation(self, capture, assignment, *, inventory, delivery_ids, expected_revision):
        if (assignment.get('purpose') not in {'compile_task', 'initial_scene', 'locate_and_assign_instances', 'scene_identity_and_roles', 'verify_unpacking'}
                or (assignment.get('observation_id'), assignment.get('generation')) != (capture['observation_id'], capture['generation'])
                or not assignment.get('request_hash')):
            raise ValueError('delivery_identity_frame_mismatch')
        matches, removed = {}, set()
        with self._database.transaction():
            if self._database.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            entities = self.active_entities()
            events = []
            cameras = set()
            frame = capture['observation_id']
            proposals = {row.proposal_id: row for row in inventory if row.bbox}
            for group in assignment['groups']:
                identifier = group['history']
                if identifier not in delivery_ids:
                    continue
                boxes = {proposals[key].camera_id: list(proposals[key].bbox) for key in group['proposals'] if key in proposals}
                if not boxes:
                    continue
                if not boxes.keys() <= capture['views'].keys():
                    raise ValueError('delivery_identity_requires_current_camera_box')
                matches[identifier] = boxes
                if entities[identifier].get('reference_observation_id') == frame:
                    continue
                camera = '3' if '3' in boxes else next(iter(boxes))
                cameras.update(boxes)
                proposal = {'source': 'responses_scene_assignment', 'observation_id': frame,
                    'generation': capture['generation'], 'boxes': boxes, 'group_id': group['group']}
                changes = dict(reference_camera_id=camera, reference_observation_id=frame,
                    bbox=boxes[camera], identity_source=proposal['source'], registration_basis=proposal['source'],
                    visibility='visible', observation_id=frame, identity_request_hash=assignment['request_hash'],
                    current_identity_proposal=proposal)
                if group.get('position_changed'):
                    changes.update(geometry_reference=None, current_region=None, confirmed_observation_id=None,
                                   observed_support=None, transport_status='position_unconfirmed')
                events.append((identifier, 'delivery-identity:' + frame, 'delivery_identity_observed', changes,
                               {**proposal, 'entity_id': identifier, 'request_hash': assignment['request_hash']}))
            departures = assignment.get('departures', ())
            if departures:
                delivered = completed_deliveries(entities)
                seen = {g['history']: g for g in assignment['groups']}
                for row in departures:
                    key, camera = row['entity_id'], row['camera_id']
                    if key not in delivery_ids:
                        # The same verified review can be consumed again by the next graph step.
                        prior = self.objects.record(key).retirement
                        if prior and prior.observation_id == frame and prior.request_hash == assignment['request_hash']:
                            continue
                        raise ValueError('departure_requires_confirmed_delivery')
                    receipt = delivered.get(key)
                    if not receipt or key in removed or key in seen or 'NO_BIND' in seen:
                        raise ValueError('departure_identity_conflict')
                    site = delivery_support(receipt)
                    review = receipt['placement_observation']
                    if (row['event'] not in {'carried_out', 'conveyed_out'} or not row['visible_evidence'].strip()
                            or row['site_fully_visible_and_clear'] is not True or row['outside_workspace'] is not True
                            or set(capture['views']) != {'1', '2', '3'} or camera not in capture['views']
                            or receipt['generation'] != capture['generation'] or review['session_id'] != capture['session_id']
                            or review['observation_id'] == frame or review['frame_time'] >= capture['views'][camera]['capture_time']
                            or not any(p in proposals and proposals[p].camera_id == camera
                                       for p in seen.get(site, {}).get('proposals', ()))):
                        raise ValueError('departure_evidence_unconfirmed')
                    proof = ObjectRetirement(entity_id=key, reason='removed', source='openai_responses',
                        observation_id=frame, request_hash=assignment['request_hash'], action_id=receipt['release_feedback_id'])
                    evidence = {**proof.model_dump(), **row, 'capture_time_s': capture['time'],
                                'generation': capture['generation'], 'delivery_site_id': site,
                                'delivery_receipt_id': receipt['receipt_id']}
                    events.append((key, 'departure:' + frame, 'confirmed_departure',
                        {'status': 'removed', 'retirement': proof.model_dump(), 'visibility': 'unseen',
                         'current_region': None, 'observed_support': None, 'geometry_reference': None,
                         'last_visibility_evidence': evidence}, evidence))
                    removed.add(key)
                    cameras.update(capture['views'])
            if events:
                self._database.store_capture(capture, cameras)
                self._database.record_many(events)
        return matches, removed

    def record_missing_inputs(self, capture, inventory, source_state):
        missing = inventory['missing_previous_ids']
        if not missing:
            return
        evidence = {'observation_id': capture['observation_id'], 'generation': capture['generation'],
                    'capture_time': capture['time'], 'request_hash': inventory['request_hash'],
                    'reason': 'known_input_missing_from_source_survey', 'source_state': source_state}
        with self._database.transaction():
            self._database.store_capture(capture)
            self._database.record_many([(identifier, 'source-unseen:' + capture['observation_id'], 'source_input_unseen',
                {'visibility': 'unseen', 'last_visibility_evidence': evidence}, evidence) for identifier in missing])

    def commit_grounding(self, capture, grounding, **scope):
        registration = self._registrar.commit_grounding(capture, grounding, **scope)
        self.objects.observation_id = capture['observation_id']
        return registration

    def commit_observation(self, capture, observation, *, run_id, step):
        if any(observation.get(k) != capture.get(k) for k in ('observation_id', 'generation')):
            raise ValueError('observation_commit_capture_mismatch')
        if not bound_identity_coverage_source(observation):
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
        self._measurement = self._measurement_key(observation)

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

    @staticmethod
    def _measurement_key(observation):
        evidence = observation['visual_identity']['evidence']
        return (observation['generation'], observation['observation_id'],
                evidence['request_hash'], evidence['association_digest'])

    def has_measurement(self, observation):
        return (bound_identity_coverage_source(observation)
                and self._measurement == self._measurement_key(observation)
                and self.objects.observation_id == observation['observation_id'])

    def scene_input(self, observation):
        """Use one committed revision for all obstacles. Only this exposure supplies pixels."""
        self.synchronize()
        if not self.has_measurement(observation):
            raise ValueError('scene_requires_committed_responses_observation')
        active = self.active_entities()
        frame = observation['observation_id']
        samples = {obj['id']: obj for obj in observation['objects'] if obj['kind'] != 'marker'}
        if len(samples) != sum(obj['kind'] != 'marker' for obj in observation['objects']) or samples.keys() - active.keys():
            raise ValueError('collision_observation_instance_mismatch')
        current_tables = observation['demo_tables']['tables']
        if current_tables.keys() - {key for key, row in active.items() if row['kind'] == 'table'}:
            raise ValueError('collision_observation_table_mismatch')
        geometry_objects, tables, sources = [], {}, {}
        lifecycle = self.collision.lifecycle()
        moved = set(lifecycle['changed_by_operation_ids'])
        missing = {key: 'tracking_lost' for key in lifecycle['lost_entity_ids']}
        for key, row in active.items():
            if row['kind'] == 'marker':
                continue
            stored = row.get('geometry_reference')
            if not stored:
                invalidated = (row.get('last_motion_receipt') or row.get('processing_history')
                               or row.get('transport_status') == 'position_unconfirmed')
                missing[key] = 'position_invalidated' if invalidated else 'unmeasured'
                continue
            if stored['generation'] != observation['generation']:
                raise ValueError('collision_measurement_generation_mismatch:' + key)
            current = stored['observation_id'] == frame
            if key in moved:
                missing[key] = 'position_invalidated'
                continue
            if row['kind'] == 'table':
                if (key in current_tables and stored != table_reference(current_tables[key])
                        or current and key not in current_tables):
                    raise ValueError('collision_table_not_committed_to_database:' + key)
                tables[key] = stored['table']
                kind = 'cuboid'
            else:
                kind = 'cad' if row.get('asset_id') else 'obb'
                geometry = stored.get(kind)
                if (not geometry or geometry.get('instance_id') != key
                        or any(geometry.get(k) != stored[k] for k in ('observation_id', 'generation'))
                        or (kind == 'cad' and geometry['asset_id'] != row['asset_id'])):
                    raise ValueError('collision_model_binding_mismatch:' + key)
                sample = samples.get(key)
                if current != bool(sample) or (sample and stored != measurement_reference(sample, observation)):
                    raise ValueError('collision_geometry_not_committed_to_database:' + key)
                geometry_objects.append({'id': key, 'kind': row['kind'], kind: geometry,
                    **({'geometry_type': 'obb'} if kind == 'obb' else {}),
                    **{k: stored[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')}})
            proposal = row.get('current_identity_proposal') or {}
            boxes = proposal.get('boxes', {}) if proposal.get('observation_id') == frame else {}
            sources[key] = {'box_cameras': sorted(boxes),
                            'mask_cameras': sorted(k for k, v in observation['views'].items() if key in v['identity_masks']),
                            'geometry': kind, 'asset_id': row.get('asset_id'), 'asset_source': row.get('asset_source'),
                            'current': current, 'visibility': row['visibility'],
                            **{k: stored[k] for k in ('observation_id', 'generation', 'camera_id', 'capture_time_s')}}
        if missing:
            raise CollisionMeasurementRequired(frame, missing)
        required = {obj['id'] for obj in geometry_objects}
        self.collision.require_entities(required)
        primary = next(iter(tables), None)
        table_layer = {'tables': tables, 'primary_table_id': primary,
                       'source_observation_id': tables[primary]['measurement_observation_id'] if primary else frame}
        return {**observation, 'scene_entities': active, 'geometry_sources': sources,
                'geometry_objects': geometry_objects, 'demo_tables': table_layer,
                'database_revision': self.collision.database_revision}
