"""Task-local obligations, verified transfers and processing receipts."""
from collections import Counter
from copy import deepcopy

from ..core.placement import ReleaseLedgerSnapshot
from ..demo_transfer_verification import release_execution_evidence_id, valid_container_entry
from ..task_progress import TaskProgress, confirmed_task_source


class PolicyTaskProgress(TaskProgress):
    """The graph selects actions; the ledger records facts without a route policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_ids = []
        self.task_spec = None
        self.object_tasks = {}

    def configure_task(self, task_spec, selected_ids, *, object_tasks=None):
        self.task_spec = task_spec
        self.selection_order = task_spec.selection_order
        self.object_tasks = dict(object_tasks or {})
        self.input_ids = list(selected_ids)

    def claim_input(self, identifier):
        """Record responsibility for an input only when the graph selects it."""
        record = self.records[identifier]
        root = record.get('root_input_id', identifier)
        if root in self.input_ids:
            return
        if self.task_spec.scope == 'ids' and root not in self.task_spec.target_refs:
            raise ValueError('target_outside_requested_ids:' + root)
        if self.task_spec.scope == 'ids' and self.selection_order == 'explicit':
            remaining = (ref for ref in self.task_spec.target_refs if ref not in self.input_ids)
            if root != next(remaining, None):
                raise ValueError('requested_input_order_violated:' + root)
        if self.task_spec.quantity is not None and len(self.input_ids) >= self.task_spec.quantity:
            raise ValueError('requested_quantity_already_selected')
        self.input_ids.append(root)
        record['root_input_id'] = root
        self.ledger_revision += 1

    def assess_observed_membership(self, judgments):
        """Keep sensing proposals separate from the graph's task confirmation."""
        for identifier, value in judgments.items():
            if identifier not in self.records or value not in {'required', 'excluded', 'unknown'}:
                raise ValueError('invalid_observed_membership')
        for identifier, value in judgments.items():
            record = self.records[identifier]
            if record.get('candidate_membership') != value:
                record['candidate_membership'] = value
                self.ledger_revision += 1

    def transfer_index(self, identifier=None):
        # Placement layouts need an action index, not an enumerated task phase.
        return self.records.get(identifier or self.current_id, {}).get('transfer_index', 0)

    def bind_arm(self, arm):
        if arm not in {'A', 'B'} or self.current_id not in self.records:
            raise ValueError('invalid_execution_arm')
        if self.requested_arm and self.requested_arm != arm:
            raise ValueError('requested_arm_cannot_switch')
        if self.bound_arm() not in (None, arm):
            raise ValueError('single_arm_transfer_cannot_switch_arm')
        self.records[self.current_id]['execution_arm'] = arm

    def bound_arm(self):
        return self.records.get(self.current_id, {}).get('execution_arm')

    def release_snapshot(self, target_id, destination_id):
        return ReleaseLedgerSnapshot(target_id=target_id, current_id=self.current_id,
            completed_ids=tuple(self.completed_ids), record={key: deepcopy(self.records[target_id].get(key))
                for key in ('id', 'status', 'release_feedback_id')},
            bound_arm=self.bound_arm(), placement_request=deepcopy(self.placement_request(destination_id)),
            visual_progress=deepcopy(self.visual_progress()[target_id]), transfer_index=self.transfer_index(target_id))

    def select(self, source, destination_id=None):
        identifier = source['id']
        record = self.records.get(identifier)
        if record is None or self.membership.get(identifier) != 'required':
            raise ValueError('target_not_in_task_bindings')
        if record.get('status') in {'consumed', 'completed', 'deferred'}:
            raise ValueError('target_not_pending:' + identifier)
        self.claim_input(identifier)
        if record.get('transfer_index') != len(record.get('transfers', [])):
            record.pop('execution_arm', None)
        # A new transfer has a new destination and action index. Old release
        # correspondence remains historical; it must not constrain the new one.
        record.update(status='selected', destination_id=destination_id,
                      transfer_index=len(record.get('transfers', [])),
                      source_observation_id=self.observation_id)
        self.current_id = identifier
        self.ledger_revision += 1

    def complete(self, identifier, *, observation_id=None, feedback_id=None, container_entry=None):
        if not observation_id:
            raise ValueError('completion_requires_bound_delivery_evidence')
        record = self.records[identifier]
        transfers = record.setdefault('transfers', [])
        if any(row['observation_id'] == observation_id for row in transfers):
            return
        transfer = {'destination_id': record['destination_id'],
                          'destination_ref': record.get('destination_ref', record['destination_id']),
                          'transfer_index': self.transfer_index(identifier), 'arm': record.get('execution_arm'),
                          'observation_id': observation_id, 'release_feedback_id': record.get('release_feedback_id')}
        pickup = record.get('pending_pickup_source')
        if pickup is not None:
            if (pickup.get('target_id') != identifier or pickup.get('transfer_index') != transfer['transfer_index']
                    or not pickup.get('measurement_digest') or not pickup.get('observation_id')):
                raise ValueError('pickup_source_receipt_mismatch')
            transfer['pickup_source'] = record.pop('pending_pickup_source')
        if container_entry is not None:
            transfer.update(source=container_entry['source'], receipt_id=container_entry['receipt_id'])
            record['container_entry'] = deepcopy(container_entry)
            record['confirmed_observation_id'] = None
        else:
            record['confirmed_observation_id'] = observation_id
        transfers.append(transfer)
        if container_entry is not None:
            record.update(current_region=record.get('destination_ref', record['destination_id']), status='delivered')
        else:
            record.update(current_region=None, confirmed_observation_id=None, status='released')
        self.refresh_completion(identifier)
        self.current_id = None
        self.failure = None
        self.ledger_revision += 1

    def refresh_completion(self, identifier):
        record = self.records[identifier]
        if self._entity_goal_satisfied(identifier):
            record['status'] = 'completed'
            if identifier not in self.completed_ids:
                self.completed_ids.append(identifier)

    def confirm_container_transfer(self, identifier, evidence):
        """Record the target container from the bound release receipt."""

        record = self.records[identifier]
        if not valid_container_entry(evidence, identifier, record.get('destination_id'),
                                     record.get('release_feedback_id')):
            return False
        previous = record.get('container_entry')
        if previous and previous.get('release_feedback_id') == evidence['release_feedback_id']:
            return previous == evidence
        release = record.get('visual_release', {})
        if (release.get('transfer_index') != self.transfer_index(identifier)
                or release.get('destination_id') != record.get('destination_id')):
            return False
        self.complete(identifier, observation_id=evidence['observation_id'], container_entry=evidence)
        record['transport_status'] = 'confirmed'
        return True

    def _entity_goal_satisfied(self, identifier, *, require_landing=True):
        if self.task_spec is None:
            return False
        record = self.records[identifier]
        root = self.records.get(record.get('root_input_id', identifier), record)
        task = self.object_tasks.get(record.get('root_input_id', identifier), self.task_spec)
        initial = root.get('initial_source', {}).get('task_source_evidence') or {}
        expected_source = task.source_ref or initial.get('task_source_ref')
        if expected_source:
            measured = confirmed_task_source(root)
            transfers = root.get('transfers') or []
            pickup = transfers[0].get('pickup_source', {}) if transfers else {}
            if (not measured or measured.get('requested_source_id') != expected_source
                    or pickup.get('requested_source_id') != expected_source
                    or pickup.get('transfer_index') != 0 or any(pickup.get(key) != measured.get(key)
                    for key in ('target_id', 'source_id', 'relation', 'observation_id', 'generation', 'measurement_digest'))):
                return False
        landing = record.get('observed_landing') or {}
        if landing.get('status') == 'outside' and landing.get('release_feedback_id') == record.get('release_feedback_id'):
            return False
        actual = Counter(record.get('processing_history', []))
        from ..named_positions import IN_BOX
        entry = record.get('container_entry') or {}
        bound_box = valid_container_entry(entry, identifier, record.get('destination_id'), record.get('release_feedback_id'))
        box_goal = task.placement_position == IN_BOX or (bound_box and not task.placement_position and not task.placement_conditions)
        if box_goal and not bound_box:
            return False
        if task.destination_ref:
            release = entry if box_goal else (record.get('destination_visual_evidence') or {})
            if not box_goal and (release.get('status') != 'released' or not release_execution_evidence_id(release)):
                return False
            transfers = record.get('transfers') or []
            if (not transfers or release.get('target_id') != identifier
                    or release.get('destination_id') != record.get('destination_id')
                    or release.get('release_feedback_id') != record.get('release_feedback_id')):
                return False
            fields = ('arm', 'observation_id', 'release_feedback_id', 'destination_id')
            if box_goal:
                fields += ('receipt_id',)
            if any(release.get(key) != transfers[-1].get(key) for key in fields):
                return False
        if require_landing and not box_goal and task.placement_conditions:
            proofs = landing.get('condition_results', [])
            if (landing.get('source') != 'post_release_spatial_predicates' or landing.get('status') != 'inside'
                    or landing.get('target_id') != identifier or landing.get('destination_id') != record.get('destination_id')
                    or not record.get('release_feedback_id') or landing.get('release_feedback_id') != record['release_feedback_id']
                    or len(proofs) != len(task.placement_conditions)):
                return False
            for condition, proof in zip(task.placement_conditions, proofs, strict=True):
                if (proof.get('status') != 'yes' or not proof.get('measurement_digest')
                        or any(proof.get(k) != v for k, v in condition.model_dump().items())
                        or any(proof.get(k) != landing.get(k) for k in ('target_id', 'generation', 'observation_id'))):
                    return False
        elif require_landing and not box_goal and task.destination_ref:
            from ..named_positions import ON_OBJECT, TABLE_NAME
            proof = landing.get('measured_relation') or {}
            named = task.placement_position == TABLE_NAME
            required_source = 'post_release_responses_rgbd' if named else 'post_release_measured_rgbd'
            if (landing.get('status') != 'inside' or landing.get('source') != required_source
                    or landing.get('position_name') != (task.placement_position or ON_OBJECT) or landing.get('target_id') != identifier
                    or landing.get('destination_id') != record.get('destination_id') or not record.get('release_feedback_id')
                    or landing.get('release_feedback_id') != record['release_feedback_id']
                    or proof.get('status') != 'yes' or proof.get('source') != 'measured_rgbd_geometry'
                    or not proof.get('measurement_digest') or not proof.get('observation_id')
                    or proof.get('support_entity_id') != landing.get('support_entity_id')
                    or proof.get('target_id') != identifier
                    or proof.get('relation') != 'on'
                    or any(proof.get(k) != landing.get(k) for k in ('observation_id', 'generation'))
                    or named and (not landing.get('request_hash') or landing.get('selected_choice') != 'inside')):
                return False
        required = Counter(task.processing)
        return (record.get('current_region') == task.destination_ref
                and bool(record.get('confirmed_observation_id') or record.get('container_entry'))
                and all(actual[name] >= count for name, count in required.items()))

    def verified_staging(self, identifier):
        """An intermediate landing can release the next phase while final delivery remains outstanding."""
        record = self.records.get(identifier, {})
        transfers = record.get('transfers') or []
        if not transfers:
            return False
        last = transfers[-1]
        landing = record.get('observed_landing') or {}
        allowed = set(self.task_spec.allowed_intermediate_refs)
        if identifier in self.object_tasks:
            allowed.update(self.object_tasks[identifier].allowed_intermediate_refs)
        return (record.get('current_region') in allowed and last.get('destination_ref') == record['current_region']
                and last.get('transfer_index') is not None and record.get('transfer_index') == last['transfer_index']
                and landing.get('status') == 'inside' and landing.get('target_id') == identifier
                and landing.get('destination_id') == last['destination_id']
                and bool(landing.get('observation_id')) and landing['observation_id'] == record.get('confirmed_observation_id')
                and bool(last.get('release_feedback_id')) and last['release_feedback_id'] == record.get('release_feedback_id')
                and last['release_feedback_id'] == landing.get('release_feedback_id'))

    def completed_input_ids(self, *, require_landing=True):
        result = set()
        for identifier in self.input_ids:
            current = identifier
            visited = set()
            while current in self.records and self.records[current].get('output_entity_id'):
                if current in visited:
                    raise ValueError('cyclic_entity_lineage')
                visited.add(current)
                current = self.records[current]['output_entity_id']
            if current in self.records and self._entity_goal_satisfied(current, require_landing=require_landing):
                result.add(identifier)
        return result

    def current_geometry_ids(self, registered_ids):
        """Select current CAD measurements needed by outstanding transfers and their bound regions."""
        task = self.task_spec
        if task is None:
            return set()
        completed = self.completed_input_ids()
        if task.scope == 'ids':
            pending = set(task.target_refs) - completed
        elif task.quantity is not None and len(completed) >= task.quantity:
            return set()
        else:
            pending = {i for i in registered_ids if self.membership.get(i) != 'excluded'} - completed
            pending.update(set(self.input_ids) - completed)
        required = set(pending)
        for identifier in pending:
            spec = self.object_tasks.get(identifier, task)
            required.update(v for v in (spec.source_ref, spec.destination_ref, spec.work_area_ref) if v)
        for identifier, record in self.records.items():
            if record.get('root_input_id') in pending and record.get('input_entity_id'):
                required.add(identifier)
        return required

    def register_product(self, product):
        identifier, source_id = product['id'], product['input_entity_id']
        source = self.records[source_id]
        if identifier == source_id:
            raise ValueError('processing_output_requires_distinct_identity')
        if identifier in self.records:
            existing = self.records[identifier]
            if all(existing.get(key) == product.get(key) for key in
                   ('creation_evidence', 'input_entity_id', 'process_id', 'processing_skill')):
                return
            raise ValueError('product_identity_already_bound')
        if source.get('output_entity_id') or source.get('status') in {'consumed', 'completed'}:
            raise ValueError('processing_input_already_consumed')
        evidence = product.get('creation_evidence', {})
        if not all(evidence.get(key) for key in ('observation_id', 'request_hash', 'action_id')):
            raise ValueError('product_requires_confirmed_creation_evidence')
        skill = product['processing_skill']
        self.records[identifier] = {**deepcopy(product), 'status': 'observed',
            'execution_rank': source.get('execution_rank'),
            'root_input_id': source.get('root_input_id', source_id),
            'current_region': product.get('current_region') or product.get('observed_support', {}).get('support_entity_id'),
            'processing_history': [*source.get('processing_history', []), skill],
            'initial_source': {'identity_source': 'confirmed_process_output',
                               'measurement_observation_id': evidence['observation_id']}}
        source.update(status='consumed', output_entity_id=identifier)
        self.membership[source_id] = 'excluded'
        self.membership[identifier] = 'required'
        self.current_id = None
        self.ledger_revision += 1

    def snapshot(self):
        result = super().snapshot()
        result.update(
            object_tasks={key: value.model_dump(mode='json') for key, value in self.object_tasks.items()},
            completed_input_ids=sorted(self.completed_input_ids()), selected_input_ids=list(self.input_ids),
            objects=deepcopy(list(self.records.values())),
            product_ids=[key for key, row in self.records.items() if row.get('input_entity_id')])
        return result
