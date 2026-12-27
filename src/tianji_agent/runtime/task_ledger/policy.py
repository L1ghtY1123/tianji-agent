"""Task-local obligations, verified transfers and processing receipts."""
from collections import Counter
from copy import deepcopy

from ...workcell.unpack import valid_product_creation
from ...task_graph.placement import ReleaseLedgerSnapshot
from ...robot.transfer_receipts import confirmed_region, valid_delivery_receipt
from .progress import TaskProgress, confirmed_task_source


class PolicyTaskProgress(TaskProgress):
    """The graph selects actions; the ledger records facts without a route policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_ids = []
        self.task_spec = None
        self.task1_required = False
        self.task1_input_ids = set()
        self.object_tasks = {}
        self.phase_history = []
        self.sequence_task = None

    def configure_task(self, task_spec, selected_ids, *, object_tasks=None):
        self.task_spec = task_spec
        self.selection_order = task_spec.selection_order
        self.object_tasks = dict(object_tasks or {})
        self.input_ids = list(selected_ids)

    def review_context(self, target=None, *, destination=None, processing=None):
        """Separate committed history from the active and still-requested goals."""
        phase = len(self.phase_history) + 1
        sequence = self.sequence_task or self.task_spec
        settled = self.completed_input_ids()
        confirmed = {
            'earlier_phases': [{'phase': p['phase'], 'clause': p['clause'],
                'placed_in_order': [item['entity_id'] for item in p['placements']]} for p in self.phase_history],
            'completed_inputs': [i for i in self.input_ids if i in settled],
            'completed_in_order': list(self.completed_ids),
            'destinations_by_id': {i: [t['destination_id'] for t in r['transfers']]
                                   for i, r in self.records.items() if r.get('transfers')},
            'products_by_input': {i: r['output_entity_id'] for i, r in self.records.items() if r.get('output_entity_id')},
        }
        fields = {'target_selector', 'source_ref', 'work_area_ref', 'processing', 'destination_ref',
                  'placement_quote', 'placement_conditions', 'allowed_intermediate_refs', 'completion_conditions'}
        result = {'phase': phase, 'confirmed': {k: v for k, v in confirmed.items() if v}}
        input_id = None
        if target:
            record = self.records[target]
            input_id = record.get('root_input_id') or target
            goal = self.object_tasks.get(input_id, self.task_spec)
            remaining = Counter(goal.processing) - Counter(record.get('processing_history', ()))
            if processing:
                remaining -= Counter([processing])
            pending = {}
            if remaining:
                pending['processing'] = list(remaining.elements())
            if goal.destination_ref and (remaining or destination != goal.destination_ref):
                pending['destination_id'] = goal.destination_ref
            result.update(input_id=input_id, input_goal=goal.model_dump(mode='json', include=fields, exclude_none=True),
                          outstanding_if_verified=pending)
        if self.object_tasks:
            result['other_pending_goals'] = {i: task.model_dump(mode='json', include=fields, exclude_none=True)
                for i, task in self.object_tasks.items() if i != input_id and i not in settled}
        if phase <= len(sequence.then_transfers):
            result['later_transfers'] = [step.model_dump(mode='json', exclude={'placement_pose_requests'})
                                         for step in sequence.then_transfers[phase - 1:]]
        return result

    def phase_placements(self, history, *, run_id):
        receipts = {i: self.records[i]['transfers'][-1] for i in self.completed_input_ids()}
        after = self.phase_history[-1]['placements'][-1]['sequence'] if self.phase_history else 0
        return history.confirmed_placements(receipts, run_id=run_id, after=after)

    def next_transfer(self, physical_history, phase, source_empty, *, run_id, entities):
        """Close a phase against its actual receipts before binding the next input."""
        spec = self.task_spec
        root = self.sequence_task or spec
        if phase != len(self.phase_history) + 2 or phase > len(root.then_transfers) + 1:
            raise ValueError('transfer_phase_out_of_order')
        done = self.completed_input_ids()
        if (not done or done != set(self.input_ids)
                or spec.scope == 'ids' and done != set(spec.target_refs)
                or spec.quantity is not None and len(done) != spec.quantity
                or spec.scope == 'all' and not source_empty):
            raise ValueError('transfer_phase_unfinished')
        placements = self.phase_placements(physical_history, run_id=run_id)
        closed = {'phase': phase - 1, 'scope': spec.scope, 'source_empty': source_empty,
                  'placements': placements, 'clause': spec.placement_quote}
        history = [*self.phase_history, closed]
        step = root.then_transfers[phase - 2]
        target = step.target
        if not isinstance(target, str):
            choices = history[target.phase - 1]['placements']
            if target.ordinal > len(choices):
                raise ValueError('transfer_event_unknown')
            match = choices[target.ordinal - 1 if target.ordinal > 0 else -1]
            closed['event'] = {**target.model_dump(), **match}
            target = match['entity_id']
        closed['next_id'] = target
        task = root.transfer_task(step, target)
        progress = PolicyTaskProgress(task.instruction, 'single', self.requested_arm)
        progress.configure_task(task, [])
        progress.sequence_task = root
        progress.phase_history = history
        progress.ledger_revision = self.ledger_revision + 1
        progress.register_entities(entities, {target: 'required'})
        if target not in progress.records:
            raise ValueError('transfer_target_unavailable')
        return progress

    def check_transfer(self, skill, target, destination=None):
        """Validate the calling graph against the frozen order, including recovery calls."""
        if not self.phase_history and not self.task_spec.then_transfers:
            return
        if self.phase_history:
            proof = self.phase_history[-1]
            if (proof['next_id'] != target or self.task_spec.target_refs != (target,)
                    or proof.get('event', {}).get('entity_id', target) != target):
                raise ValueError('transfer_event_target_conflict')
        elif self.task_spec.scope == 'ids' and target not in self.task_spec.target_refs:
            raise ValueError('transfer_first_target_conflict')
        if self.membership.get(target) != 'required':
            raise ValueError('transfer_target_not_required')
        if skill in {'execute_grasp', 'execute_place'} and self.current_id != target:
            raise ValueError('transfer_input_not_selected')
        if skill != 'identify_target' and destination != self.task_spec.destination_ref:
            raise ValueError('transfer_destination_conflict')

    def claim_input(self, identifier):
        """Record responsibility for an input only when the graph selects it."""
        record = self.records[identifier]
        root = record.get('root_input_id', identifier)
        if root in self.input_ids:
            return
        unfinished = set(self.input_ids) - self.completed_input_ids()
        if unfinished:
            staged = (self.task_spec.scope == 'ids' and 'vla_unpack' not in self.task_spec.processing
                      and all(self.verified_staging(i) for i in unfinished))
            if not staged:
                raise ValueError('selected_input_unfinished:' + ','.join(sorted(unfinished)))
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

    def record_survey(self, entities, observation_id, visible_ids, searched_ids, membership):
        """Update only task obligations after physical observation commit."""
        self.register_entities(entities)
        self.observe(visible_ids, observation_id, searched_ids=searched_ids)
        self.assess_observed_membership({k: v for k, v in membership.items() if k in self.records})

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

    def select(self, identifier, destination_id=None):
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

    def complete(self, identifier, *, observation_id=None, feedback_id=None, receipt=None):
        if not receipt or not observation_id or observation_id != receipt.get('observation_id'):
            raise ValueError('completion_requires_bound_delivery_evidence')
        record = self.records[identifier]
        transfers = record.setdefault('transfers', [])
        for previous in transfers:
            if previous['observation_id'] == observation_id:
                if previous.get('receipt_id') != receipt.get('receipt_id'):
                    raise ValueError('conflicting_delivery_receipt')
                return
        transfer = {'destination_id': record['destination_id'],
                          'destination_ref': record.get('destination_ref', record['destination_id']),
                          'transfer_index': self.transfer_index(identifier), 'arm': record.get('execution_arm'),
                          'observation_id': observation_id, 'release_feedback_id': record.get('release_feedback_id')}
        if 'pending_pickup_event' in record:
            transfer['pickup_event'] = record.pop('pending_pickup_event')
        pickup = record.get('pending_pickup_source')
        if pickup is not None:
            if (pickup.get('target_id') != identifier or pickup.get('transfer_index') != transfer['transfer_index']
                    or not pickup.get('measurement_digest') or not pickup.get('observation_id')):
                raise ValueError('pickup_source_receipt_mismatch')
            transfer['pickup_source'] = record.pop('pending_pickup_source')
        if 'recovery_pickup_source' in record:
            transfer['recovery_pickup_source'] = record.pop('recovery_pickup_source')
        field = 'container_entry' if receipt['source'] == 'bound_container_release' else 'surface_release'
        transfer.update(source=receipt['source'], receipt_id=receipt['receipt_id'])
        if record.get('placement_goal'):
            transfer['placement_goal'] = deepcopy(record['placement_goal'])
        record[field] = deepcopy(receipt)
        transfers.append(transfer)
        observed_frame = (receipt.get('placement_observation') or {}).get('observation_id')
        transfer.update(verification_basis=receipt.get('verification_basis'), placement_observation_id=observed_frame)
        record.update(current_region=confirmed_region(receipt, transfer['destination_ref']) if observed_frame else None,
                      confirmed_observation_id=observed_frame, status='delivered')
        self.refresh_completion(identifier)
        # Keep the staged input selected until preparation consumes this handoff.
        task = self.object_tasks.get(identifier, self.task_spec)
        if not (task.processing and task.work_area_ref == record['destination_id'] and not record.get('input_entity_id')):
            self.current_id = None
        self.failure = None
        self.ledger_revision += 1

    def refresh_completion(self, identifier):
        record = self.records[identifier]
        if self._entity_goal_satisfied(identifier):
            record['status'] = 'completed'
            if identifier not in self.completed_ids:
                self.completed_ids.append(identifier)

    def uses_task1(self, identifier):
        if self.object_tasks:
            return identifier in self.task1_input_ids
        return self.task1_required and not self.records.get(identifier, {}).get('input_entity_id')

    def confirm_delivery(self, identifier, evidence):
        """Record one transfer per distinct, verified release."""

        record = self.records[identifier]
        if not valid_delivery_receipt(evidence, identifier, record.get('destination_id'), record.get('release_feedback_id')):
            return False
        previous = self.delivery_for(record)
        if previous and previous.get('release_feedback_id') == evidence['release_feedback_id']:
            return previous == evidence
        release = record.get('visual_release', {})
        if (release.get('transfer_index') != self.transfer_index(identifier)
                or release.get('destination_id') != record.get('destination_id')):
            return False
        self.complete(identifier, observation_id=evidence['observation_id'], receipt=evidence)
        record['transport_status'] = 'confirmed'
        release['confirmed_observation_id'] = record['confirmed_observation_id']
        return True

    @staticmethod
    def delivery_for(record):
        transfers = record.get('transfers') or []
        if transfers:
            last = transfers[-1]
            field = 'container_entry' if last.get('source') == 'bound_container_release' else 'surface_release'
            receipt = record.get(field) or {}
            if last.get('receipt_id') and last['receipt_id'] == receipt.get('receipt_id'):
                return receipt
        return {}

    def _entity_goal_satisfied(self, identifier):
        if self.task_spec is None:
            return False
        record = self.records[identifier]
        root = self.records.get(record.get('root_input_id', identifier), record)
        task = self.object_tasks.get(record.get('root_input_id', identifier), self.task_spec)
        initial = root.get('initial_source', {}).get('task_source_evidence') or {}
        transfers = root.get('transfers') or []
        if task.pickup_event:
            proof = transfers[-1].get('pickup_event', {}) if transfers else {}
            if (proof.get('request') != task.pickup_event.model_dump()
                    or (proof.get('match') or {}).get('entity_id') != root['id']):
                return False
        # An owned pickup after a staging transfer checks its own source, not the first one.
        expected_source = task.source_ref or initial.get('task_source_ref')
        if len(transfers) > 1 and root['id'] in self.object_tasks:
            pickup = transfers[-1].get('pickup_source', {})
            if task.source_ref and (pickup.get('requested_source_id') != task.source_ref
                    or pickup.get('transfer_index') != transfers[-1]['transfer_index']):
                return False
            expected_source = initial.get('task_source_ref')
        if expected_source:
            measured = confirmed_task_source(root)
            if not measured or measured.get('requested_source_id') != expected_source:
                return False
            if transfers:
                proof = transfers[0].get('pickup_source', {})
                if proof.get('transfer_index') != 0:
                    return False
            else:
                creation = record.get('creation_evidence') or {}
                if (task.work_area_ref or not valid_product_creation(creation, root['id'], record.get('process_id'))
                        or creation.get('output_entity_id') != identifier):
                    return False
                proof = creation.get('observed_input') or {}
            if any(proof.get(key) != measured.get(key) for key in (
                    'target_id', 'requested_source_id', 'source_id', 'relation', 'observation_id', 'generation', 'measurement_digest')):
                return False
        actual = Counter(record.get('processing_history', []))
        entry = self.delivery_for(record)
        if task.processing and not task.destination_ref:
            proof = record.get('creation_evidence') or {}
            return (valid_product_creation(proof, record.get('input_entity_id'), record.get('process_id'))
                    and all(actual[name] >= count for name, count in Counter(task.processing).items()))
        expected_region = task.destination_ref
        if task.destination_ref:
            from ...workcell.named_positions import IN_BOX
            if not valid_delivery_receipt(entry, identifier, record.get('destination_id'), record.get('release_feedback_id')):
                return False
            if task.placement_position == IN_BOX and entry['source'] != 'bound_container_release':
                return False
            if task.placement_position and task.placement_position != IN_BOX and entry['source'] != 'bound_surface_release':
                return False
            last = record['transfers'][-1]
            if last['destination_ref'] != task.destination_ref:
                return False
            expected_region = confirmed_region(entry, task.destination_ref)
            if any(entry.get(k) != last.get(k) for k in ('arm', 'observation_id', 'release_feedback_id', 'destination_id')):
                return False
            if task.placement_conditions:
                # Verify the delivered phase; an earlier milestone cannot satisfy a later goal.
                conditions = (last.get('placement_goal') or {}).get('conditions', ())
                if len(conditions) != len(task.placement_conditions) or any(
                        any(actual.get(k) != v for k, v in expected.model_dump().items())
                        for expected, actual in zip(task.placement_conditions, conditions)):
                    return False
        required = Counter(task.processing)
        return (record.get('current_region') == expected_region
                and bool(record.get('confirmed_observation_id') or entry)
                and all(actual[name] >= count for name, count in required.items()))

    def verified_staging(self, identifier):
        """An intermediate landing can release the next phase while final delivery remains outstanding."""
        record = self.records.get(identifier, {})
        transfers = record.get('transfers') or []
        if not transfers:
            return False
        last = transfers[-1]
        receipt = self.delivery_for(record)
        allowed = set(self.task_spec.allowed_intermediate_refs)
        if identifier in self.object_tasks:
            allowed.update(self.object_tasks[identifier].allowed_intermediate_refs)
        return (record.get('current_region') in allowed and last.get('destination_ref') == record['current_region']
                and last.get('transfer_index') is not None and record.get('transfer_index') == last['transfer_index']
                and valid_delivery_receipt(receipt, identifier, last['destination_id'], last['release_feedback_id'])
                and last['release_feedback_id'] == record.get('release_feedback_id'))

    def completed_input_ids(self):
        result = set()
        for identifier in self.input_ids:
            current = identifier
            visited = set()
            while current in self.records and self.records[current].get('output_entity_id'):
                if current in visited:
                    raise ValueError('cyclic_entity_lineage')
                visited.add(current)
                current = self.records[current]['output_entity_id']
            if current in self.records and self._entity_goal_satisfied(current):
                result.add(identifier)
        return result

    def delivery_candidates(self, deliveries, registered_ids, *, reviewing):
        """Only this task can retire a verified release from its pickup candidates."""
        closed = {p['entity_id']: p['receipt_id'] for phase in self.phase_history for p in phase['placements']}
        for identifier in self.completed_ids:
            receipt = self.delivery_for(self.records[identifier])
            if receipt:
                closed[identifier] = receipt['receipt_id']
        settled = {i: receipt for i, receipt in deliveries.items() if closed.get(i) == receipt['receipt_id']}
        reopened = set()
        if self.task_spec and self.task_spec.scope == 'ids':
            needed = self.current_geometry_ids(registered_ids) & settled.keys()
            for identifier in needed:
                del settled[identifier]
            if self.phase_history and not reviewing:
                reopened = needed & set(self.task_spec.target_refs)
        return settled, reopened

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
            required.update(c.reference_ref for c in spec.placement_conditions if c.at == 'current')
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
        if (not valid_product_creation(evidence, source_id, product.get('process_id'))
                or evidence.get('output_entity_id') != identifier
                or evidence['processing_skill'] != product['processing_skill']):
            raise ValueError('product_requires_confirmed_creation_evidence')
        skill = product['processing_skill']
        origin = {'identity_source': 'confirmed_process_output', 'measurement_observation_id': evidence['observation_id']}
        # The task needs the processing receipt, not a second copy of a physical entity.
        receipt = {k: deepcopy(product[k]) for k in ('id', 'kind', 'color', 'description', 'input_entity_id',
                   'process_id', 'processing_skill', 'creation_evidence') if k in product}
        self.records[identifier] = {**receipt, 'status': 'observed',
            'execution_rank': source.get('execution_rank'),
            'root_input_id': source.get('root_input_id', source_id),
            'current_region': product.get('current_region') or (product.get('observed_support') or {}).get('support_entity_id'),
            'processing_history': [*source.get('processing_history', []), skill],
            'initial_source': origin}
        source.pop('pending_pickup_source', None)
        source.update(status='consumed', output_entity_id=identifier)
        self.membership[source_id] = 'excluded'
        self.membership[identifier] = 'required'
        self.current_id = None
        self.ledger_revision += 1

    def snapshot(self):
        result = super().snapshot()
        if self.phase_history:
            result['completed_phases'] = deepcopy(self.phase_history)
            result['active_phase'] = len(self.phase_history) + 1
        result.update(
            object_tasks={key: value.model_dump(mode='json') for key, value in self.object_tasks.items()},
            completed_input_ids=sorted(self.completed_input_ids()), selected_input_ids=list(self.input_ids),
            objects=deepcopy(list(self.records.values())),
            product_ids=[key for key, row in self.records.items() if row.get('input_entity_id')])
        return result
