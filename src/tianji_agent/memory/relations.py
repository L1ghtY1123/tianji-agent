"""Read dated spatial facts from the per-experiment instance database.

Only bound physical observations and successful actions can answer a query.
A position identifies a place in an old exposure, never a live collision object.
"""
import numpy as np

from ..geometry.projection import horizontal_image_position


def _axis_value(fact, axis, camera):
    boxes = fact.get('boxes', {})
    if axis != 2 and '3' in boxes:
        return (boxes['3'][axis] + boxes['3'][axis + 2]) / 2
    if not camera or 'center' not in fact:
        return None
    pose = np.asarray(camera['T_world_camera'])
    local = (np.asarray(fact['center']) - pose[:3, 3]) @ pose[:3, :3]
    if not np.isfinite(local).all() or local[2] <= 0:
        return None
    if axis == 2:
        return local[2]
    if axis == 0:
        return horizontal_image_position(camera, boxes, fact['center'])
    intrinsics = camera['intrinsics']
    return (intrinsics['fy'] * local[1] / local[2] + intrinsics['cy']) / intrinsics['height']


class ObjectHistory:
    """Read-only queries over one experiment's committed physical evidence."""

    def __init__(self, database):
        self._database = database

    def instances(self, *, world_key):
        return self._database.entities(world_key=world_key)

    def instance(self, identifier):
        return self._database.get(identifier)

    def action_event(self, kind, ordinal, *, identifier=None, reference=None):
        """Rank matching physical events, never sightings, skill calls or failed attempts."""
        names = {'grasped': 'grasp_verified', 'released': 'release_opened', 'placed': 'placement_confirmed'}
        if not ordinal or ordinal < -1:
            raise ValueError('invalid_event_ordinal')
        kinds = [names[kind]]
        if kind == 'grasped':
            kinds.append('observed_support')
        matches, sources = [], {}
        for row in self._database.events(kinds, identifier=identifier):
            subject, evidence, state = row['id'], row['evidence'], row['state']
            if row['kind'] == 'observed_support':
                if evidence.get('status') == 'yes':
                    sources[subject, evidence['observation_id']] = evidence['source_id']
                continue
            if kind == 'grasped':
                frame = state.get('observation_id')
                if state.get('transport_status') != 'held':
                    continue
                anchor = sources.get((subject, frame))
            elif kind == 'released':
                frame = evidence['event_id']
                anchor = evidence['destination_id'].removeprefix('table-region:').removeprefix('surface-region:')
            else:
                if evidence.get('status') != 'yes' or not evidence.get('observation_id'):
                    continue
                transfer = state['transfers'][-1]
                if transfer['receipt_id'] != evidence['receipt_id']:
                    raise ValueError('placement_event_receipt_mismatch')
                anchor = transfer['destination_ref']
                frame = evidence['observation_id']
            if reference is None or reference == anchor:
                matches.append({'kind': kind, 'sequence': row['sequence'], 'entity_id': subject,
                                'reference_id': anchor, 'observation_id': frame})
        if not matches or len(matches) < ordinal:
            return None
        return matches[ordinal - 1 if ordinal > 0 else -1]

    def confirmed_placements(self, transfers, *, run_id, after=0):
        """Join this phase's delivery receipts to successful physical events in commit order."""

        pending = {t['receipt_id']: (subject, t) for subject, t in transfers.items()}
        if not pending or len(pending) != len(transfers):
            raise ValueError('phase_delivery_receipts_missing')
        matches = []
        for row in self._database.events(['placement_confirmed']):
            proof = row['evidence']
            receipt = proof.get('receipt_id')
            if row['sequence'] <= after or receipt not in pending:
                continue
            subject, expected = pending[receipt]
            actual = row['state']['transfers'][-1]
            confirmed = (row['kind'] == 'placement_confirmed' and proof.get('status') == 'yes'
                         and proof.get('target_id') == subject and proof.get('observation_id')
                         and proof['observation_id'] == expected['placement_observation_id']
                         and all(proof.get(k) == expected[k] for k in ('destination_id', 'release_feedback_id')))
            if (not confirmed or row['id'] != subject or not expected['observation_id'].startswith(run_id + ':')
                    or any(not expected[k] or actual.get(k) != expected[k] for k in (
                        'receipt_id', 'destination_id', 'destination_ref', 'release_feedback_id', 'observation_id'))):
                raise ValueError('phase_delivery_receipt_mismatch')
            matches.append({'entity_id': subject, 'sequence': row['sequence'], 'receipt_id': receipt,
                            'destination_ref': actual['destination_ref'], 'observation_id': proof['observation_id'],
                            'generation': proof['generation'], 'request_hash': proof['request_hash']})
            del pending[receipt]
        if pending:
            raise ValueError('phase_placement_unconfirmed')
        return matches

    def reference_frame(self, at, reference, initial, current):
        if at == 'current':
            return current
        if at == 'initial':
            return initial
        if not reference:
            return None
        event = self.action_event({'before_move': 'grasped', 'after_move': 'placed'}[at], -1, identifier=reference)
        return event['observation_id'] if event else None

    def observation_fact(self, frame, identifier):
        """Use only the requested exposure, including its own direct support and camera."""
        fact = {}
        if not frame or not identifier:
            return fact
        kinds = ('instance_rgbd_grounded', 'delivery_identity_observed', 'observed_support', 'placement_confirmed', 'observe_scene')
        for row in self._database.events(kinds, observation_id=frame, identifier=identifier):
            state, evidence = row['state'], row['evidence']
            if row['kind'] == 'observed_support' and evidence.get('status') == 'yes':
                fact['support'] = evidence
            elif row['kind'] == 'placement_confirmed' and evidence.get('status') == 'yes':
                transfer = state['transfers'][-1]
                container = transfer['source'] == 'bound_container_release'
                entry = state['container_entry' if container else 'surface_release']
                if entry['receipt_id'] == evidence['receipt_id'] == transfer['receipt_id']:
                    fact['support'] = {'source_id': entry['visual_evidence']['support_entity_id'],
                                       'relation': 'in' if container else 'on'}
            elif row['kind'] == 'observe_scene' and evidence['status'] == 'success':
                geometry = state.get('geometry_reference') or {}
                if geometry.get('observation_id') == frame:
                    fact['geometry'] = geometry
            else:
                proposal = state.get('current_identity_proposal') or {}
                if proposal.get('observation_id') != frame or not state.get('identity_request_hash'):
                    continue
                fact['boxes'] = proposal['boxes']
                if evidence.get('support'):
                    fact['support'] = evidence['support']
                measured = state.get('last_position_measurement') or {}
                if measured.get('observation_id') == frame:
                    fact['center'] = measured['position_world_m']
        return fact

    def relation_at(self, frame, subject, relation, reference):
        """Return True, False or None. Missing measurements and tied directions are unknown."""
        target = self.observation_fact(frame, subject)
        if relation in ('inside', 'on'):
            support = target.get('support')
            if not support or not reference:
                return None
            return support['source_id'] == reference and support['relation'] == ('in' if relation == 'inside' else 'on')
        axis = 2 if relation in ('in_front_of', 'behind') else int(relation in ('above', 'below'))
        camera = self._database.head_camera(frame)
        a = _axis_value(target, axis, camera)
        b = .5 if relation in ('robot_left', 'robot_right') else _axis_value(
            self.observation_fact(frame, reference), axis, camera)
        if a is None or b is None or a == b:
            return None
        return bool(a < b if relation in ('robot_left', 'left_of', 'above', 'in_front_of') else a > b)
