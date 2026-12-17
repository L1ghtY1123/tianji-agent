"""Commit accepted RGBD physical identities atomically, outside perception/model calls."""
from copy import deepcopy

import numpy as np

from ..task_graph.grounding import identity_provenance
from ..memory.deliveries import last_delivery, unconfirmed_deliveries
from ..memory.objects import restored_object_record


def _position_measurement(capture, group, members):
    if group.geometry_evidence['status'] != 'measured':
        return None
    camera = group.geometry_evidence['primary_camera_id']
    primary = next(row for row in members if row['camera_id'] == camera)
    return {'observation_id': capture['observation_id'], 'capture_time_s': capture['time'],
            'position_world_m': group.geometry_evidence['visible_surface_center_world_m'],
            'visible_extent_world_m': np.ptp(primary['depth_evidence']['visible_bounds_world_m'], axis=0).tolist(),
            'source': 'current_single_view_extent_center'}


class ObjectRegistrar:
    def __init__(self, memory):
        self.memory = memory
        self.world_key = None

    def entities(self):
        return {row['id']: restored_object_record(row).model_dump(mode='json', exclude_none=True)
                for row in self.memory.entities(world_key=self.world_key) if row.get('status', 'active') == 'active'}

    def reference(self):
        from ..scene.occupancy import completed_deliveries

        entities = self.entities()
        settled = completed_deliveries(entities)
        return {**self.memory.reference(entities), 'delivery_ids': sorted(settled),
                'completed_box_regions': [r for r in settled.values() if r.get('source') != 'bound_surface_release']}

    def record_delivery_observation(self, capture, table, assignment, reviews, *, inventory, delivery_ids, expected_revision):
        from ..scene.occupancy import completed_deliveries
        from ..memory.deliveries import can_review_delivery, clear_delivery_station
        from ..memory.contracts import ObjectRetirement

        verdicts = assignment.get('station_review') or {}
        if (assignment.get('purpose') not in {'compile_task', 'locate_and_assign_instances', 'scene_identity_and_roles', 'verify_unpacking'}
                or (assignment.get('observation_id'), assignment.get('generation')) != (capture['observation_id'], capture['generation'])
                or not assignment.get('request_hash')):
            raise ValueError('delivery_identity_frame_mismatch')
        matches = {}
        with self.memory.transaction():
            if self.memory.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            entities = self.entities()
            deliveries = completed_deliveries(entities)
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
                if verdicts.get(identifier, {}).get('state') == 'REMOVED':
                    raise ValueError('visible_delivery_marked_removed')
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
                events.append((identifier, 'delivery-identity:' + frame, 'delivery_identity_observed', changes,
                               {**proposal, 'entity_id': identifier, 'request_hash': assignment['request_hash']}))
            for identifier, decision in verdicts.items():
                receipt = deliveries.get(identifier)
                asked = reviews.get(identifier)
                if (not receipt or not asked or asked['receipt_id'] != receipt['receipt_id']
                        or not can_review_delivery(capture, receipt)):
                    continue
                previous = entities[identifier].get('last_visibility_evidence') or {}
                if (previous.get('source') == 'openai_responses' and previous.get('receipt_id') == receipt['receipt_id']
                        and previous.get('observation_id') == capture['observation_id']):
                    continue
                camera, state = decision['camera'], decision['state']
                if state not in {'REMOVED', 'PRESENT', 'UNKNOWN'}:
                    continue
                evidence = {'source': 'openai_responses', 'entity_id': identifier, 'station_state': state,
                    'request_hash': assignment['request_hash'], 'observation_id': capture['observation_id'],
                    'generation': capture['generation'], 'receipt_id': receipt['receipt_id'], 'camera_id': camera}
                in_view = camera in asked['station_polygons_xy_1000']
                changes = {'visibility': 'visible' if identifier in matches or state == 'PRESENT' and in_view else 'unknown'}
                if in_view:
                    cameras.add(camera)
                if state == 'REMOVED' and in_view:
                    # Retirement follows the cited RGB view. Only head depth may clear map voxels.
                    clearance = clear_delivery_station(capture, receipt, table)
                    if clearance:
                        evidence['map_clearance'] = clearance
                    retirement = ObjectRetirement(entity_id=identifier, reason='removed', source='openai_responses',
                        observation_id=capture['observation_id'], request_hash=assignment['request_hash'])
                    changes.update(status='removed', visibility='unseen', current_region=None, confirmed_observation_id=None,
                                   retirement=retirement.model_dump(mode='json'))
                changes['last_visibility_evidence'] = evidence
                event_key = 'delivery-station:' + receipt['receipt_id'] + ':' + capture['observation_id']
                events.append((identifier, event_key, 'delivery_station_observed', changes, evidence))
            if events:
                self.memory.store_capture(capture, cameras or set(capture['views']))
                self.memory.record_many(events)
        return matches

    def record_missing_inputs(self, capture, inventory, source_state):
        missing = inventory['missing_previous_ids']
        if not missing:
            return
        evidence = {'observation_id': capture['observation_id'], 'generation': capture['generation'],
                    'capture_time': capture['time'], 'request_hash': inventory['request_hash'],
                    'reason': 'known_input_missing_from_source_survey', 'source_state': source_state}
        with self.memory.transaction():
            self.memory.store_capture(capture)
            self.memory.record_many([(identifier, 'source-unseen:' + capture['observation_id'], 'source_input_unseen',
                {'visibility': 'unseen', 'last_visibility_evidence': evidence}, evidence) for identifier in missing])

    def commit_grounding(self, capture, grounding, *, expected_revision, inventory=(), existing_ids_only=False,
                         searched_ids=None, reselected=()):
        """Caller fences robot command/generation/cancellation; SQLite fences memory revision."""
        observation = grounding.observation
        if (observation.observation_id != capture['observation_id']
                or observation.generation != capture['generation']):
            raise ValueError('grounding_capture_mismatch')
        groups = {group.group_id: group for group in grounding.groups}
        matches = {match.group_id: match for match in grounding.history_matches}
        selected = {match.group_id for match in grounding.history_matches if match.outcome in {'existing', 'new'}}
        if existing_ids_only and any(match.outcome == 'new' for match in matches.values()):
            raise ValueError('post_place_cannot_allocate_permanent_id')
        metadata = grounding.evidence.get('scene', {}).get('physical_metadata', {})
        owners, candidate_owners = {}, {}
        for identifier in selected:
            if identifier not in groups or identifier not in matches:
                raise ValueError('selected_group_without_history_match')
            group, match = groups[identifier], matches[identifier]
            if group.observation_id != observation.observation_id:
                raise ValueError('group_capture_mismatch')
            for index in group.candidate_indices:
                if index in candidate_owners:
                    raise ValueError('candidate_assigned_to_multiple_groups')
                candidate_owners[index] = identifier
                candidate = observation.candidates[index]
                if (candidate['observation_id'] != observation.observation_id
                        or candidate['generation'] != observation.generation
                        or candidate['silhouette_mask'].shape != capture['views'][candidate['camera_id']]['depth_m'].shape):
                    raise ValueError('candidate_capture_mismatch')
            identity_provenance(match)
            boxes = match.evidence['boxes']
            if not boxes or not boxes.keys() <= capture['views'].keys():
                raise ValueError('responses_identity_requires_current_camera_box')
            if match.entity_id is not None:
                if match.entity_id in owners:
                    raise ValueError('duplicate_permanent_group_identity')
                owners[match.entity_id] = identifier
            cameras = [observation.candidates[i]['camera_id'] for i in group.candidate_indices]
            if len(cameras) != len(set(cameras)):
                raise ValueError('group_camera_conflict')
        group_ids, entities, events, masks = {}, {}, [], {camera: {} for camera in capture['views']}
        proposals = {p.proposal_id: p for p in inventory}
        with self.memory.transaction():
            stored = self.entities()
            from ..scene.occupancy import completed_deliveries
            settled = completed_deliveries(stored)
            if (owners.keys() & settled.keys()) - set(reselected):
                raise ValueError('delivered_instance_in_pickup_geometry')
            surveyed = {i: row for i, row in stored.items() if i not in settled and (searched_ids is None or i in searched_ids)}
            unconfirmed = unconfirmed_deliveries(capture, grounding, surveyed, set(owners))
            prior = self.memory.grounding_ids(selected)
            if set(prior.values()) & settled.keys():
                raise ValueError('delivered_instance_in_pickup_geometry')
            if (unconfirmed or not selected or set(prior) != selected) and self.memory.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            self.memory.store_capture(capture, {camera for group_id in selected for camera in matches[group_id].evidence['boxes']})
            for group_id in sorted(selected):
                group, match = groups[group_id], matches[group_id]
                members = [observation.candidates[i] for i in group.candidate_indices]
                measurement = _position_measurement(capture, group, members)
                if group_id in prior:
                    identifier = prior[group_id]
                    if match.entity_id is not None and match.entity_id != identifier:
                        raise ValueError('grounding_replay_identity_conflict')
                    current = stored[identifier]
                    if (measurement and current.get('reference_observation_id') == observation.observation_id
                            and (current.get('last_position_measurement') or {}).get('observation_id') != observation.observation_id):
                        if self.memory.revision != expected_revision:
                            raise ValueError('grounding_database_revision_changed')
                        events.append((identifier, 'surface:' + group_id, 'instance_surface_measured',
                            {'last_position_measurement': measurement}, {'group_id': group_id, 'geometry': group.geometry_evidence}))
                        for row in members:
                            masks[row['camera_id']][identifier] = row['silhouette_mask']
                    group_ids[group_id], entities[identifier] = identifier, current
                    continue
                boxes = match.evidence['boxes']
                reference_camera = group.geometry_evidence.get('primary_camera_id') or next(iter(boxes))
                identifier = match.entity_id
                if identifier is not None and identifier not in stored:
                    raise ValueError('historical_instance_no_longer_active')
                item = deepcopy(stored.get(identifier, {}))
                item.pop('id', None)
                if identifier is None:
                    attributes = metadata.get(group_id)
                    if attributes is None:
                        raise ValueError('physical_attributes_missing')
                    kind, color = attributes['kind'], attributes['color']
                    item.update(kind=kind, color=color, description=attributes.get('description', ''),
                        roles=['table', 'collision'] if kind == 'table' else
                              ['container', 'collision'] if kind == 'bin' else ['collision'],
                        world_key=self.world_key, appearance_keywords=[],
                        segmentation_query=attributes.get('segmentation_query',
                            {'kind': kind, 'color': color, 'prompt': color + ' ' + kind, 'aliases': []}))
                else:
                    current = metadata[group_id]
                    if current.get('attribute_evidence', {}).get('color_source') == 'declared_visual_subject':
                        item.update(color=current['color'], description=current['description'])
                # Keep later wrist queries bound to this task's actual declared subject,
                # including when an existing ID came from a different description.
                scope_hint = metadata[group_id]['segmentation_query']
                item['segmentation_query'] = {**scope_hint, 'aliases': []}
                provenance = identity_provenance(match)
                item.update(reference_camera_id=reference_camera, reference_observation_id=observation.observation_id,
                    bbox=boxes[reference_camera], identity_source=provenance['source'],
                    registration_basis='responses_scene_assignment', visibility='visible', observation_id=observation.observation_id,
                    identity_request_hash=provenance['request_hash'],
                    current_identity_proposal={'source': provenance['source'], 'observation_id': observation.observation_id,
                        'generation': observation.generation, 'boxes': boxes, 'group_id': group_id})
                if measurement:
                    item['last_position_measurement'] = measurement
                if identifier in reselected:
                    if not measurement:
                        raise ValueError('reselected_delivery_requires_new_measurement')
                    # Preserve the transfer log and archived receipt. Neither authorizes the new pickup.
                    item.update(container_entry=None, surface_release=None, transport_status=None,
                                current_region=None, confirmed_observation_id=None)
                delivery = last_delivery(item)
                if (delivery and delivery[0]['observation_id'] != observation.observation_id
                        and item.get('confirmed_observation_id') != observation.observation_id):
                    item.update(current_region=None, confirmed_observation_id=None)
                if identifier is None:
                    item['initial_reference'] = {key: deepcopy(item[key]) for key in (
                        'reference_camera_id', 'reference_observation_id', 'bbox', 'identity_request_hash',
                        'current_identity_proposal', 'world_key')}
                    used = match.evidence['proposals']
                    item['initial_reference'].update(
                        capture_time_s=capture['time'],
                        position_world_m=deepcopy(group.geometry_evidence.get('visible_surface_center_world_m')),
                        visible_bounds_world_m=deepcopy(group.geometry_evidence.get('full_visible_bounds_world_m')),
                        declaration=deepcopy(scope_hint), responses_proposals=[p.model_dump(mode='json')
                            for key, p in proposals.items() if key in used])
                    identifier = self.memory.allocate(str(self.world_key) + ':' + group_id, item)
                entities[identifier] = {'id': identifier, **item}
                group_ids[group_id] = identifier
                for row in members:
                    masks[row['camera_id']][identifier] = row['silhouette_mask']
                events.append((identifier, 'rgbd-grounding:' + group_id, 'instance_rgbd_grounded', item,
                    {'registration_basis': 'responses_scene_assignment', 'group_id': group_id,
                     'observation_id': observation.observation_id, 'generation': observation.generation,
                     'candidate_ids': [row['candidate_id'] for row in members],
                     'geometry': group.geometry_evidence, 'history_match': match.evidence,
                     'physical_attributes': metadata.get(group_id)}))
            # Support is meaningful only after both groups have permanent IDs in this exposure.
            scene = grounding.evidence['scene']
            ids = {name: group_ids.get(group) for name, group in scene['group_names'].items()}
            supports = {}
            for row in grounding.evidence['assignments']['groups']:
                link = row.get('support')
                if link and ids.get(row['group']) and ids.get(link['group']):
                    supports[ids[row['group']]] = {'relation': link['relation'], 'source_id': ids[link['group']]}
            for identifier, _, kind, _, evidence in events:
                if kind == 'instance_rgbd_grounded' and identifier in supports:
                    evidence['support'] = supports[identifier]
            self.memory.store_instance_masks(capture, {'observation_id': observation.observation_id,
                'generation': observation.generation, 'views': {camera: {'identity_masks': value}
                                                               for camera, value in masks.items()}})
            visible_ids = set(group_ids.values())
            for identifier, previous in surveyed.items():
                if identifier in unconfirmed:
                    events.append((identifier, 'post-release-unconfirmed:' + observation.observation_id,
                        'post_release_position_unconfirmed', {'visibility': 'unseen', 'current_region': None,
                            'confirmed_observation_id': None}, unconfirmed[identifier]))
                elif identifier not in visible_ids and previous.get('visibility') != 'unseen':
                    events.append((identifier, 'scene-unseen:' + observation.observation_id,
                        'scene_visibility', {'visibility': 'unseen'},
                        {'observation_id': observation.observation_id, 'reason': 'not_confirmed_in_current_scene',
                         'old_pose_is_current_measurement': False}))
            self.memory.record_many(events)
            entities = self.entities()
            lost_entities = {row['id']: row for row in self.memory.entities(world_key=self.world_key) if row.get('status') == 'lost'}
        return {'entities': entities, 'group_ids': group_ids, 'lost_entities': lost_entities,
                'unconfirmed_deliveries': unconfirmed,
                'unresolved_candidates': grounding.evidence.get('scene', {}).get('unresolved_groups', []),
                'missing_tracks': grounding.evidence.get('scene', {}).get('missing_tracks', []),
                'coverage': observation.coverage, 'searched_ids': searched_ids}
