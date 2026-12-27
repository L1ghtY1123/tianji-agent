"""Commit accepted RGBD physical identities atomically, outside perception/model calls."""
from copy import deepcopy

import numpy as np

from .deliveries import completed_deliveries, last_delivery, unconfirmed_deliveries
from .objects import restored_object_record


def identity_provenance(match):
    """A committed instance must refer to its actual Responses assignment."""
    if match.evidence.get('source') != 'responses_scene_assignment' or not match.evidence.get('request_hash'):
        raise ValueError('responses_identity_assignment_missing')
    return {'source': 'responses_scene_assignment', 'request_hash': match.evidence['request_hash']}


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
    def __init__(self, database):
        self._database = database
        self.world_key = None

    def entities(self):
        return {row['id']: restored_object_record(row).model_dump(mode='json', exclude_none=True)
                for row in self._database.entities(world_key=self.world_key) if row.get('status', 'active') == 'active'}

    def commit_grounding(self, capture, grounding, *, expected_revision, inventory=(),
                         searched_ids=None, reselected=()):
        """Caller fences robot command/generation/cancellation; SQLite fences memory revision."""
        observation = grounding.observation
        if (observation.observation_id != capture['observation_id']
                or observation.generation != capture['generation']):
            raise ValueError('grounding_capture_mismatch')
        groups = {group.group_id: group for group in grounding.groups}
        matches = {match.group_id: match for match in grounding.history_matches}
        selected = {match.group_id for match in grounding.history_matches if match.outcome in {'existing', 'new'}}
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
        with self._database.transaction():
            stored = self.entities()
            settled = completed_deliveries(stored)
            surveyed = {i: row for i, row in stored.items() if searched_ids is None or i in searched_ids}
            unconfirmed = unconfirmed_deliveries(capture, grounding, surveyed, set(owners) | settled.keys())
            prior = self._database.grounding_ids(selected)
            if (unconfirmed or not selected or set(prior) != selected) and self._database.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            self._database.store_capture(capture, {camera for group_id in selected for camera in matches[group_id].evidence['boxes']})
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
                        if self._database.revision != expected_revision:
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
                attributes = metadata.get(group_id)
                if attributes is None:
                    raise ValueError('physical_attributes_missing')
                if identifier is None:
                    kind, color = attributes['kind'], attributes['color']
                    item.update(kind=kind, color=color, description=attributes.get('description', ''),
                        roles=['table', 'collision'] if kind == 'table' else
                              ['container', 'collision'] if kind == 'bin' else ['collision'],
                        world_key=self.world_key, appearance_keywords=[])
                elif attributes.get('attribute_evidence', {}).get('color_source') == 'declared_visual_subject':
                    item.update(color=attributes['color'], description=attributes['description'])
                # Keep later wrist queries bound to this task's actual declared subject,
                # including when an existing ID came from a different description.
                scope_hint = attributes['segmentation_query']
                item['segmentation_query'] = {**scope_hint, 'aliases': []}
                asset = attributes.get('asset_id')
                if asset and item.get('asset_id') and asset != item['asset_id']:
                    raise ValueError('instance_cad_binding_conflict:' + identifier)
                if asset and not item.get('asset_id') and (measurement or identifier is None):
                    item.update(asset_id=asset, asset_source=attributes['asset_source'])
                    item['geometry_reference'] = None
                # The review and registration can describe the same move in one exposure.
                if match.evidence['position_changed'] and item.get('confirmed_observation_id') != observation.observation_id:
                    item.update(geometry_reference=None, current_region=None, confirmed_observation_id=None,
                                observed_support=None, transport_status='position_unconfirmed')
                provenance = identity_provenance(match)
                item.update(reference_camera_id=reference_camera, reference_observation_id=observation.observation_id,
                    bbox=boxes[reference_camera], identity_source=provenance['source'],
                    registration_basis='responses_scene_assignment', visibility='visible', observation_id=observation.observation_id,
                    identity_request_hash=provenance['request_hash'],
                    current_identity_proposal={'source': provenance['source'], 'observation_id': observation.observation_id,
                        'generation': observation.generation, 'boxes': boxes, 'group_id': group_id,
                        'position_changed': match.evidence['position_changed']})
                if measurement:
                    item['last_position_measurement'] = measurement
                if identifier in reselected:
                    if not measurement:
                        raise ValueError('reselected_delivery_requires_new_measurement')
                    # Preserve the transfer log and archived receipt. Neither authorizes the new pickup.
                    item.update(container_entry=None, surface_release=None, transport_status=None,
                                current_region=None, confirmed_observation_id=None)
                delivery = last_delivery(item)
                if (delivery and identifier not in settled and delivery[0]['observation_id'] != observation.observation_id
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
                    identifier = self._database.allocate(str(self.world_key) + ':' + group_id, item)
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
            self._database.store_instance_masks(capture, {'observation_id': observation.observation_id,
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
            self._database.record_many(events)
            entities = self.entities()
            lost_entities = {row['id']: row for row in self._database.entities(world_key=self.world_key) if row.get('status') == 'lost'}
        return {'entities': entities, 'group_ids': group_ids, 'lost_entities': lost_entities,
                'unconfirmed_deliveries': unconfirmed,
                'unresolved_candidates': grounding.evidence.get('scene', {}).get('unresolved_groups', []),
                'missing_tracks': grounding.evidence.get('scene', {}).get('missing_tracks', []),
                'coverage': observation.coverage, 'searched_ids': searched_ids}
