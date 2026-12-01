"""Commit accepted RGBD physical identities atomically, outside perception/model calls."""
from copy import deepcopy

import numpy as np

from ..core.grounding import identity_provenance, confirmed_declaration
from ..current_instances import group_views_have_measured_depth
from ..head_relations import measured_relations
from ..delivery_tracking import last_delivery, unconfirmed_deliveries
from ..object_memory import restored_object_record
from ..visual_identity import mask_box


class ObjectRegistrar:
    def __init__(self, memory, judgments=None):
        self.memory = memory
        self.world_key = None

    def entities(self):
        return {row['id']: restored_object_record(row).model_dump(mode='json', exclude_none=True)
                for row in self.memory.entities(world_key=self.world_key) if row.get('status', 'active') == 'active'}

    def reference(self):
        from ..container_occupancy import completed_box_entries

        entities = self.entities()
        settled = completed_box_entries(entities)
        active = {i: row for i, row in entities.items() if i not in settled}
        return {**self.memory.reference(active), 'completed_box_regions': list(settled.values())}

    def commit_grounding(self, capture, grounding, *, expected_revision, inventory=(), existing_ids_only=False, searched_ids=None):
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
            if not group_views_have_measured_depth(observation.candidates, group.candidate_indices,
                                                  grounding.evidence.get('current_correspondence', ())):
                raise ValueError('registration_requires_measured_view')
            correspondence = group.geometry_evidence.get('correspondence_status')
            known_observation = (correspondence == 'history_only' and match.outcome == 'existing'
                                 and match.entity_id is not None)
            if (match.outcome not in {'existing', 'new'} or group.geometry_evidence.get('status') != 'measured'
                    or (correspondence != 'confirmed' and not known_observation)):
                raise ValueError('selected_group_without_measured_identity')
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
            from ..container_occupancy import completed_box_entries
            settled = completed_box_entries(stored)
            if owners.keys() & settled.keys():
                raise ValueError('completed_box_delivery_not_association_candidate')
            surveyed = {i: row for i, row in stored.items() if i not in settled and (searched_ids is None or i in searched_ids)}
            unconfirmed = unconfirmed_deliveries(capture, grounding, surveyed, set(owners))
            prior = self.memory.grounding_ids(selected)
            if set(prior.values()) & settled.keys():
                raise ValueError('completed_box_delivery_not_association_candidate')
            if (unconfirmed or not selected or set(prior) != selected) and self.memory.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            self.memory.store_capture(capture, {observation.candidates[index]['camera_id']
                for group_id in selected for index in groups[group_id].candidate_indices})
            for group_id in sorted(selected):
                group, match = groups[group_id], matches[group_id]
                if group_id in prior:
                    identifier = prior[group_id]
                    if match.entity_id is not None and match.entity_id != identifier:
                        raise ValueError('grounding_replay_identity_conflict')
                    group_ids[group_id], entities[identifier] = identifier, stored[identifier]
                    continue
                members = [observation.candidates[i] for i in group.candidate_indices]
                reference_camera = group.geometry_evidence.get('primary_camera_id')
                if reference_camera is None:
                    reference_camera = '3'  # Older measured grounding records used the head as their reference.
                primary = next((row for row in members if row['camera_id'] == reference_camera), None)
                if primary is None:
                    raise ValueError('registration_requires_measured_reference_mask')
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
                    if current.get('attribute_evidence', {}).get('color_source') == 'declared_sam3_prompt':
                        item.update(color=current['color'], description=current['description'])
                # Keep later wrist queries bound to this task's actual declared subject,
                # including when an existing ID came from a different description.
                scope_hint = confirmed_declaration(members)
                if scope_hint:
                    item['segmentation_query'] = {'kind': scope_hint['kind'], 'color': scope_hint['color'],
                        'scene_quote': scope_hint['scene_quote'], 'asset_id': scope_hint.get('asset_id'), 'prompt': scope_hint['prompt'], 'aliases': []}
                provenance = identity_provenance(match)
                item.update(reference_camera_id=primary['camera_id'], reference_observation_id=observation.observation_id,
                    bbox=mask_box(primary['silhouette_mask']), identity_source=provenance['source'],
                    registration_basis='scene_association_v3', visibility='visible', observation_id=observation.observation_id,
                    identity_request_hash=provenance['request_hash'],
                    current_identity_proposal={'source': 'confirmed_rgbd_group',
                        'observation_id': observation.observation_id, 'generation': observation.generation,
                        'boxes': {row['camera_id']: mask_box(row['silhouette_mask']) for row in members},
                        'group_id': group_id})
                item['last_position_measurement'] = {
                    'observation_id': observation.observation_id,
                    'capture_time_s': capture['time'],
                    'position_world_m': group.geometry_evidence['visible_surface_center_world_m'],
                    'visible_extent_world_m': np.ptp(primary['depth_evidence']['visible_bounds_world_m'], axis=0).tolist(),
                    'source': 'current_single_view_extent_center'}
                delivery = last_delivery(item)
                if (delivery and delivery[0]['observation_id'] != observation.observation_id
                        and item.get('confirmed_observation_id') != observation.observation_id):
                    item.update(current_region=None, confirmed_observation_id=None)
                if identifier is None:
                    item['initial_reference'] = {key: deepcopy(item[key]) for key in (
                        'reference_camera_id', 'reference_observation_id', 'bbox', 'identity_request_hash',
                        'current_identity_proposal', 'world_key')}
                    used = {s.get('proposal_id') for row in members for s in row.get('retrieval_sources', ())
                            if s.get('origin') == 'responses_box'}
                    item['initial_reference'].update(
                        head_bounds=group.geometry_evidence.get('head_bounds'),
                        capture_time_s=capture['time'], position_world_m=deepcopy(item['last_position_measurement']['position_world_m']),
                        visible_bounds_world_m=deepcopy(group.geometry_evidence.get('full_visible_bounds_world_m')),
                        declaration=deepcopy(scope_hint or {}), responses_proposals=[p.model_dump(mode='json')
                            for key, p in proposals.items() if key in used])
                    identifier = self.memory.allocate(str(self.world_key) + ':' + group_id, item)
                entities[identifier] = {'id': identifier, **item}
                group_ids[group_id] = identifier
                for row in members:
                    masks[row['camera_id']][identifier] = row['silhouette_mask']
                events.append((identifier, 'rgbd-grounding:' + group_id, 'instance_rgbd_grounded', item,
                    {'registration_basis': 'scene_association_v3', 'group_id': group_id,
                     'observation_id': observation.observation_id, 'generation': observation.generation,
                     'candidate_ids': [row['candidate_id'] for row in members],
                     'geometry': group.geometry_evidence, 'history_match': match.evidence,
                     'physical_attributes': metadata.get(group_id)}))
            positions = {identifier: {'head_bounds': groups[group_id].geometry_evidence['head_bounds']}
                         for group_id, identifier in group_ids.items() if groups[group_id].geometry_evidence.get('head_bounds')}
            for identifier, subject in positions.items():
                snapshot = {'observation_id': observation.observation_id, 'generation': observation.generation,
                    'time': capture['time'], 'camera_id': '3', **subject,
                    'relative_to': measured_relations(subject, positions)}
                snapshot['references'] = {peer: {key: entities[peer][key] for key in ('kind', 'color')}
                                          for peer in snapshot['relative_to']}
                previous = stored.get(identifier, {})
                if snapshot == previous.get('last_head_relations'):
                    continue
                if previous.get('first_head_relations') is None:
                    events.append((identifier, 'first-head-relations', 'first_head_camera_relations',
                                   {'first_head_relations': snapshot}, snapshot))
                # A later grounding pass can confirm more IDs in this same frozen capture.
                event_key = 'head-relations:' + observation.observation_id + ':' + ','.join(sorted(positions))
                events.append((identifier, event_key, 'head_camera_relations', {'last_head_relations': snapshot}, snapshot))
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

    def apply_geometry_policies(self, selectors, identifiers, *, expected_revision):
        policies = [s for s in selectors if s.geometry_policy in {'unknown_obb', 'unknown_tsdf'} and s.ref in identifiers]
        if not policies:
            return
        with self.memory.transaction():
            if self.memory.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            entities = self.entities()
            events = []
            for selector in policies:
                ids = identifiers[selector.ref]
                for identifier in ids if isinstance(ids, list) else [ids]:
                    policy = {'mode': 'unknown_obb', 'instance_id': identifier,
                              'source': 'user_instruction_interpreted_by_responses',
                              'instruction_quote': selector.geometry_policy_instruction}
                    if entities[identifier].get('geometry_policy') != policy:
                        events.append((identifier, 'instruction-geometry:' + selector.ref, 'geometry_policy_bound',
                            {'geometry_policy': policy}, {'selector_ref': selector.ref}))
            self.memory.record_many(events)
