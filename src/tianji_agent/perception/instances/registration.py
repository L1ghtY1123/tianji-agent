"""Translate this exposure's accepted RGBD assignments into physical memory inputs."""
from copy import deepcopy

import numpy as np

from ...memory.contracts import DeliveryObservation, InstanceRegistration, ObservedDeparture, RegistrationFrame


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


def registration_frame(capture, grounding, inventory):
    observation = grounding.observation
    assignment = grounding.evidence['assignments']
    scene = grounding.evidence['scene']
    frame = capture['observation_id']
    generation = capture['generation']
    if (observation.observation_id != frame or observation.generation != generation
            or assignment.get('observation_id') != frame or assignment.get('generation') != generation
            or not assignment.get('request_hash')):
        raise ValueError('grounding_capture_mismatch')
    groups = {group.group_id: group for group in grounding.groups}
    instances, candidate_owners = {}, set()
    for match in grounding.history_matches:
        if match.outcome not in {'existing', 'new'}:
            continue
        key = match.group_id
        if key not in groups or key in instances:
            raise ValueError('selected_group_without_history_match')
        group = groups[key]
        if group.observation_id != frame:
            raise ValueError('group_capture_mismatch')
        if identity_provenance(match)['request_hash'] != assignment['request_hash']:
            raise ValueError('responses_identity_assignment_missing')
        boxes = match.evidence['boxes']
        if not boxes or not boxes.keys() <= capture['views'].keys():
            raise ValueError('responses_identity_requires_current_camera_box')
        members, masks = [], {}
        for index in group.candidate_indices:
            if index in candidate_owners:
                raise ValueError('candidate_assigned_to_multiple_groups')
            candidate_owners.add(index)
            row = observation.candidates[index]
            camera = row['camera_id']
            if (row['observation_id'] != frame or row['generation'] != generation
                    or row['silhouette_mask'].shape != capture['views'][camera]['depth_m'].shape):
                raise ValueError('candidate_capture_mismatch')
            if camera in masks:
                raise ValueError('group_camera_conflict')
            masks[camera] = row['silhouette_mask']
            members.append(row)
        attributes = scene['physical_metadata'].get(key)
        if attributes is None:
            raise ValueError('physical_attributes_missing')
        geometry = group.geometry_evidence
        initial = {}
        if match.entity_id is None:
            initial = {'capture_time_s': capture['time'],
                'position_world_m': deepcopy(geometry.get('visible_surface_center_world_m')),
                'visible_bounds_world_m': deepcopy(geometry.get('full_visible_bounds_world_m')),
                'declaration': deepcopy(attributes['segmentation_query']),
                'responses_proposals': [p.model_dump(mode='json') for p in inventory
                                        if p.proposal_id in match.evidence['proposals']]}
        instances[key] = InstanceRegistration(
            entity_id=match.entity_id, boxes=boxes, masks=masks,
            reference_camera=geometry.get('primary_camera_id') or next(iter(boxes)),
            measurement=_position_measurement(capture, group, members),
            position_changed=match.evidence['position_changed'], attributes=attributes,
            update_description=attributes.get('attribute_evidence', {}).get('color_source') == 'declared_visual_subject',
            initial_reference=initial, evidence={
                'registration_basis': 'responses_scene_assignment', 'group_id': key,
                'observation_id': frame, 'generation': generation, 'candidate_ids': [r['candidate_id'] for r in members],
                'geometry': geometry, 'history_match': match.evidence, 'physical_attributes': attributes})
    names = scene['group_names']
    supports = {}
    for row in assignment['groups']:
        link = row.get('support')
        if link and names.get(row['group']) in instances and names.get(link['group']) in instances:
            supports[names[row['group']]] = (link['relation'], names[link['group']])
    return RegistrationFrame(frame, generation, 'responses_scene_assignment', assignment['request_hash'],
        instances, supports, grounding.status == 'success' and set(observation.coverage) == {'1', '2', '3'})


def delivery_observation(assignment, inventory, delivery_ids):
    proposals = {p.proposal_id: p for p in inventory if p.bbox}
    sightings, visible, departures = {}, {}, []
    unbound = False
    for group in assignment['groups']:
        key = group['history']
        if key == 'NO_BIND':
            unbound = True
            continue
        if key == 'NEW':
            continue
        rows = [proposals[p] for p in group['proposals'] if p in proposals]
        visible[key] = {row.camera_id for row in rows}
        if key in delivery_ids and rows:
            sightings[key] = {'group_id': group['group'], 'position_changed': group.get('position_changed'),
                              'boxes': {row.camera_id: list(row.bbox) for row in rows}}
    for row in assignment.get('departures', ()):
        if (row['event'] not in {'carried_out', 'conveyed_out'} or not row['visible_evidence'].strip()
                or row['site_fully_visible_and_clear'] is not True or row['outside_workspace'] is not True):
            raise ValueError('departure_evidence_unconfirmed')
        departures.append(ObservedDeparture(row['entity_id'], row['camera_id'], dict(row)))
    return DeliveryObservation(assignment['observation_id'], assignment['generation'], assignment['request_hash'],
        'openai_responses', 'responses_scene_assignment', sightings, visible, unbound, tuple(departures))
