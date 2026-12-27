"""Commit physical instance registrations atomically in the current experiment."""
from copy import deepcopy

from .contracts import RegistrationFrame
from .deliveries import confirmed_deliveries, last_delivery, unconfirmed_deliveries
from .objects import restored_object_record


class ObjectRegistrar:
    def __init__(self, database):
        self._database = database
        self.world_key = None

    def entities(self):
        return {row['id']: restored_object_record(row).model_dump(mode='json', exclude_none=True)
                for row in self._database.entities(world_key=self.world_key) if row.get('status', 'active') == 'active'}

    def commit_grounding(self, capture, frame: RegistrationFrame, *, expected_revision, searched_ids=None):
        """The database checks revision and allocates permanent IDs in a single transaction."""
        if (frame.observation_id != capture['observation_id'] or frame.generation != capture['generation']
                or not frame.source or not frame.request_hash):
            raise ValueError('grounding_capture_mismatch')
        owners = [item.entity_id for item in frame.instances.values() if item.entity_id is not None]
        if len(owners) != len(set(owners)):
            raise ValueError('duplicate_permanent_group_identity')
        selected = set(frame.instances)
        group_ids, events, pending_supports = {}, [], {}
        masks = {camera: {} for camera in capture['views']}
        with self._database.transaction():
            stored = self.entities()
            delivered = confirmed_deliveries(stored)
            surveyed = {i: row for i, row in stored.items() if searched_ids is None or i in searched_ids}
            unconfirmed = unconfirmed_deliveries(capture, frame.full_survey, surveyed, set(owners) | delivered.keys())
            prior = self._database.grounding_ids(selected)
            if (unconfirmed or not selected or set(prior) != selected) and self._database.revision != expected_revision:
                raise ValueError('grounding_database_revision_changed')
            self._database.store_capture(capture, {cam for item in frame.instances.values() for cam in item.boxes})
            for group_id in sorted(selected):
                instance = frame.instances[group_id]
                measurement = instance.measurement
                if group_id in prior:
                    identifier = prior[group_id]
                    if instance.entity_id is not None and instance.entity_id != identifier:
                        raise ValueError('grounding_replay_identity_conflict')
                    current = stored[identifier]
                    if (measurement and current.get('reference_observation_id') == frame.observation_id
                            and (current.get('last_position_measurement') or {}).get('observation_id') != frame.observation_id):
                        if self._database.revision != expected_revision:
                            raise ValueError('grounding_database_revision_changed')
                        events.append((identifier, 'surface:' + group_id, 'instance_surface_measured',
                            {'last_position_measurement': measurement},
                            {'group_id': group_id, 'geometry': instance.evidence['geometry']}))
                        for camera, mask in instance.masks.items():
                            masks[camera][identifier] = mask
                    group_ids[group_id] = identifier
                    continue
                boxes, reference_camera = instance.boxes, instance.reference_camera
                identifier = instance.entity_id
                if identifier is not None and identifier not in stored:
                    raise ValueError('historical_instance_no_longer_active')
                item = deepcopy(stored.get(identifier, {}))
                item.pop('id', None)
                attributes = instance.attributes
                if identifier is None:
                    kind, color = attributes['kind'], attributes['color']
                    item.update(kind=kind, color=color, description=attributes.get('description', ''),
                        roles=['table', 'collision'] if kind == 'table' else
                              ['container', 'collision'] if kind == 'bin' else ['collision'],
                        world_key=self.world_key, appearance_keywords=[])
                elif instance.update_description:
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
                if instance.position_changed and item.get('confirmed_observation_id') != frame.observation_id:
                    item.update(geometry_reference=None, current_region=None, confirmed_observation_id=None,
                                observed_support=None, transport_status='position_unconfirmed')
                item.update(reference_camera_id=reference_camera, reference_observation_id=frame.observation_id,
                    bbox=boxes[reference_camera], identity_source=frame.source,
                    registration_basis=frame.source, visibility='visible', observation_id=frame.observation_id,
                    identity_request_hash=frame.request_hash,
                    current_identity_proposal={'source': frame.source, 'observation_id': frame.observation_id,
                        'generation': frame.generation, 'boxes': boxes, 'group_id': group_id,
                        'position_changed': instance.position_changed})
                if measurement:
                    item['last_position_measurement'] = measurement
                delivery = last_delivery(item)
                if (delivery and identifier not in delivered and delivery[0]['observation_id'] != frame.observation_id
                        and item.get('confirmed_observation_id') != frame.observation_id):
                    item.update(current_region=None, confirmed_observation_id=None)
                if identifier is None:
                    item['initial_reference'] = {key: deepcopy(item[key]) for key in (
                        'reference_camera_id', 'reference_observation_id', 'bbox', 'identity_request_hash',
                        'current_identity_proposal', 'world_key')}
                    item['initial_reference'].update(instance.initial_reference)
                    identifier = self._database.allocate(str(self.world_key) + ':' + group_id, item)
                group_ids[group_id] = identifier
                for camera, mask in instance.masks.items():
                    masks[camera][identifier] = mask
                pending_supports[group_id] = dict(instance.evidence)
                events.append((identifier, 'rgbd-grounding:' + group_id, 'instance_rgbd_grounded', item,
                               pending_supports[group_id]))
            for group_id, evidence in pending_supports.items():
                if group_id in frame.supports:
                    relation, support = frame.supports[group_id]
                    evidence['support'] = {'relation': relation, 'source_id': group_ids[support]}
            self._database.store_instance_masks(capture, {'observation_id': frame.observation_id,
                'generation': frame.generation, 'views': {camera: {'identity_masks': value}
                                                               for camera, value in masks.items()}})
            visible_ids = set(group_ids.values())
            for identifier, previous in surveyed.items():
                if identifier in unconfirmed:
                    events.append((identifier, 'post-release-unconfirmed:' + frame.observation_id,
                        'post_release_position_unconfirmed', {'visibility': 'unseen', 'current_region': None,
                            'confirmed_observation_id': None}, unconfirmed[identifier]))
                elif identifier not in visible_ids and previous.get('visibility') != 'unseen':
                    events.append((identifier, 'scene-unseen:' + frame.observation_id,
                        'scene_visibility', {'visibility': 'unseen'},
                        {'observation_id': frame.observation_id, 'reason': 'not_confirmed_in_current_scene',
                         'old_pose_is_current_measurement': False}))
            self._database.record_many(events)
            entities = self.entities()
            lost_entities = {row['id']: row for row in self._database.entities(world_key=self.world_key) if row.get('status') == 'lost'}
        return {'entities': entities, 'group_ids': group_ids, 'lost_entities': lost_entities,
                'unconfirmed_deliveries': unconfirmed,
                'searched_ids': searched_ids}
