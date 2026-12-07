"""Demo sensing: raw three-camera bootstrap and a permanent RGB scene objects."""
import hashlib
import time
from copy import deepcopy

import numpy as np

from .cameras import deproject_pixels, reference_camera
from .demo_geometry import fit_objects_table, supported_surface_points, table_height_at
from .memory_reference import current_memory_entities
from .perception import (
    Perception,
    PerceptionError,
    _readonly,
)
from .visual_identity import mask_box


TABLE_MEASUREMENT_UNCERTAINTY_M = .006


def anonymous_gripper_support(observation):
    """A head-depth support measurement for jaw motion, independent of collision-map ownership."""
    identity = {key: observation[key] for key in ('observation_id', 'generation')}
    head = observation['views']['3']
    if head.get('robot_mask_source') != 'curobo.perception.RobotSegmenter.get_robot_mask' or 'robot_mask' not in head:
        return {**identity, 'status': 'unobserved', 'reason': 'head_robot_mask_missing'}
    excluded = np.asarray(head['robot_mask'], bool).copy()
    for group in ('identity_masks', 'instance_masks'):
        for mask in head.get(group, {}).values():
            excluded |= np.asarray(mask, bool)
    try:
        fit = fit_objects_table(head, (0., 0., 1., 1.), excluded, minimum_normal_z=np.cos(np.deg2rad(15.)))
    except PerceptionError as error:
        return {**identity, 'status': 'unobserved', 'reason': str(error)}
    return {**identity, 'status': 'measured', 'source': 'head_depth_ransac_for_gripper_only',
            'camera_id': '3', 'normal': fit['normal'], 'plane_offset_m': fit['plane_offset_m'],
            'polygon_xy_m': fit['surface_polygon_world_xy_m'], 'inlier_count': fit['inlier_count'],
            'uncertainty_m': fit['fit']['distance_threshold_m']}


def remeasure_fixed_table(capture, table, dated, head_masks):
    """Measure the stationary support surface without assigning an unresolved silhouette a track ID."""
    from .temporal_geometry import unchanged_mask_rgbd

    obs_id = capture['observation_id']
    if (not head_masks or dated.get('generation') != capture['generation']
            or table.get('measurement_generation') != capture['generation']
            or dated.get('observation_id') not in (table.get('measurement_observation_id'), table.get('partial_observation_id'))
            or obs_id in (table.get('measurement_observation_id'), table.get('partial_observation_id'))):
        return None
    head, old = capture['views']['3'], dated['views'].get('3', {})
    compatible = [mask for mask in head_masks if unchanged_mask_rgbd(
        {'camera_id': '3', 'view': head, 'silhouette_mask': mask}, dated)]
    if len(compatible) != 1:
        return None
    mask = compatible[0] & old['mask'] & old['valid_depth'] & head['valid_depth']
    mask &= np.abs(head['depth_m'] - old['depth_m']) <= TABLE_MEASUREMENT_UNCERTAINTY_M
    for view in (old, head):
        if 'robot_mask' in view:
            mask &= ~np.asarray(view['robot_mask'], bool)
    try:
        measured = fit_objects_table(head, mask_box(compatible[0]), ~mask)
    except PerceptionError:
        return None
    if (abs(measured['surface_height_m'] - table['surface_height_m']) > TABLE_MEASUREMENT_UNCERTAINTY_M
            or np.dot(measured['normal'], table['normal']) < np.cos(np.deg2rad(1.))):
        return None
    return {'source': 'same_head_rgbd_table_surface', 'camera_id': '3', 'observation_id': obs_id,
            'reference_observation_id': dated['observation_id'], 'generation': capture['generation'],
            'normal': measured['normal'], 'plane_offset_m': measured['plane_offset_m'], 'inlier_count': measured['inlier_count'],
            'surface_height_m': measured['surface_height_m'], 'surface_polygon_world_xy_m': measured['surface_polygon_world_xy_m']}


class DemoPerception(Perception):

    def __init__(self, detector=None, *, robot_surface_classifier=None, cad_resolver=None):
        self.demo_tables = None
        super().__init__(detector, robot_surface_classifier=robot_surface_classifier,
            cad_resolver=cad_resolver)

    @classmethod
    def from_environment(cls):
        import os

        from .cad_perception import CadGeometryResolver

        return cls(cad_resolver=CadGeometryResolver.from_environment()
                   if os.getenv('LUNA_GEOMETRY_MODE') == 'cad_esdf' else None)

    def verify_release(self, capture, binding, reference, instruction=""):
        from .demo_transfer_verification import verify_release_result
        return verify_release_result(capture, binding)

    def bootstrap(self, capture):
        raise PerceptionError('demo_initial_observation_required')

    def _observe_entities(self, capture, instruction, checkpoint, hint, entities, reference, discovery_evidence):
        current_entities = current_memory_entities(reference, entities)
        return super()._observe_entities(capture, instruction, checkpoint, hint, current_entities,
                                         reference, discovery_evidence)

    def _record_segmentation_attempt(self, evidence, view, proposals):
        super()._record_segmentation_attempt(evidence, view, proposals)
        evidence['rgb_sha256'] = hashlib.sha256(np.ascontiguousarray(view['rgb']).tobytes()).hexdigest()
        evidence['proposals'] = []
        for proposal in proposals:
            mask = np.asarray(proposal['mask'], dtype=bool)
            if mask.shape != view['depth_m'].shape:
                raise PerceptionError('invalid_sam3_detection')
            valid = mask & view['valid_depth'] & np.isfinite(view['depth_m']) & (view['depth_m'] > 0)
            rows, columns = np.nonzero(valid)
            evidence['proposals'].append({'score': float(proposal['score']), 'mask': _readonly(mask),
                'valid_depth_mask': _readonly(valid), 'points_world_m': _readonly(deproject_pixels(view, rows, columns)),
                'pixels_rc': _readonly(np.column_stack((rows, columns))),
                'identity_status': 'unassociated_proposal'})

    def _filter_geometry_groups(self, groups, views, *, entities=None):
        for group in groups:
            entity = (entities or {}).get(group[0].get('entity_id'), {})
            diameter = None
            if self.cad_resolver and entity.get('kind') == 'bin':
                records = self.cad_resolver.matching_models(entity)
                if len(records) == 1 and (records[0].get('placement_support') or {}).get('kind') == 'interior_floor':
                    geometry = self.cad_resolver.catalog.geometry(records[0]['mesh_key'])
                    diameter = float(np.linalg.norm(np.ptp(geometry['vertices_m'], axis=0)))
            for entry in group:
                points = np.asarray(entry['points'])
                keep = supported_surface_points(points)
                frame_id = views.get(entry['camera_id'], {}).get('frame_id')
                for table in self.demo_tables['tables'].values():
                    model = table['model']
                    center, half = np.asarray(model['pose'][:2]), np.asarray(model['dims'][:2]) / 2
                    on_table = (np.all(np.abs(points[:, :2] - center) <= half + .006, axis=1)
                                & (np.abs(points[:, 2] - table_height_at(table, points[:, :2])) * table['normal'][2] <= .006))
                    keep &= ~on_table
                if diameter is not None and keep.any():
                    # A return farther than one CAD diameter from the entire majority patch
                    # cannot belong to the same rigid bin. Preserve the identity silhouette.
                    center = np.median(points[keep], axis=0)
                    distance = np.linalg.norm(points - center, axis=1)
                    radius = float(np.median(distance[keep]))
                    detached = keep & (distance > radius + diameter + self.cad_resolver.tolerance_m)
                    if detached.any():
                        keep &= ~detached
                        evidence = entry.setdefault('geometry_filter_evidence', {
                            'source': 'identity_bound_cad_depth', 'camera_id': entry['camera_id'],
                            'observation_id': frame_id, 'raw_point_count': len(points)})
                        evidence['cad_diameter_separation'] = {'diameter_m': diameter,
                            'majority_patch_radius_m': radius, 'removed_point_count': int(detached.sum())}
                if 'geometry_filter_evidence' in entry:
                    entry['geometry_filter_evidence']['retained_point_count'] = int(np.count_nonzero(keep))
                mask = np.array(entry['mask'], copy=True)
                removed = np.asarray(entry['pixels_rc'])[~keep]
                if len(removed):
                    mask[removed[:, 0], removed[:, 1]] = False
                entry['mask'] = mask
                for field in ('points', 'pixels', 'pixels_rc'):
                    entry[field] = np.asarray(entry[field])[keep]
        return groups

    def _table_for_entities(self, capture, hint, entities, reference, detections, *, background_points=()):
        reference_id = (reference or {}).get('observation_id')
        if not any(entity.get('kind') == 'table' for entity in entities.values()):
            # A measured lift reference does not own a collision layer or any head-depth pixels.
            self.demo_tables = {'source_observation_id': capture['observation_id'], 'primary_table_id': None, 'tables': {}}
            return super()._table_for_entities(capture, hint, entities, reference, detections)
        cached = (self.demo_tables or {}).get('tables', {})
        # A map-only use of this frame may have retained the older collision measurement.
        needs_visual_fit = any(
            identifier in cached and cached[identifier].get('measurement_observation_id') != reference_id
            and (reference or {}).get('identity_references', {}).get(identifier, {}).get('observation_id') == reference_id
            for identifier in hint.get('fixed_table_landing_ids', ()))
        if not cached or self.demo_tables['source_observation_id'] != reference_id or needs_visual_fit:
            measurement = capture
            historical = reference_id != capture['observation_id']
            if historical:
                measurement = hint.get('reference_capture')
                if (not measurement or measurement.get('observation_id') != reference_id
                        or measurement.get('generation') != capture.get('generation')):
                    raise PerceptionError('table_reference_capture_mismatch')
            excluded_by_camera = {}
            for camera, view in measurement['views'].items():
                excluded = np.zeros(view['depth_m'].shape, bool)
                for detection in detections if not historical else ():
                    if detection['camera_id'] == camera and detection['kind'] != 'table':
                        excluded |= detection['mask']
                if historical:
                    # These boxes only discard foreground from the historical table fit;
                    # they never generate object masks, identity or occupied-map geometry.
                    rows, columns = np.indices(excluded.shape)
                    height, width = excluded.shape
                    for entity in entities.values():
                        if entity.get('kind') == 'table' or entity.get('reference_camera_id') != camera:
                            continue
                        box = entity.get('bbox')
                        if box is not None:
                            excluded |= ((columns >= box[0] * width) & (columns < box[2] * width)
                                         & (rows >= box[1] * height) & (rows < box[3] * height))
                excluded_by_camera[camera] = excluded

            def without_robot(masks):
                ownership = self.table_robot_surface_classifier(measurement, masks)
                if ownership.get('status') == 'not_applied' and self.robot_surface_classifier is None:
                    return masks
                if ownership.get('status') != 'measured':
                    raise PerceptionError('demo_table_robot_feedback_required')
                return {key: mask & ~ownership.get('masks', {}).get(key, np.zeros(mask.shape, bool))
                        for key, mask in masks.items()}

            tables = {}
            for identifier, entity in entities.items():
                if entity.get('kind') != 'table':
                    continue
                dated = reference.get('identity_references', {}).get(identifier, {})
                views = dated.get('views', {})
                previous = (self.demo_tables or {}).get('tables', {}).get(identifier, {})
                if (hint.get('local_geometry_only') and previous
                        and previous.get('measurement_generation') == capture['generation']
                        and identifier not in hint.get('invalid_geometry_ids', ())
                        and identifier not in hint.get('fixed_table_landing_ids', ())):
                    tables[identifier] = previous
                    continue
                if dated.get('observation_id') != measurement['observation_id']:
                    if (hint.get('local_geometry_only') and identifier not in hint.get('invalid_geometry_ids', ())
                            and previous.get('measurement_generation') == capture['generation'] and previous.get('measurement_observation_id') == dated.get('observation_id')):
                        tables[identifier] = deepcopy(previous)
                        continue
                    raise PerceptionError('table_reference_capture_mismatch')
                counts = {key: np.count_nonzero(row['mask'] & measurement['views'][key]['valid_depth'])
                          for key, row in views.items() if key == '3' and row.get('mask') is not None and key in measurement['views']}
                camera = reference_camera(counts, 100)
                if camera is None:
                    raise PerceptionError('table_reference_mask_insufficient')
                view = measurement['views'][camera]
                rows, columns = np.indices(view['depth_m'].shape)
                height, width = rows.shape
                table_mask = views[camera]['mask']
                box = mask_box(table_mask)
                seed_mask = ((columns >= box[0] * width) & (columns < box[2] * width)
                    & (rows >= box[1] * height) & (rows < box[3] * height)
                    & ~excluded_by_camera[camera] & view['valid_depth'])
                seed_mask &= table_mask
                clean_seed = without_robot({camera: seed_mask})[camera]
                fitted = fit_objects_table(view, box, ~clean_seed)
                fitted.update(measurement_observation_id=measurement['observation_id'],
                    measurement_generation=measurement['generation'], surface_height_camera_id=camera,
                    foreground_exclusion_source='reference_rgb_boxes' if historical else 'current_sam3_masks')
                tables[identifier] = fitted
            primary = next(iter(tables), None)
            if primary not in tables:
                raise PerceptionError('support_table_entity_missing')
            if not self.demo_tables or self.demo_tables['tables'] != tables or self.demo_tables['primary_table_id'] != primary:
                self.demo_tables = {'source_observation_id': reference_id, 'primary_table_id': primary, 'tables': tables}
        primary = self.demo_tables['tables'][self.demo_tables['primary_table_id']]
        model = primary['model']
        return {'position': [*model['pose'][:2], primary['surface_height_m']],
                'size': [*model['dims'][:2], .006], 'surface_height_m': primary['surface_height_m'],
                'normal': primary['normal'], 'plane_offset_m': primary.get('plane_offset_m'),
                'uncertainty_m': TABLE_MEASUREMENT_UNCERTAINTY_M, 'estimated': True, 'source': primary['source']}

    def observe(self, capture, *, instruction='', checkpoint=None, source_hint=None):
        hint = deepcopy(source_hint or {})
        hint['camera_ids'] = ['1', '2', '3']
        observation = super().observe(capture, instruction=instruction, checkpoint=checkpoint, source_hint=hint)
        depth_started = time.monotonic()
        progress = hint.get('observation_progress')
        if progress:
            progress('observation_stage', '任务实例深度整理',
                     {'completed_timings_s': dict(observation['perception_timings_s'])})
        reference = observation['visual_reference']
        observation.update(object_memory_snapshot=deepcopy((reference or {}).get('object_memory_snapshot', {})),
                           demo_mapping=True, demo_tables=deepcopy(self.demo_tables))
        tables = observation['demo_tables']['tables']
        if not tables:
            observation['anonymous_gripper_support'] = anonymous_gripper_support(observation)
        for identifier in hint.get('fixed_table_landing_ids', ()):
            if len(tables) == 1 and identifier in tables:
                check = remeasure_fixed_table(observation, tables[identifier],
                    reference.get('identity_references', {}).get(identifier, {}),
                    hint['grounded_observation'].get('unbound_head_table_masks', ()))
                if check:
                    tables[identifier]['fixed_surface_check'] = check
        entities = {**current_memory_entities(reference, observation['scene_entities']),
                    **observation['visual_identity'].get('registered_entities', {})}
        observation['scene_entities'] = entities
        if capture['observation_id'] == reference.get('observation_id'):
            observation['visual_reference']['initial_instance_boxes'] = {
                camera: {identifier: mask_box(mask) for identifier, mask in view['instance_masks'].items()
                         if np.any(mask)} for camera, view in observation['views'].items()}
        for view in observation['views'].values():
            view['coverage_depth_m'] = _readonly(np.array(view['depth_m'], copy=True))
            view['coverage_valid_depth'] = _readonly(np.array(view['valid_depth'], copy=True))
        observation['depth_policy'] = 'full_view_depth_with_confirmed_instance_masks'
        observation['perception_timings_s']['task_depth_preparation'] = time.monotonic() - depth_started
        if progress:
            progress('observation_stage', '感知计算完成，更新观测记录',
                     {'completed_timings_s': dict(observation['perception_timings_s'])})
        return observation
