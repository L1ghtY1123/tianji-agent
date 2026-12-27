"""Three-camera workspace perception and evidence for permanent object identities."""
import hashlib
import time
from copy import deepcopy

import numpy as np

from .geometry.cameras import deproject_pixels
from .geometry.projection import DEPTH_TOLERANCE_M
from .geometry.surfaces import fit_objects_table, supported_surface_points, table_surface_mask
from .pipeline import Perception, _readonly
from .errors import PerceptionError
from .instances.image_masks import mask_box


TABLE_MEASUREMENT_UNCERTAINTY_M = .006


def _measure_support_table(capture, identifier, entities, tables, masks):
    """Fit a currently referenced support before computing the workspace surface."""
    from .geometry.support_geometry import current_table_surface

    prior = tables.get(identifier)
    if not prior or current_table_surface({**capture, 'demo_tables': {'tables': tables}}, identifier):
        return
    frame, generation = capture['observation_id'], capture['generation']
    entity = entities[identifier]
    if prior.get('measurement_generation') != generation or entity.get('reference_observation_id') != frame:
        return
    camera = '3'
    view = capture['views'][camera]
    mask, robot = masks.get(identifier), view.get('robot_mask')
    if (view.get('frame_id') != frame or view.get('robot_generation') != generation
            or mask is None or robot is None or not np.any(mask)):
        return
    excluded = ~np.asarray(mask, dtype=bool) | np.asarray(robot, dtype=bool)
    for other, pixels in masks.items():
        if other != identifier:
            excluded |= pixels
    try:
        fresh = fit_objects_table(view, mask_box(mask), excluded)
    except (KeyError, ValueError, PerceptionError):
        return
    fresh.update(measurement_observation_id=frame, measurement_generation=generation,
                 surface_height_camera_id=camera, capture_time_s=view['capture_time'])
    tables[identifier] = fresh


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


class WorkspacePerception(Perception):

    @classmethod
    def from_environment(cls):
        import os

        from ..cad.registration import CadGeometryResolver

        return cls(cad_resolver=CadGeometryResolver.from_environment()
                   if os.getenv('LUNA_GEOMETRY_MODE') == 'cad_esdf' else None)

    def bootstrap(self, capture):
        raise PerceptionError('demo_initial_observation_required')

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

    def _filter_geometry_groups(self, groups, views, entities, tables):
        for group in groups:
            entity = entities.get(group[0].get('entity_id'), {})
            diameter = None
            if self.cad_resolver and entity.get('kind') == 'bin':
                record = self.cad_resolver.matching_model(entity)
                if record and (record.get('placement_support') or {}).get('kind') == 'interior_floor':
                    geometry = self.cad_resolver.catalog.geometry(record['mesh_key'])
                    diameter = float(np.linalg.norm(np.ptp(geometry['vertices_m'], axis=0)))
            for entry in group:
                points = np.asarray(entry['points'])
                keep = supported_surface_points(points)
                frame_id = views.get(entry['camera_id'], {}).get('frame_id')
                for table in tables.values():
                    keep &= ~table_surface_mask(points, table, TABLE_MEASUREMENT_UNCERTAINTY_M)
                if diameter is not None and keep.any():
                    # A return farther than one CAD diameter from the entire majority patch
                    # cannot belong to the same rigid bin. Preserve the identity silhouette.
                    center = np.median(points[keep], axis=0)
                    distance = np.linalg.norm(points - center, axis=1)
                    radius = float(np.median(distance[keep]))
                    detached = keep & (distance > radius + diameter + DEPTH_TOLERANCE_M)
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

    def _table_for_entities(self, capture, hint, entities, reference, detections):
        if not any(entity.get('kind') == 'table' for entity in entities.values()):
            return super()._table_for_entities(capture, hint, entities, reference, detections)
        frame = capture['observation_id']
        view = capture['views']['3']
        excluded = np.zeros(view['depth_m'].shape, bool)
        for detection in detections:
            if detection['camera_id'] == '3' and detection['kind'] != 'table':
                excluded |= detection['mask']
        tables = {}
        for identifier, entity in entities.items():
            if entity.get('kind') != 'table':
                continue
            dated = reference.get('identity_references', {}).get(identifier, {})
            mask = dated.get('views', {}).get('3', {}).get('mask')
            previous = (entity.get('geometry_reference') or {}).get('table')
            measured = (identifier not in hint['grounded_observation']['head_fragments']
                        and dated.get('observation_id') == frame and mask is not None
                        and np.count_nonzero(mask & view['valid_depth']) >= 100)
            usable = (previous and previous['surface_height_camera_id'] == '3'
                      and previous['measurement_generation'] == capture['generation']
                      and identifier not in hint['invalid_geometry_ids'])
            if usable and (not measured or previous['measurement_observation_id'] == frame):
                tables[identifier] = previous
                continue
            if not measured:
                raise PerceptionError('table_reference_mask_insufficient')
            seed = mask & ~excluded & view['valid_depth']
            ownership = self.table_robot_surface_classifier(capture, {'3': seed})
            if ownership.get('status') != 'measured' or '3' not in ownership.get('masks', {}):
                raise PerceptionError('demo_table_robot_feedback_required')
            clean = seed & ~ownership['masks']['3']
            try:
                fitted = fit_objects_table(view, mask_box(mask), ~clean)
            except PerceptionError as error:
                if not usable or str(error) not in {'demo_objects_table_unobservable', 'demo_objects_table_footprint_insufficient'}:
                    raise
                tables[identifier] = previous
                continue
            fitted.update(measurement_observation_id=frame, capture_time_s=view['capture_time'],
                measurement_generation=capture['generation'], surface_height_camera_id='3',
                foreground_exclusion_source='current_sam3_masks')
            tables[identifier] = fitted
        grounded = hint['grounded_observation']
        if support := grounded.get('measure_table_id'):
            _measure_support_table(capture, support, entities, tables, grounded['visual_masks']['3'])
        primary_id = next(iter(tables))
        primary = tables[primary_id]
        model = primary['model']
        surface = {'position': [*model['pose'][:2], primary['surface_height_m']],
                'size': [*model['dims'][:2], .006], 'surface_height_m': primary['surface_height_m'],
                'normal': primary['normal'], 'plane_offset_m': primary.get('plane_offset_m'),
                'uncertainty_m': TABLE_MEASUREMENT_UNCERTAINTY_M, 'estimated': True, 'source': primary['source']}

        return surface, {'source_observation_id': primary['measurement_observation_id'],
                         'primary_table_id': primary_id, 'tables': tables}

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
                           demo_mapping=True)
        tables = observation['demo_tables']['tables']
        if not tables:
            observation['anonymous_gripper_support'] = anonymous_gripper_support(observation)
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
