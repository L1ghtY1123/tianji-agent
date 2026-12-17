"""User-declared CAD bindings and measured validation of pose hypotheses."""
import hashlib
import json
import math
import os
from copy import deepcopy

import numpy as np
from scipy.spatial import ConvexHull

from foundationpose_service.contracts import validate_pose

from ..paths import PROJECT_ROOT
from .catalog import CadCatalog
from .pose_estimation import CadPoseEstimator

def _identity_silhouette(entry):
    """Keep the original silhouette for numerical FoundationPose input."""
    geometry = np.asarray(entry['mask'], dtype=bool)
    silhouette = np.asarray(entry.get('silhouette_mask', geometry), dtype=bool)
    if silhouette.shape != geometry.shape or np.any(geometry & ~silhouette):
        raise ValueError('cad_mask_provenance_invalid')
    return silhouette


def _mask_evidence(entry):
    silhouette, geometry = _identity_silhouette(entry), np.asarray(entry['mask'], dtype=bool)
    return {'camera_id': entry['camera_id'], 'source': 'identity_bound_silhouette',
            'silhouette_pixels': int(silhouette.sum()), 'geometry_pixels': int(geometry.sum()),
            'geometry_filtered_pixels': int((silhouette & ~geometry).sum()),
            'silhouette_sha256': hashlib.sha256(np.ascontiguousarray(silhouette).tobytes()).hexdigest(),
            'geometry_mask_sha256': hashlib.sha256(np.ascontiguousarray(geometry).tobytes()).hexdigest()}


def cad_tolerance_policy(geometry, configured_cap_m):
    """Tighten the existing cap for small assets; never relax configured tolerance."""
    shortest = float(np.min(np.ptp(geometry['vertices_m'], axis=0)))
    if (not math.isfinite(configured_cap_m) or not 0 < configured_cap_m <= .05
            or not math.isfinite(shortest) or shortest <= 0):
        raise ValueError('cad_validation_configuration_invalid')
    return {'role': 'upper_bound_tightening', 'configured_cap_m': configured_cap_m,
            'shortest_extent_m': shortest, 'shortest_extent_fraction': .05,
            'tolerance_m': min(configured_cap_m, .05 * shortest)}


def point_cloud_fingerprint(points):
    """Bind ordered XYZ measurements using explicit little-endian float64 bytes."""
    array = np.ascontiguousarray(points, dtype='<f8')
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError('cad_point_cloud_invalid')
    return {'point_count': len(array), 'sha256': hashlib.sha256(array.tobytes()).hexdigest()}


def published_seed_continues(seed, motion_context, published, identifier, generation):
    """Publication can clear initial invalidation without moving the measured object."""
    if not seed or not published or not motion_context or motion_context.get('geometry_invalidated') is not False:
        return False
    if seed.get('motion_context') != {**motion_context, 'geometry_invalidated': True}:
        return False
    return (published.get('instance_id') == identifier and published.get('generation') == generation
            and published.get('observation_id') == seed['observation_id']
            and published.get('mesh_sha256') == seed['mesh_sha256']
            and (published.get('pose_validation') or {}).get('accepted') is True
            and np.array_equal(published.get('T_world_object'), seed['T_world_object']))


def _surface_distances(mesh, pose, points):
    local = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
    return np.concatenate([mesh.nearest.on_surface(chunk)[1]
                           for chunk in np.array_split(local, (len(local) + 255) // 256)])


def _part_surface_check(geometry, pose, target, camera):
    import trimesh
    from ..perception.geometry.projection import DEPTH_TOLERANCE_M

    mesh = trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=False)
    points = target['points_world_m']
    distances = _surface_distances(mesh, pose, points)
    median = float(np.median(distances))
    if (not np.isfinite(distances).all() or distances.max() > .1
            or median > min(target['uncertainty_m'], DEPTH_TOLERANCE_M)):
        raise ValueError('cad_pose_depth_disagreement:' + str({camera: median}))
    return {'full_max_residual_m': float(distances.max()), 'median_residual_m_by_camera': {camera: median}}


def _table_consistent_pose(capture, pose, geometry, points, tolerance_m):
    """Disambiguate a hidden feature only when one measured support and one orientation agree."""
    from ..perception.geometry.measured_regions import region_contains_xy
    from ..perception.geometry.support_geometry import current_table_surface
    from ..perception.geometry.surfaces import table_height_at

    vertices = geometry['vertices_m']
    world = vertices @ pose[:3, :3].T + pose[:3, 3]
    tables = []
    for identifier in capture.get('demo_tables', {}).get('tables', {}):
        table = current_table_surface(capture, identifier)
        if table and region_contains_xy(world[:, :2], table['surface_polygon_world_xy_m']).all():
            tables.append((identifier, table))
    if len(tables) != 1:
        return None
    identifier, table = tables[0]
    threshold = table.get('fit', {}).get('distance_threshold_m')
    if not threshold or not np.isfinite(threshold) or threshold <= 0:
        return None

    def bottom_gap(xyz):
        return float(np.min(xyz[:, 2] - table_height_at(table, xyz[:, :2])))

    raw_gap = bottom_gap(world)
    if abs(raw_gap) <= threshold:
        return None

    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=geometry['faces'], process=False)
    observed = np.asarray(points, dtype=float)
    if len(observed) < 30 or not np.isfinite(observed).all() or bottom_gap(observed) < -threshold:
        return None
    accepted = []
    # A half turn about a local CAD axis preserves the fitted center and axis lines.
    for axis, signs in zip('xyz', ((1, -1, -1), (-1, 1, -1), (-1, -1, 1))):
        candidate = pose.copy()
        candidate[:3, :3] *= signs
        transformed = vertices @ candidate[:3, :3].T + candidate[:3, 3]
        gap = bottom_gap(transformed)
        if abs(gap) > threshold or not region_contains_xy(
                transformed[:, :2], table['surface_polygon_world_xy_m']).all():
            continue
        distances = _surface_distances(mesh, candidate, observed)
        p95 = float(np.percentile(distances, 95))
        maximum = float(distances.max())
        if not (p95 <= tolerance_m and maximum <= threshold):
            continue
        accepted.append((candidate, {
            'table_id': identifier, 'measurement_observation_id': table['measurement_observation_id'],
            'half_turn_local_axis': axis, 'raw_bottom_gap_m': raw_gap, 'bottom_gap_m': gap,
            'plane_tolerance_m': threshold, 'p95_residual_m': p95, 'full_max_residual_m': maximum}))
    return accepted[0] if len(accepted) == 1 else None


class CadGeometryResolver:
    def __init__(self, catalog, pose_estimator=None, *, tolerance_m=.015):
        self.catalog, self.pose_estimator = catalog, pose_estimator
        self.tolerance_m = tolerance_m
        self.confirmed_models = {}
        self.subject_policy = json.loads((PROJECT_ROOT / 'config/workcell/cad-bindings.json').read_text(encoding='utf-8'))

    @classmethod
    def from_environment(cls):
        return cls(CadCatalog.from_file(),
                   tolerance_m=float(os.getenv('LUNA_CAD_RESIDUAL_TOLERANCE_M', '.015')))

    def identity_constraints(self, generation):
        """Validated shape bindings only; no cached world pose assigns an identity."""
        result = {}
        for (saved_generation, identifier), saved in self.confirmed_models.items():
            if saved_generation != generation or saved['asset_id'] not in self.catalog.records:
                continue
            record = self.catalog.record(saved['asset_id'])
            if record['source_sha256'] != saved['source_sha256']:
                continue
            result[identifier] = {**deepcopy(saved['identity_constraint']),
                'instance_id': identifier, 'generation': generation}
        return result

    def matching_models(self, subject):
        declared = (subject.get('segmentation_query') or {}).get('asset_id')
        if declared:
            return [self.catalog.record(declared)]
        color = subject.get('color', 'unknown').strip().lower()
        colors, kinds = self.subject_policy['allowed_subject_colors'], self.subject_policy['allowed_subject_kinds']
        return [record for asset, record in self.catalog.records.items()
                if color in colors.get(asset, ()) and subject.get('kind') in kinds.get(asset, ())]

    def resolve(self, capture, group, target, *, instruction, visible_floor=None):
        if not group or any(entry.get('entity_id') != target['id'] for entry in group):
            raise ValueError('cad_identity_binding_required')
        for entry in group:
            view = capture['views'][entry['camera_id']]
            if (view['frame_id'] != capture['observation_id'] or view['camera_id'] != entry['camera_id']
                    or view['robot_generation'] != capture['generation']):
                raise ValueError('cad_capture_mismatch')
        generation = capture['generation']
        color = target.get('color', 'unknown').strip().lower()
        records = self.matching_models(target)
        cache_key = (generation, target['id'])
        if not records:
            self.confirmed_models.pop(cache_key, None)
            result = deepcopy(target)
            result.pop('cad', None)
            result['cad_match'] = {'status': 'not_requested', 'geometry_policy': 'measured_obb',
                'evidence': {**deepcopy(self.subject_policy), 'instance_id': target['id'],
                            'confirmed_identity_color': color},
                'observation_id': capture['observation_id'], 'generation': generation}
            return result
        self.confirmed_models = {key: value for key, value in self.confirmed_models.items()
                                 if key[0] == generation}
        if len(records) != 1:
            raise ValueError('user_declared_cad_binding_ambiguous')
        record = records[0]
        saved = self.confirmed_models.get(cache_key)
        if saved and (saved['asset_id'] != record['asset_id']
                      or saved['source_sha256'] != record['source_sha256']):
            self.confirmed_models.pop(cache_key)
            saved = None
        match = {'evidence': {**deepcopy(self.subject_policy), 'asset_id': record['asset_id'],
            'instance_id': target['id'], 'confirmed_identity_color': color,
            'observation_id': capture['observation_id'], 'generation': generation,
            'role': 'user_declared_model_binding', 'current_foundationpose_required': True}}
        result = deepcopy(target)
        geometry = self.catalog.geometry(record['mesh_key'])
        tolerance_policy = cad_tolerance_policy(geometry, self.tolerance_m)
        tolerance_m = tolerance_policy['tolerance_m']
        selection = target['measurement_camera_selection']
        camera = selection['selected_camera_id']
        entry = next(row for row in group if row['camera_id'] == camera)
        is_part = target.get('kind') == 'object'
        view_estimation = {key: deepcopy(selection[key]) for key in (
            'policy', 'clipped_camera_ids', 'valid_depth_pixels_by_camera', 'eligible_camera_ids', 'selected_camera_id')}
        view_estimation['attempts'] = []
        seed = saved.get('pose_seed') if saved else None
        motion_history = capture.get('cad_motion_context')
        motion_context = deepcopy(motion_history.get(target['id'])) if isinstance(motion_history, dict) else None
        tracking_seed = None
        published_continuity = published_seed_continues(
            seed, motion_context, capture.get('measured_static_cad'), target['id'], generation)
        if (seed and motion_context is not None
                and (seed.get('motion_context') == motion_context or published_continuity)
                and seed['mesh_sha256'] == geometry['mesh_sha256']
                and seed['observation_id'] != capture['observation_id']
                and seed['capture_time'] < capture['time']):
            tracking_seed = {**seed, 'instance_id': target['id'], 'source_sha256': record['source_sha256']}
        fixed = capture.get('depth_confirmed_published_pose')
        bin_floor = target.get('kind') == 'bin' and (record.get('placement_support') or {}).get('kind') == 'interior_floor'
        if bin_floor and fixed and (fixed.get('pose_validation', {}).get('floor_fit') or {}).get('source') != 'same_capture_catalog_floor_and_rim':
            fixed = None
        if (camera == '3' and fixed and fixed['instance_id'] == target['id'] and fixed['mesh_sha256'] == geometry['mesh_sha256']
                and fixed['source_sha256'] == record['source_sha256'] and fixed['pose_validation']['accepted']):
            pose = validate_pose(fixed['T_world_object'])
            source_pose = validate_pose(fixed['T_world_source'])
            estimated = {'source': 'published_pose_confirmed_by_head_rgbd', 'camera_id': '3',
                         'geometry_observation_id': fixed.get('pose_evidence', {}).get('geometry_observation_id',
                                                                                     fixed['observation_id']),
                         'capture_id': capture['observation_id']}
            validation = {**deepcopy(fixed['pose_validation']),
                          'measurement_observation_id': estimated['geometry_observation_id'],
                          'current_confirmation': estimated['source'],
                          'surface': {**fixed['pose_validation'].get('surface', {}),
                                      'full_point_count': len(target['points_world_m']),
                                      'full_point_sha256': point_cloud_fingerprint(target['points_world_m'])['sha256']}}
            view_estimation['policy'] = estimated['source']
        else:
            try:
                estimated, pose, source_pose, validation = self._estimate_view(
                    capture, target, entry, record, geometry, tracking_seed=tracking_seed)
            except (ValueError, RuntimeError, OSError) as error:
                if not (published_continuity and tracking_seed):
                    raise
                view_estimation['attempts'].append({'camera_id': camera, 'status': 'tracking_failed', 'reason': str(error)})
                estimated, pose, source_pose, validation = self._estimate_view(capture, target, entry, record, geometry)
            if bin_floor:
                from ..perception.geometry.bin_pose import align_bin_pose
                from .placement_region import catalog_bin_interior
                from ..perception.geometry.cameras import deproject_view

                view = capture['views'][camera]
                points = deproject_view(view, entry['mask'])
                sources = {camera: (points, view, _identity_silhouette(entry))}
                interior = catalog_bin_interior(self.catalog.resource_root, record['asset_id'], record['mesh_key'],
                                                geometry['mesh_sha256'])
                fit = align_bin_pose(pose, interior, geometry, sources, capture['observation_id'], tolerance_m, camera)
                if fit is None:
                    raise ValueError('bin_pose_floor_and_rim_unobservable:' + str(target['id']))
                pose, floor_fit = fit
                validation = {'status': 'validated', 'accepted': True, 'method': 'foundationpose_with_measured_bin_floor',
                    'floor_fit': floor_fit, 'post_registration_geometry_check': True,
                    'surface': {**validation['surface'], 'tolerance_m': tolerance_m},
                    'limitations': ['hidden_surfaces_are_model_prior']}
            elif is_part:
                solution = _table_consistent_pose(capture, pose, geometry, target['points_world_m'], tolerance_m)
                if solution is not None:
                    pose, fit = solution
                surface = _part_surface_check(geometry, pose, target, camera)
                validation = {'status': 'validated', 'accepted': True, 'post_registration_geometry_check': True,
                    'method': 'foundationpose_with_measured_depth',
                    'surface': {**validation['surface'], **surface, 'tolerance_m': target['uncertainty_m']},
                    'limitations': ['hidden_surfaces_are_model_prior']}
                if solution is not None:
                    validation.update(method='foundationpose_with_measured_table', table_fit=fit)
            if validation.get('post_registration_geometry_check'):
                source_pose = pose @ np.linalg.inv(geometry['T_source_canonical_m'])
                estimated = {**estimated, 'foundationpose_raw_transforms': {
                    key: estimated[key] for key in ('T_world_object', 'T_world_source', 'T_camera_object')},
                    'T_world_object': pose.tolist(), 'T_world_source': source_pose.tolist(),
                    'T_camera_object': (np.linalg.inv(capture['views'][camera]['T_world_camera']) @ pose).tolist()}
        if published_continuity and estimated.get('tracking_seed'):
            view_estimation['tracking_basis'] = 'published_pose_with_reciprocal_current_depth'
        view_estimation['attempts'].append({'camera_id': entry['camera_id'],
            'valid_depth_count': selection['valid_depth_pixels_by_camera'][camera], 'status': validation['status'],
            'pose_evidence': deepcopy(estimated), 'pose_validation': deepcopy(validation)})
        mask_evidence = [_mask_evidence(entry)]
        view = capture['views'][view_estimation['selected_camera_id']]
        match_evidence = deepcopy(match['evidence'])
        match_evidence.update(
            historical_match_reused=saved is not None,
            match_source_observation_id=match['evidence'].get('observation_id'),
            current_identity_binding={'entity_id': target['id'], 'observation_id': capture['observation_id'],
                'generation': generation, 'source': target.get('identity_source', 'preconfirmed_group'),
                'evidence': deepcopy(target.get('identity_evidence', []))})
        if visible_floor is not None:
            patch = visible_floor.result()
            if patch is not None:
                result['placement_reference'] = patch
        self.confirmed_models[cache_key] = {'asset_id': record['asset_id'],
            'source_sha256': record['source_sha256'], 'evidence': deepcopy(match['evidence']),
            'pose_seed': {'T_world_object': pose.tolist(), 'mesh_sha256': geometry['mesh_sha256'],
                'observation_id': capture['observation_id'], 'capture_time': capture['time'],
                'motion_context': motion_context},
            'identity_constraint': {'source': 'validated_cad_model_binding',
                'asset_id': record['asset_id'], 'source_sha256': record['source_sha256'],
                'mesh_sha256': geometry['mesh_sha256'],
                'maximum_diameter_m': float(np.linalg.norm(np.ptp(geometry['vertices_m'], axis=0))),
                'surface_tolerance_m': tolerance_m,
                'validated_observation_id': capture['observation_id']}}
        world_vertices = geometry['vertices_m'] @ pose[:3, :3].T + pose[:3, 3]
        result['cad'] = {'asset_id': record['asset_id'], 'model_id': record['model_id'],
            'display_name': record['display_name'], 'source_asset_id': record.get('source_asset_id', record['asset_id']),
            'instance_id': target['id'],
            'mesh_key': record['mesh_key'], 'source_sha256': record['source_sha256'],
            'mesh_sha256': geometry['mesh_sha256'], 'T_world_source': source_pose.tolist(),
            'T_world_object': pose.tolist(), 'observation_id': capture['observation_id'],
            'generation': capture['generation'], 'calibration_id': view['calibration_id'],
            'match_evidence': match_evidence, 'pose_validation': validation, 'pose_evidence': estimated,
            'mask_evidence': mask_evidence, 'view_estimation': view_estimation,
            'shape_bounds': {'minimum_world_m': world_vertices.min(axis=0).tolist(),
                'hull_vertices_world_m': world_vertices[ConvexHull(world_vertices).vertices].tolist(),
                    'footprint_world_xy_m': world_vertices[ConvexHull(world_vertices[:, :2]).vertices, :2].tolist(),
                'maximum_world_m': world_vertices.max(axis=0).tolist(),
                'mesh_sha256': geometry['mesh_sha256'], 'T_world_object': pose.tolist()}}
        result['position'] = pose[:3, 3].tolist()
        result['position_source'] = 'registered_cad_pose'
        result.pop('cad_match', None)
        from .placement_region import complete_placement_reference

        result = complete_placement_reference(result, geometry, tolerance_m,
                                              support_spec=record.get('placement_support'))
        return result

    def _estimate_view(self, capture, target, entry, record, geometry, *, tracking_seed=None):
        view = capture['views'][entry['camera_id']]
        estimator = self.pose_estimator or CadPoseEstimator()
        options = {'tracking_seed': tracking_seed} if tracking_seed is not None else {}
        hypothesis = entry.get('pose_hypothesis') or {}
        reuse = (hypothesis.get('status') == 'estimated'
            and hypothesis.get('observation_id') == capture['observation_id']
            and hypothesis.get('generation') == capture['generation']
            and hypothesis.get('camera_id') == entry['camera_id']
            and hypothesis.get('calibration_id') == view['calibration_id']
            and hypothesis.get('mask_sha256') == hashlib.sha256(_identity_silhouette(entry).tobytes()).hexdigest()
            and hypothesis.get('mesh_sha256') == geometry['mesh_sha256']
            and hypothesis.get('source_sha256') == record['source_sha256'])
        try:
            if reuse:
                estimated = deepcopy(hypothesis['estimated'])
            else:
                prepare = capture.get('prepare_pose_memory')
                if prepare is not None:
                    prepare()
                estimated = estimator.estimate_instance(view, _identity_silhouette(entry), entry['score'],
                    model_id=record['model_id'], mask_capture_id=view['frame_id'], mask_camera_id=view['camera_id'], **options)
        except (ValueError, RuntimeError, OSError) as error:
            raise ValueError('cad_pose_estimation_failed:' + str(error)) from error
        if (estimated['source_sha256'] != record['source_sha256'] or estimated['model_id'] != record['model_id']
                or estimated['capture_id'] != view['frame_id'] or estimated['camera_id'] != view['camera_id']
                or estimated['robot_generation'] != capture['generation']
                or estimated['calibration_id'] != view['calibration_id']):
            raise ValueError('cad_pose_provenance_mismatch')
        source_from_canonical = validate_pose(estimated['T_source_canonical_m'])
        if not np.allclose(source_from_canonical, geometry['T_source_canonical_m'], atol=1e-6):
            raise ValueError('cad_pose_source_frame_mismatch')
        pose = validate_pose(estimated['T_world_object'])
        source_pose = pose @ np.linalg.inv(source_from_canonical)
        if not np.allclose(source_pose, validate_pose(estimated['T_world_source']), atol=1e-6):
            raise ValueError('cad_pose_world_source_mismatch')
        validation = {'status': 'accepted_by_policy', 'accepted': True,
            'method': 'foundationpose_direct', 'post_registration_geometry_check': False,
            'assumption': 'user_authorized_foundationpose_pose_is_accurate',
            'surface': {'full_point_count': len(target['points_world_m']),
                'full_point_sha256': point_cloud_fingerprint(target['points_world_m'])['sha256']},
            'limitations': ['pose_not_rechecked_against_mask_or_depth', 'hidden_surfaces_are_model_prior']}
        return estimated, pose, source_pose, validation
