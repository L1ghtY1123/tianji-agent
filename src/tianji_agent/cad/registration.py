"""Bind the selected FoundationPose transform to the current CAD instance."""
import hashlib
import json
from copy import deepcopy

import numpy as np
from scipy.spatial import ConvexHull

from ..paths import PROJECT_ROOT
from ..robot.frames import points_digest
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


def measured_seed_continues(seed, motion_context, measured, identifier, generation):
    """Publication can clear initial invalidation without moving the measured object."""
    if not seed or not measured or not motion_context or motion_context.get('geometry_invalidated') is not False:
        return False
    if seed.get('motion_context') != {**motion_context, 'geometry_invalidated': True}:
        return False
    return (measured.get('instance_id') == identifier and measured.get('generation') == generation
            and measured.get('observation_id') == seed['observation_id']
            and measured.get('mesh_sha256') == seed['mesh_sha256']
            and np.array_equal(measured.get('T_world_object'), seed['T_world_object']))


class CadGeometryResolver:
    def __init__(self, catalog, pose_estimator=None):
        self.catalog, self.pose_estimator = catalog, pose_estimator
        self.confirmed_models = {}
        policy = json.loads((PROJECT_ROOT / 'config/workcell/cad-bindings.json').read_text(encoding='utf-8'))
        self.allowed_kinds = policy['allowed_subject_kinds']
        self.visible_signatures = policy['visible_signatures']

    @classmethod
    def from_environment(cls):
        return cls(CadCatalog.from_file())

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

    def matching_model(self, subject):
        """Use the instance's selected model. Color never selects geometry."""
        asset_id = subject.get('asset_id')
        if not asset_id:
            return None
        if subject.get('kind') not in self.allowed_kinds.get(asset_id, ()):
            raise ValueError('cad_subject_kind_mismatch:' + asset_id)
        return self.catalog.record(asset_id)

    def resolve(self, capture, group, target, *, instruction):
        if not group or any(entry.get('entity_id') != target['id'] for entry in group):
            raise ValueError('cad_identity_binding_required')
        for entry in group:
            view = capture['views'][entry['camera_id']]
            if (view['frame_id'] != capture['observation_id'] or view['camera_id'] != entry['camera_id']
                    or view['robot_generation'] != capture['generation']):
                raise ValueError('cad_capture_mismatch')
        generation = capture['generation']
        record = self.matching_model(target)
        cache_key = (generation, target['id'])
        evidence = {'source': target.get('asset_source'), 'instance_id': target['id'],
                    'observation_id': capture['observation_id'], 'generation': generation}
        if record is None:
            self.confirmed_models.pop(cache_key, None)
            result = deepcopy(target)
            result.pop('cad', None)
            result['cad_match'] = {'status': 'not_requested', 'geometry_policy': 'measured_obb',
                                   'evidence': evidence}
            return result
        saved = self.confirmed_models.get(cache_key)
        if saved and (saved['asset_id'] != record['asset_id']
                      or saved['source_sha256'] != record['source_sha256']):
            self.confirmed_models.pop(cache_key)
            saved = None
        evidence.update(asset_id=record['asset_id'], current_foundationpose_required=True)
        result = deepcopy(target)
        geometry = self.catalog.geometry(record['mesh_key'])
        selection = target['measurement_camera_selection']
        camera = selection['selected_camera_id']
        entry = next(row for row in group if row['camera_id'] == camera)
        view_estimation = {key: deepcopy(selection[key]) for key in (
            'policy', 'clipped_camera_ids', 'valid_depth_pixels_by_camera', 'eligible_camera_ids', 'selected_camera_id')}
        view_estimation['attempts'] = []
        seed = saved.get('pose_seed') if saved else None
        motion_history = capture.get('cad_motion_context')
        motion_context = deepcopy(motion_history.get(target['id'])) if isinstance(motion_history, dict) else None
        tracking_seed = None
        measured_continuity = measured_seed_continues(
            seed, motion_context, capture.get('measured_static_cad'), target['id'], generation)
        if (seed and motion_context is not None
                and (seed.get('motion_context') == motion_context or measured_continuity)
                and seed['mesh_sha256'] == geometry['mesh_sha256']
                and seed['observation_id'] != capture['observation_id']
                and seed['capture_time'] < capture['time']):
            tracking_seed = {**seed, 'instance_id': target['id'], 'source_sha256': record['source_sha256']}
        try:
            estimated = self._estimate_view(capture, entry, record, tracking_seed=tracking_seed)
        except (ValueError, RuntimeError, OSError) as error:
            if not (measured_continuity and tracking_seed):
                raise
            view_estimation['attempts'].append({'camera_id': camera, 'status': 'tracking_failed', 'reason': str(error)})
            estimated = self._estimate_view(capture, entry, record)
        pose = np.asarray(estimated['T_world_object'])
        source_pose = estimated['T_world_source']
        if measured_continuity and estimated.get('tracking_seed'):
            view_estimation['tracking_basis'] = 'published_pose_with_reciprocal_current_depth'
        view_estimation['attempts'].append({'camera_id': entry['camera_id'],
            'valid_depth_count': selection['valid_depth_pixels_by_camera'][camera], 'status': estimated['status'],
            'pose_evidence': deepcopy(estimated)})
        mask_evidence = [_mask_evidence(entry)]
        view = capture['views'][view_estimation['selected_camera_id']]
        match_evidence = deepcopy(evidence)
        match_evidence.update(
            historical_match_reused=saved is not None,
            match_source_observation_id=evidence['observation_id'],
            current_identity_binding={'entity_id': target['id'], 'observation_id': capture['observation_id'],
                'generation': generation, 'source': target.get('identity_source', 'preconfirmed_group'),
                'evidence': deepcopy(target.get('identity_evidence', []))})
        self.confirmed_models[cache_key] = {'asset_id': record['asset_id'],
            'source_sha256': record['source_sha256'], 'evidence': deepcopy(evidence),
            'pose_seed': {'T_world_object': pose.tolist(), 'mesh_sha256': geometry['mesh_sha256'],
                'observation_id': capture['observation_id'], 'capture_time': capture['time'],
                'motion_context': motion_context},
            'identity_constraint': {'source': 'validated_cad_model_binding',
                'asset_id': record['asset_id'], 'source_sha256': record['source_sha256'],
                'mesh_sha256': geometry['mesh_sha256'],
                'maximum_diameter_m': float(np.linalg.norm(np.ptp(geometry['vertices_m'], axis=0))),
                'validated_observation_id': capture['observation_id']}}
        world_vertices = geometry['vertices_m'] @ pose[:3, :3].T + pose[:3, 3]
        # cuRobo's direct mode records the input surface without claiming a measured fit.
        points = target['points_world_m']
        result['cad'] = {'asset_id': record['asset_id'], 'model_id': record['model_id'],
            'display_name': record['display_name'], 'source_asset_id': record.get('source_asset_id', record['asset_id']),
            'instance_id': target['id'],
            'mesh_key': record['mesh_key'], 'source_sha256': record['source_sha256'],
            'mesh_sha256': geometry['mesh_sha256'], 'T_world_source': source_pose,
            'T_world_object': pose.tolist(), 'observation_id': capture['observation_id'],
            'generation': capture['generation'], 'calibration_id': view['calibration_id'],
            'match_evidence': match_evidence, 'pose_evidence': estimated,
            'pose_validation': {'method': 'foundationpose_direct', 'status': 'accepted_by_policy',
                'accepted': True, 'post_registration_geometry_check': False,
                'surface': {'full_point_count': len(points), 'full_point_sha256': points_digest(points)}},
            'mask_evidence': mask_evidence, 'view_estimation': view_estimation,
            'shape_bounds': {'minimum_world_m': world_vertices.min(axis=0).tolist(),
                'hull_vertices_world_m': world_vertices[ConvexHull(world_vertices).vertices].tolist(),
                    'footprint_world_xy_m': world_vertices[ConvexHull(world_vertices[:, :2]).vertices, :2].tolist(),
                'maximum_world_m': world_vertices.max(axis=0).tolist(),
                'mesh_sha256': geometry['mesh_sha256'], 'T_world_object': pose.tolist()}}
        result['position'] = pose[:3, 3].tolist()
        result['position_source'] = 'registered_cad_pose'
        result.pop('cad_match', None)
        return result

    def _estimate_view(self, capture, entry, record, *, tracking_seed=None):
        view = capture['views'][entry['camera_id']]
        estimator = self.pose_estimator or CadPoseEstimator()
        options = {'tracking_seed': tracking_seed} if tracking_seed is not None else {}
        try:
            prepare = capture.get('prepare_pose_memory')
            if prepare is not None:
                prepare()
            estimated = estimator.estimate_instance(view, _identity_silhouette(entry), entry['score'],
                model_id=record['model_id'], mask_capture_id=view['frame_id'], mask_camera_id=view['camera_id'], **options)
        except (ValueError, RuntimeError, OSError) as error:
            raise ValueError('cad_pose_estimation_failed:' + str(error)) from error
        if estimated['source_sha256'] != record['source_sha256']:
            raise ValueError('cad_pose_provenance_mismatch')
        return estimated
