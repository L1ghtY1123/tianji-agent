"""SAM3 RGB masks and measured RGBD geometry for Responses-assigned identities.

No simulator object identifiers, editor metadata, or generated primitive clouds
cross this boundary. Incomplete views remain measured partial surfaces.
"""

import hashlib
import os
import time
from collections import OrderedDict
from copy import deepcopy

import numpy as np
from sam3_service.image_client import Sam3Error, Sam3ImageClient
from sam3_service.wire import MODEL_IDENTITY as SAM3_MODEL_IDENTITY
from scipy.ndimage import binary_erosion, label
from scipy.spatial import cKDTree

from .cameras import deproject_pixels, deproject_view
from .object_surface import first_voxel_indices as _first_voxel_indices
from .core.grounding import with_declared_color
from .placement import measured_source_relationships, public_relationships
from .robot_surface import own_robot_surface_pixels
from .table_markers import detect_table_markers


class PerceptionError(RuntimeError):
    """Sensor, detector, geometry, or association lacks required evidence."""

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details


def _readonly(array):
    result = np.ascontiguousarray(array).copy()
    result.flags.writeable = False
    return result


def _validate_capture(capture):
    try:
        if set(capture["views"]) != {"1", "2", "3"}:
            raise PerceptionError("three registered RGBD views are required")
        calibration_ids = set()
        for camera_id, view in capture["views"].items():
            if (view["camera_id"] != camera_id or view["frame_id"] != capture["observation_id"]
                    or view["robot_generation"] != capture["generation"]
                    or not np.isfinite(view['capture_time']) or abs(view['capture_time'] - capture['time']) > .020001):
                raise PerceptionError("RGBD views must use the same capture identity and synchronized timestamps")
            if not view['calibration_id'] or view['geometry_revision'] != capture['geometry_revision']:
                raise PerceptionError('RGBD calibration revision mismatch')
            calibration_ids.add(view['geometry_revision'])
            rgb, depth, valid = view["rgb"], view["depth_m"], view["valid_depth"]
            intrinsics = view["intrinsics"]
            shape = (intrinsics["height"], intrinsics["width"])
            transform = np.asarray(view["T_world_camera"], dtype=float)
            if (rgb.dtype != np.uint8 or rgb.shape != shape + (3,) or depth.shape != shape or valid.shape != shape
                    or valid.dtype != bool or view.get("registered_to") != "rgb"
                    or transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1])
                    or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                    or min(intrinsics["fx"], intrinsics["fy"]) <= 0
                    or any(not np.isfinite(intrinsics[key]) for key in ("fx", "fy", "cx", "cy"))):
                raise PerceptionError("invalid registered RGBD calibration or array")
            for arm, feedback in view['arms'].items():
                if not np.allclose(view["robot_joints_deg"][arm], np.degrees(feedback["joints_rad"]), atol=1e-6):
                    raise PerceptionError("RGBD robot feedback does not match captured telemetry")
        if len(calibration_ids) != 1:
            raise PerceptionError("RGBD calibration identity mismatch")
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise PerceptionError("invalid registered RGBD capture") from error


def _voxel_points(points, resolution=.001):
    return np.asarray(points)[_first_voxel_indices(points, resolution)].astype(np.float32)


def _horizontal_bin_points(tree, points, indices):
    if not len(indices):
        return indices
    distances, neighbours = tree.query(points[indices], k=16)
    dense = distances[:, -1] <= .03
    if not dense.any():
        return indices[:0]
    local = points[neighbours[dense]]
    centred = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centred, centred) / 16
    values, vectors = np.linalg.eigh(covariance)
    horizontal = ((np.abs(vectors[:, 2, 0]) >= np.cos(np.deg2rad(15.)))
                  & (values[:, 1] > 1e-8) & (values[:, 0] <= .15 * values[:, 1]))
    return indices[dense][horizontal]


def _lowest_supported_floor(points, table):
    from .demo_geometry import table_height_at
    normal_z = table.get('normal', [0., 0., 1.])[2]
    outside = np.abs(points[:, 2] - table_height_at(table, points[:, :2])) * normal_z > max(.002, table.get("uncertainty_m", .003))
    indices = np.flatnonzero(outside)
    levels = np.round(points[indices, 2] / .002)
    heights, counts = np.unique(levels, return_counts=True)
    possible = heights[counts >= 30]
    if not len(possible):
        return indices[:0]
    tree = cKDTree(points)
    # A level needs 30 horizontal samples. Inspect ascending batches and stop
    # once the lowest qualifying level is proved. Neighbours always come from the full cloud.
    for start in range(0, len(possible), 8):
        batch = possible[start:start + 8]
        in_batch = np.isin(levels, batch)
        supported = _horizontal_bin_points(tree, points, indices[in_batch])
        heights, counts = np.unique(np.round(points[supported, 2] / .002), return_counts=True)
        qualifying = heights[counts >= 30]
        if len(qualifying):
            z = qualifying[0] * .002
            near = np.abs(points[indices, 2] - z) <= .003
            extra = _horizontal_bin_points(tree, points, indices[near & ~in_batch])
            return np.sort(np.concatenate((supported[np.abs(points[supported, 2] - z) <= .003], extra)))
    return indices[:0]


def measured_bin_reference(points_world_m, table, point_sources=None):
    """Locate a measured horizontal floor patch; no cavity, walls or pose fit.

    A horizontal patch needs measured higher bin context to distinguish its
    role from an isolated top rim. No complete interior or capacity is inferred.
    """
    points = np.asarray(points_world_m, dtype=float)
    if len(points) < 30:
        return None
    selected = _lowest_supported_floor(points, table)
    if not len(selected):
        return None
    floor = points[selected]
    interior_distances = np.linalg.norm(floor[:, :2] - floor[:, :2].mean(axis=0), axis=1)
    # Complementary views can leave an observation gap at the visible centre.
    # Choose a nearby actual sample with local plane density; never interpolate
    # into the gap. Higher bin context below still distinguishes a floor from
    # an isolated top rim, including a rim with a sparse central outlier.
    floor_distances = cKDTree(floor).query(floor, k=5)[0]
    support_radius = np.clip(2.5 * np.median(floor_distances[:, 1]), .005, .015)
    locally_supported = np.flatnonzero(floor_distances[:, -1] <= support_radius)
    if not len(locally_supported):
        return None
    if point_sources is not None:
        head_support = locally_supported[point_sources['camera_ids'][selected[locally_supported]] == '3']
        if len(head_support):
            locally_supported = head_support
    central_index = locally_supported[np.argmin(interior_distances[locally_supported])]
    reference_index = selected[central_index]
    position = points[reference_index].tolist()
    # A dense partial rim can also have central samples. Require a visible
    # higher wall/rim fragment from this same semantic instance; a horizontal
    # patch alone cannot establish its role as a floor. One fragment suffices,
    # and isolated high outliers do not supply the missing context.
    height_separation = max(.006, 2 * table.get("uncertainty_m", .003))
    higher_indices = np.flatnonzero(points[:, 2] > position[2] + height_separation)
    if len(higher_indices) < 10:
        return None
    higher_distances = cKDTree(points[higher_indices]).query(points[higher_indices], k=5)[0]
    supported_higher = higher_indices[higher_distances[:, -1] <= .015]
    if len(supported_higher) < 10:
        return None
    sources = {"point_count": len(selected), "point_indices": selected.tolist(),
               "higher_context_point_indices": supported_higher.tolist()}
    if point_sources is not None:
        sources["camera_ids"] = sorted(set(point_sources["camera_ids"][selected].tolist()))
        sources["reference_camera_id"] = str(point_sources["camera_ids"][reference_index])
        sources["reference_pixel_rc"] = point_sources["pixels_rc"][reference_index].tolist()
    from .measured_regions import supported_floor_rectangle

    region = supported_floor_rectangle(floor[:, :2])
    if region is None:
        return None
    from scipy.spatial import ConvexHull

    # Source relationships use the measured extent, independently of the
    # rectangle selected for the shared placement layout.
    observed_floor_hull = floor[ConvexHull(floor[:, :2]).vertices, :2].tolist()
    return {"position_world_m": position, "floor_z_m": position[2],
            'observed_floor_hull_world_xy_m': observed_floor_hull,
            "region_polygon_world_xy_m": region['polygon_world_xy_m'], 'region_measurement': region,
            "source": "sam3_bin_mask_and_measured_horizontal_floor_patch",
            "measurement_sources": sources}


def _estimate_table(points):
    if len(points) < 100:
        raise PerceptionError("table_unobservable")
    # Select the dominant horizontal level in measured workspace background.
    levels = np.round(points[:, 2] / .004).astype(np.int64)
    unique, counts = np.unique(levels, return_counts=True)
    level = unique[np.argmax(counts)]
    surface = points[np.abs(points[:, 2] - level * .004) <= .006]
    if len(surface) < 100:
        raise PerceptionError("table_unobservable")
    low, high = surface.min(axis=0), surface.max(axis=0)
    z = float(np.median(surface[:, 2]))
    return {"position": [float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2), z],
            "size": [float(high[0] - low[0]), float(high[1] - low[1]), .006],
            "surface_height_m": z, "uncertainty_m": max(.003, float(np.std(surface[:, 2])) * 3),
            "estimated": True, "source": "measured_horizontal_workspace_plane",
            "points_world_m": _readonly(_voxel_points(surface))}


def _estimate_object(group, table, *, color='unknown', observation_provenance=None, views=None, fuse_views=True):
    from .object_obb import fit_object_obb
    from .object_surface import measured_mask_surface

    provenance = deepcopy(observation_provenance or {})
    depth_counts = {}
    for entry in group:
        camera = entry['camera_id']
        if views is None:
            depth_counts[camera] = len(entry['points'])
        else:
            view = views[camera]
            mask = entry['silhouette_mask']
            depth_counts[camera] = int(np.count_nonzero(
                mask & view['valid_depth'] & np.isfinite(view['depth_m']) & (view['depth_m'] > 0)))
    try:
        points, camera_ids, pixels_rc, selection, assumptions = measured_mask_surface(
            group, table, provenance, fuse_views=fuse_views, depth_counts=depth_counts)
    except ValueError as error:
        raise PerceptionError(str(error)) from error
    identifier = group[0]['entity_id']
    selected_camera = selection['selected_camera_id']
    contributing = selection['contributing_camera_ids']
    selected = next(row for row in group if row['camera_id'] == selected_camera)
    kind = selected['kind']
    centroid = points.mean(axis=0, dtype=np.float64).tolist()
    point_sources = {'source': 'associated_mask_rgbd', 'frame': 'world', 'instance_id': identifier,
                     'camera_ids': _readonly(camera_ids), 'pixels_rc': _readonly(pixels_rc),
                     'generation': provenance['generation'], 'observation_id': provenance['observation_id']}
    entries = [entry for entry in group if entry['camera_id'] in contributing]
    result = {"id": identifier, "kind": kind, "color": color,
              "visible_centroid_world": centroid, "position": list(centroid),
              "estimated": True, "confidence": float(min(entry["score"] for entry in entries)),
              "uncertainty_m": .005, "source": "sam3_rgb_mask_and_registered_depth", "identity_source": "rgbd_instance_association",
              "color_evidence": {"source": "registered_instance"},
              "points_world_m": _readonly(points), "point_sources": point_sources,
              "observation_provenance": provenance,
              "coverage": {"observed_surface_only": True, "camera_ids": contributing,
                           "sam3_camera_ids": [entry["camera_id"] for entry in entries if entry.get("sam3_detected", True)],
                           "point_count": len(points), "limitations": assumptions}}
    result['obb'] = fit_object_obb(points, identifier, contributing, provenance, result['uncertainty_m'])
    result['position'] = np.asarray(result['obb']['T_world_obb'])[:3, 3].tolist()
    result['position_source'] = result['obb']['source'] + '_center'
    result['measurement_camera_selection'] = {
        **selection, 'valid_depth_pixels_by_camera': depth_counts,
        'acquired_camera_ids': list(provenance.get('acquired_camera_ids', ())),
        'analyzed_camera_ids': list(provenance.get('analyzed_camera_ids', ())),
        'observation_id': provenance.get('observation_id'),
        'generation': provenance.get('generation'),
        'frame': 'world'}
    identity_evidence = [item for entry in group for item in entry.get('identity_evidence', [])]
    if identity_evidence:
        sources = {item['source'] for item in identity_evidence}
        result['identity_source'] = (next(iter(sources)) if len(sources) == 1 else
                                     'combined_instance_evidence')
        result['identity_evidence'] = deepcopy(identity_evidence)
    geometry_filters = [entry['geometry_filter_evidence'] for entry in entries
                        if 'geometry_filter_evidence' in entry]
    if geometry_filters:
        result['geometry_filter_evidence'] = deepcopy(geometry_filters)
    if selected.get('prompt'):
        result['segmentation_prompt'] = selected['prompt']
    if selected.get('visual_membership') is not None:
        result['visual_membership'] = selected['visual_membership']
    if kind == "bin":
        reference = measured_bin_reference(points, table, point_sources)
        if reference is not None:
            reference["observation_id"] = provenance.get("observation_id")
            result["placement_reference"] = reference
    return result


def _source_geometry_interiors(groups, views):
    """Exclude silhouette boundaries and undersized islands; preserve raw depth."""
    rebuilt, removed_count = [], 0
    kernel = np.ones((3, 3), dtype=bool)
    for group in groups:
        entries = []
        for entry in group:
            view = views[entry['camera_id']]
            silhouette = entry['silhouette_mask']
            mask = silhouette & view['valid_depth']
            if 'robot_mask' in view:
                mask &= ~view['robot_mask']
            if group[0]['kind'] != 'bin' and mask.any():
                # The silhouette is zero outside these bounds, including at the image edge.
                # Erode the silhouette first. Depth holes and robot pixels only filter the result.
                rows = np.flatnonzero(silhouette.any(axis=1))
                cols = np.flatnonzero(silhouette.any(axis=0))
                roi = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
                inside = mask[roi] & binary_erosion(silhouette[roi], structure=kernel)
                components, _ = label(inside, structure=kernel)
                sizes = np.bincount(components.ravel())
                count = np.count_nonzero(mask[roi])
                mask[roi] = inside & (sizes[components] >= 30)
                removed_count += int(count - np.count_nonzero(mask[roi]))
            if entry.get('sparse_depth'):
                mask &= entry['mask']
            valid = mask & np.isfinite(view['depth_m']) & (view['depth_m'] > 0)
            rows, columns = np.nonzero(valid)
            entries.append({**entry, 'mask': mask, 'points': deproject_pixels(view, rows, columns),
                'pixels': view['rgb'][rows, columns], 'pixels_rc': np.column_stack((rows, columns))})
        if group[0]['kind'] != 'bin':
            entries = [entry for entry in entries if len(entry['points'])] or entries
        rebuilt.append(entries)
    return rebuilt, removed_count


class Perception:
    """Segment registered RGBD and measure current, identity-bound object surfaces."""
    def __init__(self, detector=None, *, robot_surface_classifier=None, cad_resolver=None):
        self.detector = detector if detector is not None else Sam3ImageClient(os.getenv("LUNA_SAM3_URL", "http://127.0.0.1:8322"))
        self.segmentation_cache = OrderedDict()
        self._last_candidate_measurement = None
        self.segmentation_evidence = []
        self.cad_resolver = cad_resolver
        self.robot_surface_classifier = (own_robot_surface_pixels if robot_surface_classifier is None
                                         else robot_surface_classifier)

    def table_robot_surface_classifier(self, capture, masks):
        if self.robot_surface_classifier is None:
            return {'status': 'not_applied', 'source': 'identity_bound_cad_tsdf_scene', 'masks': {}}
        if self.robot_surface_classifier is own_robot_surface_pixels:
            return self.robot_surface_classifier(capture, masks, mask_only=True)
        return self.robot_surface_classifier(capture, masks)

    def prepare_gripper_evidence(self, capture, arms, entities):
        """Annotate current wrist candidates without deciding holding or identity."""
        from .robot_skills.grasp_verification import WRIST_CAMERAS

        masks, attempts = {}, []
        queries = self._segmentation_queries(entities)
        for arm in arms:
            camera = WRIST_CAMERAS[arm]
            camera_masks = {}
            for query in queries:
                attempt = {'camera_id': camera, 'query': query['prompt']}
                try:
                    proposals, prompt = self._segment_query(capture, camera, query)
                except PerceptionError as error:
                    attempts.append({**attempt, 'status': 'unavailable', 'error': str(error)})
                    continue
                for proposal in proposals:
                    mask = np.asarray(proposal['mask'], dtype=bool)
                    if mask.any():
                        camera_masks[f'C{len(camera_masks)}'] = mask
                attempts.append({**attempt, 'used_query': prompt,
                                 'status': 'candidates' if proposals else 'no_match'})
            masks[camera] = camera_masks
        return {'observation_id': capture['observation_id'], 'generation': capture['generation'],
                'visual_masks': masks, 'attempts': attempts}

    @staticmethod
    def _segmentation_queries(entities):
        """Gripper evidence uses the same complete-query deduplication rule as grounding."""
        from .candidate_observation import normalized_query

        queries = {}
        for entity in entities.values():
            query = entity.get('segmentation_query') or {}
            if entity.get('kind') == 'table':
                continue
            if query.get('scene_quote') and query.get('prompt'):
                key = normalized_query(query['prompt'])
                queries[key] = query
        return list(queries.values())

    def _segment_cached(self, capture, camera_id, prompt, fallback_for=None, *, bbox=None):
        view = capture['views'][camera_id]
        timestamp_us = round(capture['time'] * 1_000_000)
        key = (capture['generation'], capture['observation_id'], camera_id, prompt, tuple(bbox) if bbox is not None else None,
               view['calibration_id'], timestamp_us, hashlib.sha256(view['rgb'].tobytes()).digest())
        evidence = {'component': 'sam3', 'stage': 'segment_box' if bbox is not None else 'segment_text', 'bbox': bbox,
            'observation_id': capture['observation_id'], 'camera_id': camera_id,
            'prompt': prompt, 'cache_hit': key in self.segmentation_cache, 'status': 'pending',
            'unknowns': ['sam3_internal_filter_threshold', 'sam3_internal_rejection_reason']}
        if fallback_for is not None:
            evidence.update(fallback_for=fallback_for, fallback_reason='no_sam3_match')
        self.segmentation_evidence.append(evidence)
        if key not in self.segmentation_cache:
            try:
                self.segmentation_cache[key] = deepcopy(self.detector.segment(view['rgb'], prompt, timestamp_us, bbox=bbox))
            except (Sam3Error, PerceptionError) as error:
                evidence.update({**(error.details or {}), 'status': 'error', 'error': str(error)})
                raise PerceptionError(str(error), details={**evidence, **(error.details or {})}) from error
            if len(self.segmentation_cache) > 128:
                self.segmentation_cache.popitem(last=False)
        self.segmentation_cache.move_to_end(key)
        proposals = self.segmentation_cache[key]
        self._record_segmentation_attempt(evidence, view, proposals)
        return proposals

    def _segment_query(self, capture, camera, query):
        """Try one phrase at a time and stop at the first SAM3 masks."""
        if camera != '3' and query.get('kind') in {None, 'table'}:
            return [], query['prompt']
        color = query.get('color')
        primary = with_declared_color(query['prompt'], color)
        prompts = [primary, *(with_declared_color(alias, color) for alias in query.get('aliases', []))]
        for prompt in dict.fromkeys(prompts):
            proposals = self._segment_cached(capture, camera, prompt,
                fallback_for=primary if prompt != primary else None, bbox=query.get('bbox'))
            if proposals:
                return proposals, prompt
        return [], primary

    def measure_grounding_candidates(self, capture, *, reference, inventory=(), current_inventory=None,
                                     proposal_observation_id=None, declared_objects, initial_probe_quotes=()):
        from .candidate_observation import collect_candidates

        _validate_capture(capture)
        self.segmentation_evidence = []
        views = capture['views']
        first = capture['observation_id'] == proposal_observation_id
        reference = reference or {}
        proposals = inventory if first else current_inventory or ()
        # Cache measured masks and points only. Identity, roles and scene history
        # are bound anew by ground_assigned_instances on every invocation.
        frame_inputs = hashlib.sha256()
        for camera, view in views.items():
            for field in ('rgb', 'depth_m', 'valid_depth', 'robot_mask', 'T_world_camera'):
                values = np.ascontiguousarray(view.get(field, False))
                frame_inputs.update(repr((values.shape, values.dtype.str)).encode())
                frame_inputs.update(values.view(np.uint8))
            intrinsics = tuple(sorted(view['intrinsics'].items()))
            frame_inputs.update(repr((camera, view.get('calibration_id'), intrinsics)).encode())
        key = (capture['generation'], capture['observation_id'], capture['time'], capture.get('session_id'),
               capture.get('manifest_revision'), capture.get('command_revision'), frame_inputs.digest(), first,
               tuple((s.scene_quote, s.kind, s.color, s.asset_id, s.segmentation_prompt,
                      s.declared_count if first else None) for s in declared_objects),
               tuple((p.proposal_id, p.camera_id, p.scene_quote, tuple(p.bbox or ()),
                      getattr(p, 'origin', 'responses_box')) for p in proposals), tuple(initial_probe_quotes),
               reference.get('geometry_only'), reference.get('temporal_box_frame'),
               frozenset(reference.get('temporal_box_quotes', ())))
        previous = self._last_candidate_measurement
        if previous is not None and previous['views'] is views and previous['key'] == key:
            self.segmentation_evidence = [dict(query, cache_hit=True) for query in previous['queries']]
            return previous['measurement']
        measured = collect_candidates(capture, declared_objects, self._segment_query, inventory=inventory,
            proposal_observation_id=proposal_observation_id, reference=reference, current_inventory=current_inventory,
            initial_probe_quotes=initial_probe_quotes)
        self._last_candidate_measurement = {'views': views, 'key': key, 'measurement': measured,
                                            'queries': tuple(self.segmentation_evidence)}
        return measured

    def ground(self, capture, *, entities, reference, proposal_observation_id=None, inventory=(),
               current_inventory=None, declared_objects, initial_probe_quotes=(), measured_observation=None):
        from .responses_instances import ground_assigned_instances

        observation = measured_observation or self.measure_grounding_candidates(capture, reference=reference,
            inventory=inventory, current_inventory=current_inventory, proposal_observation_id=proposal_observation_id,
            declared_objects=declared_objects)
        return ground_assigned_instances(capture, observation, reference['responses_assignments'], entities,
            existing_only=reference.get('existing_ids_only', False), batch_refs=reference.get('batch_refs', ()),
            completed_bins=reference.get('completed_box_regions', ()))

    def observe(self, capture, *, instruction="", checkpoint=None, source_hint=None):
        """Capture-scoped target and environment segmentation from measured RGBD."""
        _validate_capture(capture)
        self.segmentation_evidence = []
        hint = source_hint or {"kind": "cube", "color": "any"}
        entities = hint.get('scene_entities')
        reference = hint.get('visual_reference')
        if not entities or not reference:
            raise PerceptionError('controller_objects_required')
        try:
            return self._observe_entities(capture, instruction, checkpoint, hint, entities, reference, None)
        except PerceptionError as error:
            error.sam3_queries = deepcopy(self.segmentation_evidence)
            error.details = {'observation_id': capture['observation_id'],
                'purpose': 'associate_objects', **(error.details or {}),
                'sam3_queries': [{key: deepcopy(value) for key, value in query.items() if key != 'proposals'}
                                 for query in self.segmentation_evidence]}
            raise

    def _observe_entities(self, capture, instruction, checkpoint, hint, entities, reference, discovery_evidence):
        # Deduplicate prompts, not physical instances. SAM3 receives no entity IDs.
        timings = {}
        progress = hint.get('observation_progress')
        if progress:
            progress('observation_stage', 'SAM3 分割与深度对应', {'observation_id': capture['observation_id']})
        stage_started = time.monotonic()
        grounded = hint.get('grounded_observation') or {}
        if (grounded.get('observation_id') != capture['observation_id']
                or grounded.get('generation') != capture['generation']):
            raise PerceptionError('confirmed_rgbd_grounding_required')
        provenance = {"observation_id": capture["observation_id"], "generation": capture["generation"],
                      "capture_time": capture["time"], "checkpoint": checkpoint,
                      'acquired_camera_ids': sorted(capture['views']),
                      'analyzed_camera_ids': sorted(capture['views'])}
        detections = list(grounded['confirmed_candidates'])
        queries = grounded['sam3_queries']
        views = {}
        for camera_id, view in capture['views'].items():
            views[camera_id] = {key: deepcopy(value) for key, value in view.items()
                               if key not in {'rgb', 'depth_m', 'valid_depth'}}
            for key in ('rgb', 'depth_m', 'valid_depth'):
                views[camera_id][key] = _readonly(view[key])
            visuals = grounded.get('visual_masks', {}).get(camera_id, {})
            views[camera_id].update(instance_masks={}, identity_masks={key: _readonly(mask) for key, mask in visuals.items()})
        timings["segmentation_and_depth"] = time.monotonic() - stage_started
        if progress:
            progress('observation_stage', '桌面与候选几何处理', {'completed_timings_s': dict(timings)})
        stage_started = time.monotonic()
        table = self._table_for_entities(capture, hint, entities, reference, detections)
        markers = []
        if any(identifier.startswith('marker-') for identifier in entities):
            marker_capture = {**capture, "views": {camera: view for camera, view in capture["views"].items()
                              if camera in hint.get("camera_ids", ("3", "2", "1"))}}
            try:
                markers = [marker for marker in detect_table_markers(marker_capture, table) if marker['id'] in entities]
            except ValueError as error:
                raise PerceptionError(str(error)) from error
        marker_masks = {camera: np.zeros(view["depth_m"].shape, bool) for camera, view in views.items()}
        for marker in markers:
            marker["observation_provenance"] = deepcopy(provenance)
            for camera, mask in marker.pop("masks_by_camera").items():
                marker_masks[camera] |= mask
                views[camera]["instance_masks"][marker["id"]] = _readonly(mask)
        timings['table_and_detection_geometry'] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        identity_api_started = time.monotonic()
        identity_cpu_started = time.thread_time()
        robot_ownership = {'source': 'rgbd_grounding', 'identity_assignment': False}
        visual_result = deepcopy(grounded['visual_result'])
        if not isinstance(visual_result, dict) or not isinstance(visual_result.get('groups'), list):
            raise PerceptionError('visual_identity_result_required')
        entities.update(visual_result.get('registered_entities', {}))
        timings["identity_resolution"] = time.monotonic() - stage_started
        timings['identity_pipeline_wall'] = time.monotonic() - identity_api_started
        timings['identity_pipeline_thread_cpu'] = time.thread_time() - identity_cpu_started
        stage_started = time.monotonic()
        geometry_timing = {'objects': []}
        if progress:
            progress('observation_stage', '物体几何过滤与 CAD 配准', {'completed_timings_s': dict(timings)})
        geometry_cpu_started = time.thread_time()
        filter_started = time.monotonic()
        frame_geometry = []
        obstacle_groups, _ = _source_geometry_interiors(grounded.get('frame_obstacles', []), views)
        for entries in obstacle_groups:
            instance = _estimate_object(entries, table, color=entries[0]['color'], observation_provenance=provenance,
                                        views=views, fuse_views=True)
            frame_geometry.append(instance)
            for entry in entries:
                views[entry['camera_id']]['instance_masks'][instance['id']] = _readonly(entry['mask'])
        groups = visual_result['groups']
        groups, boundary_count = _source_geometry_interiors(groups, views)
        groups = self._filter_geometry_groups(groups, views, entities=entities)
        robot_ownership.update(source_silhouette_band_px=1, source_component_minimum_pixels=30,
                               source_geometry_removed_pixels=boundary_count)
        geometry_timing['filters_wall_s'] = time.monotonic() - filter_started
        geometry_timing['filters_thread_cpu_s'] = time.thread_time() - geometry_cpu_started
        objects = list(markers)
        for group in groups:
            try:
                object_started, object_cpu_started = time.monotonic(), time.thread_time()
                entity = entities[group[0]['entity_id']]
                unknown_geometry = (self.cad_resolver is None
                    or (entity.get('geometry_policy') or {}).get('mode') in {'unknown_obb', 'unknown_tsdf'}
                    or not self.cad_resolver.matching_models(entity))
                instance = _estimate_object(group, table, color=entity.get('color', 'unknown'),
                    observation_provenance=provenance, views=views, fuse_views=unknown_geometry)
                object_timing = {'instance_id': instance['id'],
                    'measured_geometry_wall_s': time.monotonic() - object_started,
                    'measured_geometry_thread_cpu_s': time.thread_time() - object_cpu_started}
                from .spatial_memory import head_surface, local_geometry_change, same_head_surface
                anchor = hint.get('published_geometry', {}).get(instance['id'])
                change = local_geometry_change(anchor, instance['points_world_m'], obb=instance.get('obb')) if anchor else None
                if change:
                    instance['local_geometry_change'] = change
                prior_cad = (anchor or {}).get('cad')
                head_entry = next((e for e in group if e['camera_id'] == '3'), {})
                stationary = bool(hint.get('local_geometry_only') and anchor and not change and same_head_surface(
                    anchor.get('head_surface'), head_surface(views.get('3'), head_entry.get('mask'))))
                local = hint.get('local_geometry_only') and anchor and not change
                retain_passive_cad = (local and prior_cad and 'current_geometry_ids' in hint
                                      and instance['id'] not in hint['current_geometry_ids']
                                      and (not head_entry or hint.get('landing_geometry_only')))
                if stationary:
                    instance['retained_geometry_observation_id'] = anchor['observation_id']
                    if anchor.get('obb') and not prior_cad and instance.get('obb'):
                        from .object_obb import measured_box
                        instance['obb'] = {**measured_box(deepcopy(anchor['obb'])), 'generation': capture['generation'],
                            'observation_id': capture['observation_id'], 'geometry_observation_id': anchor['observation_id']}
                        instance['position'] = np.asarray(instance['obb']['T_world_obb'])[:3, 3].tolist()
                        instance['position_source'] = instance['obb']['source'] + '_center'
                if retain_passive_cad:
                    # Map-only historical CAD. No current release reference or grasp pose is certified here.
                    instance['cad'] = deepcopy(prior_cad)
                    instance.pop('obb', None)
                    instance['retained_geometry_observation_id'] = anchor['observation_id']
                elif self.cad_resolver is not None:
                    for field in ('description', 'appearance_keywords', 'geometry_policy', 'segmentation_query'):
                        if field in entity:
                            instance[field] = deepcopy(entity[field])
                    instance['description_provenance'] = {
                        'source': 'responses_entity_proposal', 'cad_evidence': False,
                        'proposal_source': entity.get('identity_source', 'declared_entity'),
                        'binding_source': instance.get('identity_source', 'preconfirmed_group'),
                        'entity_id': instance['id'], 'observation_id': capture['observation_id'],
                        'generation': capture['generation']}
                    try:
                        cad_started, cad_cpu_started = time.monotonic(), time.thread_time()
                        cad_capture = {**capture, 'cad_motion_context': hint.get('cad_motion_context')}
                        if stationary and prior_cad:
                            cad_capture['depth_confirmed_published_pose'] = prior_cad
                        if (prior_cad and change is None
                                and entity.get('reference_observation_id') == capture['observation_id']):
                            cad_capture['measured_static_cad'] = prior_cad
                        instance = self.cad_resolver.resolve(cad_capture, group, instance, instruction=instruction)
                        object_timing.update(cad_resolution_wall_s=time.monotonic() - cad_started,
                            cad_resolution_thread_cpu_s=time.thread_time() - cad_cpu_started)
                    except (ValueError, RuntimeError, OSError) as error:
                        raise PerceptionError(str(error), details=getattr(error, 'details', {})) from error
            except PerceptionError as error:
                if str(error).startswith("instance_visible_depth_insufficient"):
                    continue  # Semantic objects remains; map publication rejects missing geometry.
                raise
            geometry_timing['objects'].append(object_timing)
            objects.append(instance)
            for entry in group:
                views[entry["camera_id"]]["instance_masks"][instance["id"]] = _readonly(entry["mask"])
                views[entry["camera_id"]]["identity_masks"][instance["id"]] = _readonly(entry.get("raw_identity_mask", entry["silhouette_mask"]))
        measured_ids = {obj['id'] for obj in objects}
        missing = [identifier for identifier, entity in entities.items()
                   if 'collision' in entity.get('roles', ()) and entity.get('kind') != 'table'
                   and entity.get('status', 'active') == 'active' and identifier not in measured_ids]
        visual_result['missing_geometry_ids'] = missing

        for instance in objects:
            if instance["kind"] not in {"bin", "marker"}:
                instance["measured_relationships"] = measured_source_relationships(instance, objects)
        from .placement_layout import identify_placement_regions

        identify_placement_regions({'objects': objects, 'observation_id': capture['observation_id']})
        geometry_timing['total_thread_cpu_s'] = time.thread_time() - geometry_cpu_started
        timings["geometry_filter_and_estimation"] = time.monotonic() - stage_started
        from .robot_contracts import stationary_mapping_capture
        timestamp_group = stationary_mapping_capture(capture)
        return {"observation_id": capture["observation_id"], "generation": capture["generation"],
                **({"stationary_capture": timestamp_group} if timestamp_group is not None else {}),
                "time": capture["time"], "source": "rgbd", "objects": objects, "table": table,
                "observation_provenance": provenance, "arms": _robot_feedback(capture["arms"]),
                "perception_timings_s": timings, "perception_geometry_timing": geometry_timing, "views": views, "sam3_queries": queries, "sam3_request_count": sum(not query['cache_hit'] for query in queries),
                "visual_identity": {key: value for key, value in visual_result.items() if key != 'groups'},
                "frame_obstacles": frame_geometry, "scene_entities": deepcopy(entities), "visual_reference": reference,
                "visual_discovery": discovery_evidence,
                "mapping_unresolved": [{'previous_id': identifier,
                    'status': 'unseen', 'candidates': [],
                    'reason': 'fixed_collision_entity_not_observed'} for identifier in missing],
                "robot_surface_ownership": robot_ownership, "detector_model": deepcopy(SAM3_MODEL_IDENTITY)}

    def _table_for_entities(self, capture, hint, entities, reference, detections):
        if hint.get('table'):
            return deepcopy(hint['table'])
        return _estimate_table(deproject_view(capture['views']['3']))

    def _record_segmentation_attempt(self, evidence, view, proposals):
        evidence.update(candidate_count=len(proposals), candidate_scores=[], diagnostic_checks=[],
                        status='candidates_returned' if proposals else 'no_candidates',
                        rgb_sha256=hashlib.sha256(np.ascontiguousarray(view['rgb']).tobytes()).hexdigest(),
                        known_facts=['returned_candidate_scores_are_sam3_scores_not_decisions_confidence'])
        for index, proposal in enumerate(proposals):
            mask = np.asarray(proposal['mask'], dtype=bool)
            score = float(proposal['score'])
            if mask.shape != view['depth_m'].shape or not np.isfinite(score) or not 0 <= score <= 1:
                raise PerceptionError('invalid_sam3_detection', details={
                    key: deepcopy(value) for key, value in evidence.items() if key != 'proposals'})
            valid = mask & view['valid_depth'] & np.isfinite(view['depth_m']) & (view['depth_m'] > 0)
            count = int(np.count_nonzero(valid))
            evidence['candidate_scores'].append(score)
            evidence['diagnostic_checks'].append({'name': 'valid_depth_' + str(index),
                'component': 'rgbd', 'stage': 'segmentation_depth_filter',
                'camera_id': evidence.get('camera_id', view.get('camera_id')), 'proposal_index': index,
                'prompt': evidence['prompt'], 'sam3_score': score, 'metric': 'valid_depth_pixels',
                'mask_pixels': int(np.count_nonzero(mask)), 'actual': count,
                'threshold': 30, 'comparison': '>=', 'status': 'pass' if count >= 30 else 'fail'})

    def _filter_geometry_groups(self, groups, views, *, entities=None):
        return groups


def _robot_feedback(arms):
    return {arm: {key: deepcopy(value) for key, value in feedback.items()
                  if key in {"joints_rad", "tcp", "gripper_closed_fraction", "gripper_position_counts", "gripper_raw_position_counts", "gripper_position_rad",
                             "gripper_limits_rad"}}
            for arm, feedback in arms.items() if arm in {"A", "B"}}


def public_observation(observation):
    """Text-only allowlist for JEV; no RGB/depth/masks/cloud arrays or private fields."""
    result = {key: deepcopy(observation[key]) for key in ("observation_id", "generation", "time", "source")}
    result["arms"] = _robot_feedback(observation["arms"])
    result["table"] = {key: deepcopy(value) for key, value in observation["table"].items()
                       if key in {"position", "size", "surface_height_m", "uncertainty_m", "estimated", "source"}}
    object_keys = {"id", "kind", "color", "position", "visible_centroid_world", "estimated",
                   "confidence", "uncertainty_m", "source"}
    result["objects"] = []
    for instance in observation["objects"]:
        public = {key: deepcopy(value) for key, value in instance.items() if key in object_keys}
        for field, keys in {
            "coverage": {"observed_surface_only", "camera_ids", "sam3_camera_ids", "point_count", "limitations"},
            "color_evidence": {"median_rgb", "source", "heuristic_label", "semantic_source"},
            "observation_provenance": {"observation_id", "generation", "capture_time", "checkpoint"},
            "placement_reference": {"position_world_m", "floor_z_m", "region_polygon_world_xy_m", "source",
                                    "observed_floor_hull_world_xy_m",
                                    "region_id", "support_entity_id", "plane", "observation_id", "region_measurement"},
            "visual_semantics": {"label", "kind", "color", "visibility", "ambiguous", "on_table", "inside_id",
                                 "on_marker_id", "evidence", "source", "observation_id", "generation", "camera_ids"},
        }.items():
            if field in instance:
                public[field] = {key: deepcopy(value) for key, value in instance[field].items() if key in keys}
        if "placement_reference" in instance and "measurement_sources" in instance["placement_reference"]:
            sources = instance["placement_reference"]["measurement_sources"]
            public["placement_reference"]["measurement_sources"] = {
                key: deepcopy(value) for key, value in sources.items() if key in {"point_count", "camera_ids"}}
        if "measured_relationships" in instance:
            public["measured_relationships"] = public_relationships(instance["measured_relationships"])
        result["objects"].append(public)
    return result
