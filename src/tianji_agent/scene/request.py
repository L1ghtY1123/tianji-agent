"""Form a complete, exposure-bound scene request without touching the service or the database."""
import hashlib

import numpy as np

from ..algorithm_clients.errors import AlgorithmError
from ..perception.geometry.cameras import letterbox_view
from ..perception.geometry.object_obb import current_object_obb
from .objects import mapping_strategy
from .semantic_transport import encode_project_semantic_request


def require_resolved_identity(snapshot):
    visual = snapshot['visual_identity']
    # An associated ID with a missing pose is checked against the committed geometry.
    unresolved = [{**candidate, 'status': 'unbound', 'reason': 'unbound_obstacle_without_head_depth'}
                  for candidate in visual.get('unassociated_candidates', ())
                  if candidate['kind'] != 'table' and not candidate['measured_head_depth']]
    if unresolved:
        raise AlgorithmError('semantic_scene_identity_unresolved', code='semantic_scene_identity_unresolved',
            details={'unresolved': unresolved})


def build_scene_request(snapshot, target, *, settings, exclusion_state):
    target_id = target['id'] if target is not None else None
    if any(obj.get('completed_geometry_points_world_m') is not None
           or obj.get('geometry_completion', {}).get('source') == 'measured_surface_and_user_height_prior'
           for obj in snapshot.get('objects', [])):
        raise AlgorithmError('synthetic_scene_geometry_unsupported:reobserve_required')
    if snapshot.get("source") != "rgbd":
        raise AlgorithmError("scene requires registered RGBD observation")
    if exclusion_state not in {'observation', 'selected'} or (exclusion_state == 'selected') != bool(target_id):
        raise AlgorithmError('collision_mapping_invalid_binding')
    lifecycle = dict(snapshot['mapping_lifecycle'])
    mapping_strategy(**{key: lifecycle[key] for key in
        ('requested_scope', 'strategy_source', 'scope_reason') if key in lifecycle})
    declared_ids = set(lifecycle['required_entity_ids'])
    current_ids = {row['id'] for row in snapshot['geometry_objects']
                   if row['observation_id'] == snapshot['observation_id']}
    for obj in snapshot['objects']:
        if obj['id'] in current_ids and obj.get('cad') is None:
            current_object_obb(snapshot, obj)
    lifecycle.update(database_revision=snapshot['database_revision'],
                     request_hash=snapshot['visual_identity']['evidence']['request_hash'])
    views = {}
    coverage_views = {}
    stationary_capture = snapshot.get("stationary_capture")
    camera_capture_metadata = {}
    if target_id and (target_id not in declared_ids or target_id not in current_ids):
        raise AlgorithmError('target_missing_task_declaration')
    for camera_id in ("1", "2", "3"):
        captured_view = snapshot["views"][camera_id]
        view = letterbox_view(captured_view)
        coverage_view = view
        if 'coverage_depth_m' in captured_view or 'coverage_valid_depth' in captured_view:
            coverage_view = letterbox_view({
                'intrinsics': captured_view['intrinsics'],
                'depth_m': captured_view.get('coverage_depth_m', captured_view['depth_m']),
                'valid_depth': captured_view.get('coverage_valid_depth', captured_view['valid_depth'])})
        captured_depth = np.asarray(captured_view["depth_m"])
        captured_valid = np.asarray(captured_view["valid_depth"], dtype=bool) & np.isfinite(captured_depth) & (captured_depth > 0)
        camera_capture_metadata[camera_id] = {
            "image_shape_hw": list(captured_depth.shape),
            "valid_depth_count": int(captured_valid.sum()),
            "invalid_depth_count": int(captured_valid.size - captured_valid.sum()),
            "depth_sha256": hashlib.sha256(np.ascontiguousarray(captured_depth).tobytes()).hexdigest(),
            "calibration_id": captured_view.get("calibration_id"),
            "capture_time": captured_view.get("capture_time", snapshot.get("time")),
            "intrinsics": dict(captured_view["intrinsics"]),
            "letterbox_offset_rc": [(view["depth_m"].shape[0] - captured_depth.shape[0]) // 2,
                                    (view["depth_m"].shape[1] - captured_depth.shape[1]) // 2],
        }
        k = view["intrinsics"]
        matrix = [[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]]
        views[camera_id] = {"camera_id": camera_id, "stereo_sequence": snapshot["generation"],
                            "depth_left_m": np.asarray(view["depth_m"], dtype=np.float32),
                            "valid_left_mask": np.asarray(view["valid_depth"], dtype=np.uint8),
                            "left_intrinsics": matrix, "rgb_intrinsics": matrix,
                            "T_base_left_camera": view["T_world_camera"],
                            "robot_joints_at_capture": view["robot_joints_deg"],
                            "rgb_size": [k["width"], k["height"]], "left_to_rgb": np.eye(4).tolist(),
                            "instance_masks": {key: mask for key, mask in view['instance_masks'].items()
                                               if key in current_ids}}
        coverage_views[camera_id] = {**views[camera_id],
            'depth_left_m': np.asarray(coverage_view['depth_m'], dtype=np.float32),
            'valid_left_mask': np.asarray(coverage_view['valid_depth'], dtype=np.uint8)}
        if camera_id == '3' and captured_view.get('identity_masks') and views[camera_id]['instance_masks']:
            # Geometry fitting trims boundaries. Keep the same capture's full silhouettes for depth ownership.
            masks = {key: captured_view['identity_masks'].get(key, captured_view['instance_masks'][key])
                     for key in views[camera_id]['instance_masks']}
            coverage_views[camera_id]['instance_masks'] = letterbox_view({
                'intrinsics': captured_view['intrinsics'], 'depth_m': captured_depth,
                'instance_masks': masks})['instance_masks']
    semantic = {"observation_set_id": snapshot["observation_id"],
                "sam3_generation": snapshot["generation"], "confirmed_instance_id": target_id or '',
                "selection_generation": snapshot["generation"], "views": views}
    transport = {"exclusion_state": exclusion_state, "timestamp_matched": stationary_capture is not None}
    payload = encode_project_semantic_request(semantic, **transport)
    payload['coverage_rgbd'] = encode_project_semantic_request(
        {**semantic, 'views': coverage_views}, **transport)
    if stationary_capture is not None:
        payload['stationary_capture'] = stationary_capture
    payload['mapping_lifecycle'] = lifecycle
    payload['declared_geometry_ids'] = sorted(declared_ids)

    visible_ids = set().union(*(view['instance_masks'] for view in views.values()))
    if visible_ids != current_ids:
        raise ValueError('geometry_instance_masks_mismatch')
    payload['geometry_objects'] = snapshot['geometry_objects']
    if snapshot.get("demo_mapping") is True:
        payload["demo_mapping"] = True
        payload["demo_tables"] = snapshot.get("demo_tables")
    radius = 0.
    for obj in snapshot['objects']:
        if obj is not target and (obj['id'] not in declared_ids or obj.get('kind') == 'bin'):
            continue
        points = obj.get('points_world_m', ())
        if len(points):
            extent = np.ptp(np.asarray(points), axis=0)
            diameter = np.linalg.norm(extent)
            radius = max(radius, float(diameter) + obj.get('uncertainty_m', .005)
                         + settings['attachment']['margin_m'])
    return {**payload, "planning_settings": settings,
            "instance_floor_heights_m": {obj['id']: float(obj['placement_reference']['floor_z_m'])
                for obj in snapshot['objects'] if obj['id'] in visible_ids and obj.get('kind') == 'bin'
                and 'floor_z_m' in obj.get('placement_reference', {})},
            "camera_capture_metadata": camera_capture_metadata,
            "checkpoint": snapshot.get("checkpoint"),
            "full_observation_complete": True,
            "mapping_max_sphere_radius_m": float(np.ceil(radius / .05) * .05),
            "exclusion_state": exclusion_state, "gripper_joint_positions_rad": {
                arm: float(state["gripper_position_rad"])
                for arm, state in snapshot["arms"].items()},
            "selected_surface_world_m": [] if target is None else np.asarray(target["points_world_m"]).tolist()}
