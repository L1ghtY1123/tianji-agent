"""Synchronous boundaries to the independent GraspGen and cuRoboV2-Fast services."""
from ..algorithm_clients.curobov2fast.client import CuRoboV2FastClient, solver_payload
from ..algorithm_clients.errors import AlgorithmError
from ..algorithm_clients.websocket import opener, service_url
from ..cad.tracking import FoundationPoseTrackingClient
from ..paths import PROJECT_ROOT

import hashlib
import math
import json
import os
import time
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from ..perception.geometry.object_obb import current_object_obb, require_published_obb
from ..robot.frames import TCP_FRAMES, TOOL_PROFILE, graspgen_tcp_binding, rigid_matrix, tcp_position_within_tolerance
from .settings import PlanningSettings
from .tcp_orientation import grasp_direction, tcp_axis_check, tcp_pose_limits
from ..robot.errors import JOINT_FEEDBACK_TOLERANCE_DEG, joint_drift_within_limit, joint_feedback_matches
from ..robot.joint_limits import first_violation
from .trajectories import build_execution_phases, connect_measured_start


GRASPGEN_CANDIDATE_COUNT = 400
# The SDK returns one selected trajectory per goalset. Bound additional work
# after the first verified solution, even if another goalset fails.
GRASP_COMPARISON_ATTEMPTS = 2


def _proven_endpoint_rejection(proof):
    if (not isinstance(proof, dict) or proof.get('accepted') is not False
            or proof.get('reference') != 'prepared_tianji_front_tcp_after_insertion'):
        return False
    fields = ('position_error_m', 'rotation_error_rad', 'position_threshold_m',
              'rotation_threshold_rad')
    if any(type(proof.get(key)) not in (int, float) or not np.isfinite(proof[key]) for key in fields):
        return False
    position, rotation, pos_limit, rot_limit = (proof[key] for key in fields)
    if not (position >= 0 and 0 <= rotation <= np.pi and pos_limit > 0
            and 0 < rot_limit <= np.pi):
        return False
    checks = {
        'nominal_position_tolerance_exceeded': not tcp_position_within_tolerance(position, pos_limit),
        'nominal_rotation_tolerance_exceeded': rotation > rot_limit + 1e-9,
    }
    reasons = proof.get('reason')
    if not isinstance(reasons, str) or not reasons:
        return False
    if reasons == 'cad_pad_engagement_insufficient':
        contact = proof.get('cad_contact') or {}
        depth, required = contact.get('engagement_m'), contact.get('minimum_engagement_m')
        return (not any(checks.values()) and contact.get('accepted') is False
                and type(depth) in (float, int) and type(required) in (float, int) and 0 <= depth < required)
    if reasons == 'non_target_at_open_finger':
        contact = proof.get('finger_contact') or {}
        point = contact.get('point_world_m')
        return (not any(checks.values()) and bool(contact.get('obstacle_id')) and bool(contact.get('link'))
                and type(contact.get('point_count')) is int and contact['point_count'] > 0
                and isinstance(point, list) and len(point) == 3
                and all(type(v) in (int, float) and np.isfinite(v) for v in point))
    return set(reasons.split(';')) == {reason for reason, rejected in checks.items() if rejected}


def check_planned_joints(arm, positions, phase, scene_token, *, dt=None):
    times = None if dt is None else np.arange(len(positions)) * dt
    violation = first_violation(arm, positions, times_s=times)
    if violation is not None:
        raise AlgorithmError(
            f"{phase} arm {arm} J{violation['joint']} violates {violation['kind']} limit "
            f"at sample {violation['first_invalid_index']}",
            code='planning_joint_limit_exceeded',
            details={**violation, 'phase': phase, 'scene_token': scene_token, 'dispatched': False})


def determinate_grasp_failure(failure):
    """Accept finite completed numeric rejections, never missing/invalid evidence."""
    if (isinstance(failure, dict) and failure.get('stage') == 'command_validation'
            and failure.get('code') == 'planning_joint_limit_exceeded'):
        proof = failure.get('details')
        if not isinstance(proof, dict):
            return False
        index, count = proof.get('first_invalid_index'), proof.get('command_point_count')
        if not (proof.get('phase') in ('approach_grasp', 'grasp', 'grasp_lift')
                and proof.get('arm') in ('A', 'B') and proof.get('dispatched') is False
                and proof.get('scene_token') and type(index) is int and type(count) is int
                and 0 <= index < count and type(proof.get('joint')) is int and 1 <= proof['joint'] <= 7):
            return False
        if proof.get('kind') in ('position', 'wrist_coupling'):
            row = proof.get('joint_positions_deg')
            if not (isinstance(row, list) and len(row) == 7
                    and all(type(x) in (int, float) and np.isfinite(x) for x in row)):
                return False
            checked = first_violation(proof['arm'], np.deg2rad([row]))
            return (checked is not None and proof['kind'] == checked['kind']
                    and proof['joint'] == checked['joint']
                    and all(type(proof.get(k)) in (int, float)
                            and np.isclose(proof[k], checked[k], atol=1e-9, rtol=0.)
                            for k in ('lower_deg', 'value_deg', 'upper_deg')))
        limit, value = proof.get('limit'), proof.get('value')
        return (proof.get('kind') in ('velocity', 'acceleration')
                and all(type(x) in (int, float) and np.isfinite(x) for x in (limit, value))
                and abs(value) > limit > 0)
    if (isinstance(failure, dict) and failure.get('stage') == 'grasp_endpoint_validation'
            and failure.get('code') == 'gripper_sweep_table_collision'):
        proof = failure.get('details') or {}
        gaps, margin = proof.get('minimum_clearances_m'), proof.get('required_clearance_m')
        return (isinstance(gaps, list) and len(gaps) == 1 and type(gaps[0]) in (float, int)
                and type(margin) in (float, int) and np.isfinite([gaps[0], margin]).all()
                and margin >= 0 and gaps[0] <= margin and bool(proof.get('scene_token')))
    if (isinstance(failure, dict) and failure.get('stage') == 'grasp_endpoint_validation'
            and failure.get('code') == 'planning_grasp_endpoint_rejected'):
        return _proven_endpoint_rejection(failure.get('details'))
    if (isinstance(failure, dict) and failure.get('stage') == 'command_validation'
            and failure.get('code') == 'execution_collision'):
        proof = failure.get('details') or {}
        world_collision = proof.get('first_world_collision') or {}
        world_cost = world_collision.get('public_collision_cost') if isinstance(world_collision, dict) else None
        world_collision_proven = type(world_cost) in (int, float) and np.isfinite(world_cost) and world_cost > 0
        index, count = proof.get('first_invalid_index'), proof.get('command_point_count')
        checked, digest = proof.get('checked_point_count'), proof.get('binding_sha256')
        return (proof.get('collision_free') is False and proof.get('motion_collision_checks_passed') is False
            and (proof.get('failure_reason') == 'collision_or_joint_bounds'
                 or world_collision_proven)
            and proof.get('phase') in {'approach_grasp', 'grasp', 'grasp_lift'}
            and proof.get('collision_scope') in {
                'published_objects_geometry_and_both_robot_arms',
                'measured_obstacles_and_both_robot_arms'}
            and type(index) is int and type(count) is int and 0 <= index < count
            and type(checked) is int and checked > 0 and bool(proof.get('scene_token'))
            and isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest))
    if (not isinstance(failure, dict) or failure.get("stage") != "planner"
            or failure.get("error") is not None):
        return False
    if failure.get('status') == 'Lift FK path violates the world +Z constraint.':
        proof = failure.get('lift_direction')
        if (not isinstance(proof, dict) or proof.get('accepted') is not False
                or proof.get('frame') != 'world' or proof.get('axis') != [0., 0., 1.]
                or proof.get('source') != 'curobov2fast_public_compute_kinematics'
                or type(proof.get('checked_sample_count')) is not int or proof['checked_sample_count'] < 2):
            return False
        fields = ('requested_height_m', 'actual_height_m', 'maximum_horizontal_deviation_m',
                  'minimum_height_m', 'maximum_downward_step_m', 'position_tolerance_m')
        if any(type(proof.get(key)) not in (int, float) or not np.isfinite(proof[key]) for key in fields):
            return False
        requested, actual, lateral, lowest, downward, tolerance = (proof[key] for key in fields)
        return (requested > 0 and tolerance > 0 and lateral >= 0 and downward >= 0
                and failure.get('phase_success') == {'goalset': True, 'approach': True, 'grasp': True, 'lift': False}
                and (lateral > tolerance or abs(actual - requested) > tolerance
                     or lowest < -tolerance or downward > tolerance))
    # Public BatchMotionPlanner.plan_grasp also returns at a failed phase.
    # These are completed planning attempts with no physical execution.
    failed_phase = {
        'Goalset planning returned None.': 0,
        'No grasp in goal set was reachable.': 0,
        'Planning to approach pose failed.': 1,
        'Planning to grasp pose failed.': 2,
        'Planning to lift pose failed.': 3,
    }.get(failure.get('status'))
    if failed_phase is None and failure.get('status') != 'Grasp planning completed.':
        return False
    phases = failure.get("phase_success", {})
    if not isinstance(phases, dict):
        return False
    flags = [phases.get(name) for name in ("goalset", "approach", "grasp", "lift")]
    return (all(type(value) is bool for value in flags) and not all(flags)
            and not any(flags[index] and not flags[index - 1] for index in range(1, 4))
            and (failed_phase is None or not any(flags[failed_phase:])))


class Algorithms:
    def __init__(self, *, curobov2fast_request=None, graspgen_client=None, perception=None, workspace_lookup=None,
                 cad_grasp_library=None):
        from graspgen_service.client import GraspGenClient

        from ..perception.pipeline import Perception
        from .workspace import WorkspaceAtlas
        self.curobov2fast = CuRoboV2FastClient()
        self.graspgen = graspgen_client or GraspGenClient(
            service_url('graspgen'), opener=opener('graspgen'))
        self.request = curobov2fast_request or self.curobov2fast.request
        self.perception = perception if perception is not None else Perception()
        self.workspace_lookup = workspace_lookup or WorkspaceAtlas().query
        self.cad_grasp_library = cad_grasp_library

    def health(self):
        checks = {
            'curobov2fast': lambda: self.request('/health'),
            'graspgen': self.graspgen.health,
            'sam3': self.perception.detector.client.health,
            'foundationpose': FoundationPoseTrackingClient().health,
        }
        result = {}
        for name, check in checks.items():
            try:
                value = check()
                if name == 'graspgen':
                    value = {**value, 'ready': value.get('model_ready') is True}
                elif name == 'sam3':
                    value = {**value, 'ready': value.get('status') == 'ok'}
                result[name] = value
            except (AlgorithmError, OSError, ValueError) as error:
                result[name] = {'ready': False, 'error': str(error)}
        return result

    @staticmethod
    def _target(snapshot, target_id):
        for obj in snapshot["objects"]:
            if obj["id"] == target_id:
                return obj
        raise AlgorithmError(f"target {target_id!r} is absent from the observed scene")

    @staticmethod
    def _binding(snapshot, target_id, scene):
        if scene.get("generation") != snapshot["generation"]:
            raise AlgorithmError("scene generation is stale")
        if scene.get("target_id") != target_id:
            raise AlgorithmError("scene target differs from the requested target")
        if snapshot.get("observation_id") != scene.get("observation_id"):
            raise AlgorithmError("scene observation is stale", code="planning_stale_observation")

    def observe(self, capture, instruction="", *, checkpoint=None, source_hint=None, progress=None, cancelled=None):
        reservations = []

        def prepare_pose_memory():
            reservations.append(self.prepare_observation_memory())

        source_hint = {**(source_hint or {}), 'observation_progress': progress,
                       'prepare_pose_memory': prepare_pose_memory}
        result = self.perception.observe(capture, instruction=instruction, checkpoint=checkpoint,
                                         source_hint=source_hint)
        result['observation_gpu_memory'] = reservations[-1] if reservations else {
            'solver_cache_released': False, 'release_scope': 'not_requested', 'reason': 'no_foundationpose_request'}
        if len(reservations) > 1:
            result['observation_gpu_memory_events'] = reservations
        return result

    def prepare_observation_memory(self):
        return self.request('/tools/prepare_observation_memory', {})

    def prepare_gripper_evidence(self, capture, arms, entities):
        return self.perception.prepare_gripper_evidence(capture, arms, entities)

    @staticmethod
    def _cloud_reference(target, points=None):
        points = np.ascontiguousarray(target["points_world_m"] if points is None else points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 16 or not np.isfinite(points).all():
            raise AlgorithmError("target has insufficient measured depth", code="perception_depth_insufficient")
        return {"id": hashlib.sha256(points.tobytes()).hexdigest(), "frame": f"cloud:{target['id']}",
                "point_count": len(points), "hash_frame": "world", "source": "rgbd_visible_surface"}

    @staticmethod
    def _cloud_frame(points):
        """A numerical point-cloud origin, not an estimated physical object pose."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 16 or not np.isfinite(points).all():
            raise AlgorithmError("target has insufficient measured depth", code="perception_depth_insufficient")
        frame = np.eye(4)
        frame[:3, 3] = points.mean(axis=0)
        return frame

    def select_observed_target(self, scene, snapshot, target_id):
        target = self._target(snapshot, target_id)
        result = self.request('/perception/update', {
            'operation': 'select', 'exclusion_state': 'selected', 'target_id': target_id,
            'scene_token': scene['scene_token'], 'generation': snapshot['generation'],
            'selected_surface_world_m': np.asarray(target['points_world_m']).tolist()})
        if (result.get('ok') is not True or result.get('target_id') != target_id
                or target_id not in result.get('collision_object_ids', ())
                or any(result.get(key) != snapshot[key] for key in ('observation_id', 'generation'))):
            raise AlgorithmError('Target selection does not match the measured collision scene')
        selected = {**scene, **result}
        if target.get('cad') is None:
            require_published_obb(selected, current_object_obb(snapshot, target))
        return selected

    def build_scene(self, snapshot, target_id, *, planning_settings=None, exclusion_state="selected",
                    head_only=False):
        from ..perception.geometry.cameras import letterbox_view
        from ..scene.objects import mapping_strategy
        from ..scene.semantic_transport import encode_project_semantic_request

        if any(obj.get('completed_geometry_points_world_m') is not None
               or obj.get('geometry_completion', {}).get('source') == 'measured_surface_and_user_height_prior'
               for obj in snapshot.get('objects', [])):
            raise AlgorithmError('synthetic_scene_geometry_unsupported:reobserve_required')
        if snapshot.get("source") != "rgbd":
            raise AlgorithmError("scene requires registered RGBD observation")
        # Observation maps include measured instances from the requested views.
        if exclusion_state == "observation":
            target_id = None
            head_only = head_only or tuple(snapshot['views']) == ('3',)
        demo_background = snapshot.get("demo_background_mapping") is True
        if demo_background:
            if exclusion_state != "observation":
                raise AlgorithmError("demo background bootstrap requires an observation map")
            head_only = False
        held_surface = snapshot.get("held_surface_world_m") if exclusion_state == "held" else None
        no_target = exclusion_state == 'observation' and not target_id
        target = self._target(snapshot, target_id) if held_surface is None and not no_target else None
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        entities = snapshot.get('scene_entities') or snapshot['objects']
        if isinstance(entities, dict):
            entities = list(entities.values())
        from ..scene.occupancy import completed_deliveries
        objects = {entity['id']: entity for entity in entities}
        delivered = completed_deliveries(objects)
        lifecycle = dict(snapshot.get('mapping_lifecycle', {}))
        # Retire collision geometry only. The physical ID and delivery stay in the task ledger.
        lifecycle['retired_entity_ids'] = sorted(set(lifecycle.get('retired_entity_ids', ())) | delivered.keys())
        mapping_strategy(**{key: lifecycle[key] for key in
            ('requested_scope', 'strategy_source', 'scope_reason') if key in lifecycle})
        if lifecycle.get('requested_scope') == 'local' and not lifecycle.get('previous_scene_token'):
            raise AlgorithmError('local_collision_update_requires_complete_global_parent')
        if exclusion_state in {'observation', 'selected'}:
            unresolved = snapshot.get('mapping_unresolved', [])
            unseen_rows = [row for row in unresolved
                if row.get('status') == 'unseen' and not row.get('candidates')
                and row.get('previous_id') in objects
                and row['previous_id'] not in lifecycle.get('retired_entity_ids', [])]
            unresolved = [row for row in unresolved if row not in unseen_rows]
            if unresolved:
                raise AlgorithmError('semantic_scene_identity_unresolved', code='semantic_scene_identity_unresolved',
                    details={'unresolved': unresolved})
        views = {}
        coverage_views = {}
        stationary_capture = snapshot.get("stationary_capture") if not head_only else None
        camera_capture_metadata = {}
        parent = snapshot.get('collision_parent')
        if lifecycle.get('requested_scope') == 'local' and parent is None:
            raise AlgorithmError('local_collision_update_requires_head_depth_and_parent')
        if parent is not None:
            if (exclusion_state != 'observation' or lifecycle.get('requested_scope') != 'local'
                    or parent['scene_token'] != lifecycle['previous_scene_token'] or snapshot['objects']
                    or any(view.get('instance_masks') for view in snapshot['views'].values())):
                raise AlgorithmError('local_collision_parent_mismatch')
            declared_ids = set(parent['declared_geometry_ids']) - set(lifecycle['retired_entity_ids'])
        else:
            evidence = (snapshot.get('visual_identity') or {}).get('evidence', {})
            quotes = set(evidence.get('declared_scene_quotes', ()))
            # Older captures preserve confirmed group-to-ID bindings for this observation.
            confirmed_ids = set(evidence.get('committed_group_ids', {}).values())
            declared_ids = set()
            for key, entity in objects.items():
                if key in delivered or entity.get('status') == 'removed':
                    continue
                query = entity.get('segmentation_query') or {}
                original = (entity.get('initial_reference') or {}).get('declaration') or {}
                quote = query.get('scene_quote') or original.get('scene_quote')
                if quote and entity.get('kind') not in {'marker', 'table'}:
                    if quote in quotes or ('declared_scene_quotes' not in evidence and key in confirmed_ids):
                        declared_ids.add(key)
        if target_id and target_id not in declared_ids:
            raise AlgorithmError('target_missing_task_declaration')
        map_ids = set() if parent is not None else declared_ids
        for camera_id in (("3",) if head_only else ("1", "2", "3")):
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
            if held_surface is not None:
                from scipy.spatial import cKDTree

                from ..perception.geometry.cameras import deproject_view

                # Remove only current measured returns near the rigid held reference.
                # This is robot/held geometry filtering, not a new semantic observation.
                view = deepcopy(view)
                valid = np.asarray(view["valid_depth"], dtype=bool) & np.isfinite(view["depth_m"]) & (view["depth_m"] > 0)
                matches = cKDTree(np.asarray(held_surface)).query(deproject_view(view))[0] <= .01
                rows, columns = np.where(valid)
                view["valid_depth"][rows[matches], columns[matches]] = False
                view["depth_m"][rows[matches], columns[matches]] = 0.
                view["instance_masks"] = {}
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
                                                   if key in map_ids}}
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
        if held_surface is not None or demo_background:
            semantic.update(mapping_mode="background", confirmed_instance_id="", sam3_generation=0)
            for view in (*views.values(), *coverage_views.values()):
                view['instance_masks'] = {}
        transport = {"exclusion_state": exclusion_state, "timestamp_matched": stationary_capture is not None}
        payload = encode_project_semantic_request(semantic, **transport)
        payload['coverage_rgbd'] = encode_project_semantic_request(
            {**semantic, 'views': coverage_views}, **transport)
        if stationary_capture is not None:
            payload['stationary_capture'] = stationary_capture
        lifecycle.setdefault('required_entity_ids', [obj['id'] for obj in entities
            if obj.get('kind') not in {'marker', 'table'} and not obj.get('retired', False)])
        if 'unpack_work_area' in snapshot:
            lifecycle['unpack_work_area'] = snapshot['unpack_work_area']
        payload['mapping_lifecycle'] = lifecycle
        payload['declared_geometry_ids'] = sorted(declared_ids)
        lifecycle['required_entity_ids'] = sorted(set(lifecycle['required_entity_ids']) & declared_ids)

        visible_ids = set().union(*(set(view['instance_masks']) for view in views.values()))
        if 'retained_visible_sources' in lifecycle:
            lifecycle['retained_visible_sources'] = {key: frame for key, frame in lifecycle['retained_visible_sources'].items()
                                                     if key in visible_ids}
        payload['geometry_objects'] = []
        for obj in snapshot['objects']:
            if obj.get('kind') in {'table', 'marker'} or obj['id'] not in visible_ids:
                continue
            geometry = ({'cad': deepcopy(obj['cad'])} if obj.get('cad') is not None
                        else {'geometry_type': 'obb', 'obb': current_object_obb(snapshot, obj)})
            payload['geometry_objects'].append({'id': obj['id'], 'kind': obj['kind'],
                'observation_id': snapshot['observation_id'], 'generation': snapshot['generation'], **geometry})
        if snapshot.get("demo_mapping") is True or demo_background:
            payload["demo_mapping"] = True
            payload["demo_tables"] = snapshot.get("demo_tables")
        if held_surface is not None:
            payload["held_instance_id"] = target_id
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
        result = self.request("/perception/build", {**payload, "planning_settings": settings,
                            "instance_floor_heights_m": {obj['id']: float(obj['placement_reference']['floor_z_m'])
                                for obj in snapshot['objects'] if obj['id'] in visible_ids and obj.get('kind') == 'bin'
                                and 'floor_z_m' in obj.get('placement_reference', {})},
                            "camera_capture_metadata": camera_capture_metadata,
                            "checkpoint": snapshot.get("checkpoint"),
                            "full_observation_complete": lifecycle['requested_scope'] == 'global',
                            "mapping_max_sphere_radius_m": float(np.ceil(radius / .05) * .05),
                            "exclusion_state": exclusion_state, "gripper_joint_positions_rad": {
                                arm: float(state["gripper_position_rad"])
                                for arm, state in snapshot["arms"].items()},
                            "selected_surface_world_m": [] if target is None else np.asarray(target["points_world_m"]).tolist()})
        workspace = result.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        if (result.get('unlisted_depth_policy') != 'head_depth_anonymous_tsdf_esdf'
                or result.get('declared_geometry_ids') != sorted(declared_ids)
                or workspace.get('camera_ids') != ['3'] or workspace.get('integrated') is not True
                or workspace.get('observation_id') != snapshot['observation_id']):
            raise AlgorithmError('planner_did_not_confirm_declared_geometry_policy')
        if parent is not None and (workspace.get('parent_scene_token') != parent['scene_token']
                or workspace.get('historical_cells_retained') is not True or workspace.get('depth_filter') != 'robot_only'
                or not workspace.get('head_depth_pixels', {}).get('valid_in_workspace')):
            raise AlgorithmError('return_geometry_unconfirmed', code='return_geometry_unconfirmed',
                details={'observation_id': snapshot['observation_id'], 'parent_scene_token': parent['scene_token'],
                         'head_depth_pixels': workspace.get('head_depth_pixels')})
        result.pop('tsdf_surfaces', None)
        for obj in payload['geometry_objects']:
            if 'obb' in obj:
                require_published_obb(result, obj['obb'])
        return {**result, "generation": snapshot["generation"], "target_id": target_id,
                "observation_id": snapshot["observation_id"], "exclusion_state": exclusion_state}

    def generate_grasps(self, snapshot, target_id, *, candidate_count=GRASPGEN_CANDIDATE_COUNT,
                        progress=None, cancelled=None):
        self._check_cancelled(cancelled)
        if type(candidate_count) is not int or not 1 <= candidate_count <= 1000:
            raise ValueError("candidate_count must be an integer from 1 to 1000")
        if snapshot.get("source") != "rgbd":
            raise AlgorithmError("GraspGen requires an observed RGBD cloud")
        target = self._target(snapshot, target_id)
        if target.get('cad') is not None:
            return self._generate_cad_grasps(snapshot, target)
        from ..perception.geometry.object_surface import best_view_mask_points

        camera, measured = best_view_mask_points(snapshot, target)
        reference = self._cloud_reference(target, measured)
        cloud_frame = self._cloud_frame(measured)
        object_points = (measured - cloud_frame[:3, 3]).astype(np.float32)
        request = {"scene_points_camera_m": np.empty((0, 3), dtype=np.float32),
                   "object_points_camera_m": object_points, "gripper_config_id": "robotiq_2f_140"}
        candidates, batches = [], []
        model = None
        # Keep the service's top-100 inference protocol. The fixed budget sets
        # the number of samples before any downstream filtering or IK.
        for batch in range(1, (candidate_count + 99) // 100 + 1):
            self._check_cancelled(cancelled)
            started = time.monotonic()
            result = self.graspgen.generate(request)
            self._check_cancelled(cancelled)
            if result.get("ok") is False:
                raise AlgorithmError(f"GraspGen: {result['error']}")
            if not result.get("candidates"):
                raise AlgorithmError("GraspGen returned no candidates")
            if model is not None and result["model"] != model:
                raise AlgorithmError("GraspGen model changed between candidate batches")
            model = result["model"]
            try:
                graspgen_tcp_binding(model)
            except ValueError as error:
                raise AlgorithmError(str(error), code='graspgen_frame_mismatch') from error
            candidates.extend({"source_batch": batch, "source_index": c["index"], "score": c["score"],
                               "T_object_grasp": rigid_matrix(c["T_camera_grasp"]).tolist()}
                              for c in result["candidates"])
            batches.append({"batch_index": batch, "candidate_count": len(result["candidates"]),
                            "duration_s": time.monotonic() - started})
            if progress is not None:
                progress("graspgen_batch_complete", "GraspGen 候选采样完成", batches[-1])
        candidates.sort(key=lambda candidate: (-candidate["score"], candidate["source_batch"],
                                               candidate["source_index"]))
        candidates = [{"index": index, **candidate} for index, candidate in enumerate(candidates)]
        world = cloud_frame @ np.asarray([candidate['T_object_grasp'] for candidate in candidates])
        binding = graspgen_tcp_binding(model)
        fronts = world @ np.asarray(binding['T_model_tcp_robot_front_at_zero_advance'])
        for candidate, model_tcp, tcp in zip(candidates, world, fronts, strict=True):
            candidate['T_world_model_tcp'] = model_tcp.tolist()
            candidate['T_world_tcp_before_insertion'] = tcp.tolist()
            candidate['T_world_tcp'] = candidate['T_world_tcp_before_insertion']
        all_generated = deepcopy(candidates)
        candidates = candidates[:candidate_count]
        return {"candidates": candidates, "all_generated_candidates": all_generated,
                "graspgen_input_source": "best_single_mask_rgbd", "camera_id": camera,
                "surface_camera_ids": [camera],
                "model": model, "frame": f"cloud:{target_id}",
                'tool_profile_revision': TOOL_PROFILE['revision'], 'tcp_frame': 'gripper_front',
                'tcp_conversion': binding,
                "T_world_cloud": cloud_frame.tolist(),
                "graspgen_input": request,
                "requested_candidate_count": candidate_count, "candidate_count": len(candidates), "batches": batches,
                "generation": snapshot["generation"], "observation_id": snapshot["observation_id"],
                "cloud": reference}

    def _generate_cad_grasps(self, snapshot, target):
        from ..cad.grasps import CadGraspError, CadGraspLibrary

        cad = target['cad']
        if (cad.get('instance_id') != target['id'] or any(cad.get(key) != snapshot.get(key)
                for key in ('observation_id', 'generation'))):
            raise AlgorithmError('cad_pose_binding_stale')
        if cad.get('pose_validation', {}).get('accepted') is not True:
            raise AlgorithmError('cad_pose_not_validated')
        library = self.cad_grasp_library or CadGraspLibrary(
            os.getenv('LUNA_CAD_ROOT', str(PROJECT_ROOT.parent / 'CAD')))
        try:
            source = {'source_asset_id': cad['source_asset_id']} if cad.get('source_asset_id') else {}
            result = library.generate(asset_id=cad['asset_id'], source_sha256=cad['source_sha256'],
                T_world_source=cad['T_world_source'], **source)
        except CadGraspError as error:
            raise AlgorithmError(str(error), code=error.code) from error
        return {**result,
            'requested_candidate_count': result['candidate_count'], 'model': cad['asset_id'],
            'frame': 'original_CAD',
            'tool_profile_revision': TOOL_PROFILE['revision'],
            'generation': snapshot['generation'], 'observation_id': snapshot['observation_id'],
            'cloud': self._cloud_reference(target), 'sampling_input_digest': result['library_sha256'],
            'batches': [{'batch_index': 1, 'candidate_count': result['candidate_count'],
                        'source': 'cad_offline_library'}]}

    @staticmethod
    def _check_cancelled(cancelled):
        if cancelled is not None and cancelled.is_set():
            raise AlgorithmError("algorithm operation was cancelled", code="planning_cancelled")

    @staticmethod
    def _graspgen_replay_inputs(replay):
        # Preserve submitted arrays and their frame/provenance; never rebuild
        # missing historical inference input from a measured target cloud.
        fields = ("graspgen_request", "T_world_cloud", "observation_id",
                  "graspgen_input_source", "graspgen_input_sampling",
                  "completion_provenance", "graspgen_input_cloud", "measurement_camera_selection",
                  "measured_cloud_reference", "completed_geometry_points_world_m")
        return deepcopy({key: replay[key] for key in fields if key in replay})

    def evaluate_reachability(self, snapshot, target_id, destination_id=None, *, requested_arm=None,
                              placement_request=None, planning_settings=None):
        from ..perception.geometry.observation_geometry import measured_position

        if requested_arm not in (None, 'A', 'B'):
            raise ValueError('invalid_requested_arm')
        target = self._target(snapshot, target_id)
        destination = self._target(snapshot, destination_id) if destination_id else None
        positions = []
        for obj in ([target, destination] if destination is not None else [target]):
            position = measured_position(obj)
            if position is None:
                raise ValueError('reachability_requires_measured_center:' + obj['id'])
            positions.append(position.tolist())
        result = {}
        for arm in ((requested_arm,) if requested_arm else ('A', 'B')):
            items = self.workspace_lookup(arm, positions)
            if (not isinstance(items, list) or len(items) != len(positions)
                    or any(not isinstance(item, dict) or type(item.get('reachable')) is not bool
                    or item.get('position_world_m') != position for item, position in zip(items, positions))):
                raise AlgorithmError('invalid workspace lookup response')
            source_ik = items[0]
            destination_ik = items[1] if destination else None
            result[arm] = {'arm': arm, 'target_id': target_id, 'destination_id': destination_id,
                'source': source_ik, 'destination': destination_ik,
                'reachable': source_ik['reachable'] and (destination_ik is None or destination_ik['reachable']),
                'feasibility_scope': 'offline_position_workspace', 'collision_checked': False,
                'complete_path_status': 'not_planned'}
        return result

    @staticmethod
    def _bound_tool_fk(evidence, joints_rad, joint_names, arm, scene):
        side = "L" if arm == "A" else "R"
        names = [f"Joint{i}_{side}" for i in range(1, 8)]
        try:
            expected = {"source": "curobov2fast_public_compute_kinematics", "frame": "world",
                        "arm": arm, "tool_frame": TCP_FRAMES[arm],
                        "scene_token": scene["scene_token"], "joint_names": names}
            if not isinstance(evidence, dict) or any(evidence.get(k) != v for k, v in expected.items()):
                raise ValueError("FK binding differs from the current arm, frame or scene")
            q = np.asarray(joints_rad, dtype=float)
            fk_q = np.asarray(evidence["joints_rad"], dtype=float)
            if (list(joint_names) != names or q.shape != (7,) or fk_q.shape != (7,)
                    or not np.isfinite(q).all() or not np.array_equal(q, fk_q)):
                raise ValueError("FK configuration differs from the accepted joints")
            return rigid_matrix(evidence["T_world_tcp"])
        except (KeyError, TypeError, ValueError) as error:
            raise AlgorithmError(f"invalid achieved tool FK: {error}",
                                 code="planning_fk_evidence_invalid") from error

    def evaluate_arms(self, snapshot, target_id, grasps, scene, *, planning_settings=None,
                      progress=None, cancelled=None, requested_arm=None):
        if requested_arm not in (None, 'A', 'B'):
            raise ValueError('invalid_requested_arm')
        arm = grasps.get('arm')
        if arm not in ('A', 'B'):
            raise AlgorithmError('grasp_candidates_require_executing_arm')
        if requested_arm not in (None, arm):
            raise AlgorithmError('grasp_candidate_arm_mismatch')
        if grasps.get('tool_profile_revision') != TOOL_PROFILE['revision']:
            raise AlgorithmError('grasp_candidate_tool_profile_changed')
        if grasps.get('tcp_frame') != TCP_FRAMES[arm]:
            raise AlgorithmError('grasp_candidate_tcp_frame_mismatch')
        self._check_cancelled(cancelled)
        self._binding(snapshot, target_id, scene)
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        sampling = ({"sampling_round": grasps["sampling_round"]} if "sampling_round" in grasps else {})
        replay_inputs = self._graspgen_replay_inputs(grasps.get("candidate_replay", {}))
        candidates = grasps["candidates"]
        if not candidates:
            raise AlgorithmError("cannot evaluate an empty grasp candidate set")
        indices = [candidate["index"] for candidate in candidates]
        if (any(type(index) is not int for index in indices) or len(set(indices)) != len(indices)
                or any(not np.isfinite(candidate["score"]) for candidate in candidates)):
            raise AlgorithmError("GraspGen returned invalid candidate indices or scores")
        peer = 'B' if arm == 'A' else 'A'
        poses = [rigid_matrix(candidate['T_world_tcp']) for candidate in candidates]
        valid = [{**sampling, **{key: candidate[key] for key in
                  ('source_batch', 'source_index', 'source', 'grasp_id', 'base_grasp_id', 'graspgen_index',
                   'roll_variant_deg', 'rag_contact', 'cad_fingertip_check',
                   'insertion_reference', 'insertion_m') if key in candidate},
                  'candidate_index': candidate['index'], 'score': candidate['score'],
                  'T_world_tcp': poses[index].tolist(), 'nominal_T_world_tcp': poses[index].tolist()}
                 for index, candidate in enumerate(candidates)]
        result = {**sampling, **({"graspgen_replay_inputs": replay_inputs} if replay_inputs else {}),
                  "valid_candidates": valid, "tested_count": len(candidates),
                  "arm": arm, "target_id": target_id,
                  "start_joints_deg": np.rad2deg(snapshot["arms"][arm]["joints_rad"]).tolist(),
                  "other_joints_deg": np.rad2deg(snapshot["arms"][peer]["joints_rad"]).tolist(),
                  "planning_settings": deepcopy(settings), "batches": [],
                  "scene_token": scene["scene_token"], "generation": snapshot["generation"],
                  "tool_profile_revision": TOOL_PROFILE["revision"], "tcp_frame": TCP_FRAMES[arm]}
        return {arm: result}

    @staticmethod
    def _plan_phases(item, arm):
        flags = ("goalset_success", "approach_success", "grasp_success", "lift_success")
        if any(type(item.get(flag)) is not bool for flag in flags):
            raise AlgorithmError("planner returned invalid phase success flags")
        if not item["success"]:
            return None
        if not all(item[flag] for flag in flags):
            raise AlgorithmError("planner marked an incomplete three-phase trajectory as successful")
        names = [f"Joint{i}_{'L' if arm == 'A' else 'R'}" for i in range(1, 8)]
        phases = {}
        try:
            for name in ("approach", "grasp", "lift"):
                phase = item["phases"][name]
                joint_names = phase["joint_names"]
                if len(joint_names) != len(set(joint_names)):
                    raise ValueError("duplicate joint names")
                order = [joint_names.index(joint) for joint in names]
                raw = np.asarray(phase["positions_rad"], dtype=float)
                if raw.ndim != 2 or raw.shape[1] != len(joint_names) or raw.shape[0] < 2:
                    raise ValueError("invalid trajectory shape")
                velocity = np.asarray(phase["velocities_rad_s"], dtype=float)
                acceleration = np.asarray(phase["accelerations_rad_s2"], dtype=float)
                if velocity.shape != raw.shape or acceleration.shape != raw.shape:
                    raise ValueError("invalid trajectory derivative shape")
                raw_dt = float(phase["interpolation_dt_s"])
                if (not all(np.isfinite(values).all() for values in (raw, velocity, acceleration))
                        or not np.isfinite(raw_dt) or raw_dt <= 0):
                    raise ValueError("invalid trajectory samples or dt")
                phases[name] = {"positions_rad": raw[:, order].tolist(),
                                "velocities_rad_s": velocity[:, order].tolist(),
                                "accelerations_rad_s2": acceleration[:, order].tolist(),
                                "interpolation_dt_s": raw_dt}
        except (KeyError, TypeError, ValueError, IndexError) as error:
            raise AlgorithmError(f"planner returned invalid trajectory samples: {error}") from error
        return phases

    @staticmethod
    def _native_phases(values, arm):
        joint_names = [f"Joint{i}_{'L' if arm == 'A' else 'R'}" for i in range(1, 8)]
        result = {}
        for name, phase in values.items():
            try:
                names = phase["joint_names"]
                if len(names) != len(set(names)):
                    raise ValueError("duplicate joint names")
                order = [names.index(joint) for joint in joint_names]
                arrays = [np.asarray(phase[key], dtype=float) for key in
                          ("positions_rad", "velocities_rad_s", "accelerations_rad_s2")]
                if (arrays[0].ndim != 2 or arrays[0].shape[1] != len(names) or len(arrays[0]) < 2
                        or any(values.shape != arrays[0].shape or not np.isfinite(values).all()
                               for values in arrays)):
                    raise ValueError("invalid trajectory samples or derivatives")
                dt = float(phase["interpolation_dt_s"])
                if not np.isfinite(dt) or dt <= 0:
                    raise ValueError("invalid sample period")
                result[name] = {key: array[:, order].tolist() for key, array in zip(
                    ("positions_rad", "velocities_rad_s", "accelerations_rad_s2"), arrays)}
                result[name]["interpolation_dt_s"] = dt
                if phase.get('terminal_state') is not None:
                    result[name]['terminal_state'] = deepcopy(phase['terminal_state'])
            except (KeyError, TypeError, ValueError, IndexError) as error:
                raise AlgorithmError("invalid native phase " + name + ": " + str(error),
                                     code="algorithm_invalid_response") from error
        return result

    @staticmethod
    def _motion_request(observation, arm, scene, goal, settings):
        transform = rigid_matrix(goal)
        quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
        peer = "B" if arm == "A" else "A"
        return {"arm": arm,
                "start_joints_deg": np.rad2deg(observation["arms"][arm]["joints_rad"]).tolist(),
                "other_joints_deg": np.rad2deg(observation["arms"][peer]["joints_rad"]).tolist(),
                "goal_position_m": transform[:3, 3].tolist(),
                "goal_quaternion_wxyz": [float(quaternion[3]), *quaternion[:3].tolist()],
                "freq_hz": settings["freq_hz"], "max_attempts": settings["plan_max_attempts"],
                "scene_token": scene["scene_token"], "planning_settings": settings,
                "gripper_joint_positions_rad": {
                    name: float(feedback["gripper_position_rad"]) for name, feedback in observation["arms"].items()}}

    def validate_execution(self, observation, arm, scene, phase, command, binding=None, *,
                           planning_settings=None, gripper_end_position_rad=None,
                           contact_goal_pose_world=None, previous_check=None, retain_attachment_after_open=False):
        self._binding(observation, scene["target_id"], scene)
        check_planned_joints(arm, command["positions_rad"], phase, scene['scene_token'], dt=command['dt'])
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        peer = "B" if arm == "A" else "A"
        payload = {"arm": arm, "phase": phase, "scene_token": scene["scene_token"],
                   "positions_rad": command["positions_rad"],
                   "current_joints_rad": observation["arms"][arm]["joints_rad"],
                   "joint_names": [f"Joint{i}_{'L' if arm == 'A' else 'R'}" for i in range(1, 8)],
                   "other_joints_deg": np.rad2deg(observation["arms"][peer]["joints_rad"]).tolist(),
                   "planning_settings": settings, "gripper_joint_positions_rad": {
                       name: float(value["gripper_position_rad"]) for name, value in observation["arms"].items()}}
        payload["gripper_geometry_mode"] = (
            "fixed_open" if phase in {"approach_grasp", "grasp", "grasp_lift", "close", "open_grasp",
                                      "approach", "place", "retreat"} else "actual")
        if binding is not None:
            payload["carrying_binding"] = binding
        if retain_attachment_after_open:
            if phase != 'open' or binding is None:
                raise ValueError('place_open_requires_attachment')
            payload['retain_attachment_after_open'] = True
        if phase == 'retreat' and binding is None:
            raise ValueError('place_retreat_requires_attachment')
        if contact_goal_pose_world is not None:
            payload["contact_goal_pose_world"] = rigid_matrix(contact_goal_pose_world).tolist()
        if phase in ("close", "open", "open_grasp"):
            payload["gripper_start_position_rad"] = observation["arms"][arm]["gripper_position_rad"]
            payload["gripper_end_position_rad"] = gripper_end_position_rad
        payload = solver_payload(payload)
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                            allow_nan=False).encode()).hexdigest()
        # Reuse only a proof for the identical final command and geometry.
        # Any changed path, peer, fingers, attachment or scene sends a fresh query.
        if (previous_check is not None and previous_check.get('binding_sha256') == expected
                and previous_check.get('scene_token') == scene['scene_token']
                and previous_check.get('collision_free') is True
                and previous_check.get('attached') is (binding is not None)
                and (len(command['positions_rad']) == 1
                     or (previous_check.get('independent_arm_clearance') or {}).get('clear') is True)):
            return {**deepcopy(previous_check), 'reused': True}
        result = self.request("/carrying/validate", payload)
        if result.get("scene_token") != scene["scene_token"] or result.get("binding_sha256") != expected:
            raise AlgorithmError("collision proof differs from submitted command", code="collision_proof_mismatch")
        if result.get("collision_free") is not True:
            if result.get("failure_reason") == "observation_coverage_insufficient":
                raise AlgorithmError("command lacks depth evidence inside the observed task region",
                                     code="execution_observation_coverage_insufficient", details=result)
            raise AlgorithmError("command collides", code="execution_collision", details=result)
        if len(command['positions_rad']) > 1 and (result.get('independent_arm_clearance') or {}).get('clear') is not True:
            raise AlgorithmError("moving arm command lacks inter-arm clearance evidence", code="collision_proof_mismatch")
        if result.get("attached") is not (binding is not None):
            raise AlgorithmError("collision proof has a different attachment state", code="collision_proof_mismatch")
        return result

    @staticmethod
    def _held_binding(observation, target_id, arm, scene, holding):
        from .carrying import held_collision_binding

        return held_collision_binding(holding, scene, arm, target_id)




    def clear_carrying(self):
        return self.request("/carrying/clear", {})

    def prepare_carrying(self, observation, arm, scene, holding, *, planning_settings=None):
        self._binding(observation, holding["instance_id"], scene)
        if holding.get('grasp_support_reference'):
            from .carrying import selected_grasp_pose
            from .place.surfaces import restore_legacy_grasp_binding

            restore_legacy_grasp_binding(holding, scene)
            selected_grasp_pose(holding)
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        binding = self._held_binding(observation, holding["instance_id"], arm, scene, {**holding, 'attached': False})
        payload = self._motion_request(observation, arm, scene, observation["arms"][arm]["tcp"], settings)
        payload['next_motion_kind'] = 'place'
        result = self.request("/carrying/prepare", {**payload, "carrying_binding": binding})
        expected = {key: binding[key] for key in ('arm', 'instance_id', 'observation_id', 'generation', 'scene_token')}
        if selected := (binding.get('measurement_provenance') or {}).get('selected_grasp'):
            if result.get('selected_grasp') != selected:
                raise AlgorithmError('cuRobo attachment returned a different grasp', code='attachment_grasp_reference_mismatch')
        expected['carrying_owner_id'] = binding['owner_id']
        expected['gripper_joint_positions_rad'] = payload['gripper_joint_positions_rad']
        if result.get("attached") is not True or any(result.get(key) != value for key, value in expected.items()):
            raise AlgorithmError("attachment preparation failed", code="attachment_not_applied")
        return result

    def detach_carrying(self):
        return self.request("/carrying/detach", {})

    def plan_dual_observation_motion(self, observation, scene, goals, *, planning_settings=None,
                                    terminal_return=False, carrying_binding=None, moving_arm=None):
        self._binding(observation, scene["target_id"], scene)
        if carrying_binding is not None and not terminal_return:
            raise AlgorithmError('carrying observation return requires terminal policy')
        if scene.get("exclusion_state") != "observation" and not scene.get('return_after_place') and not terminal_return:
            raise AlgorithmError("observation motion requires target-inclusive scene")
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        payload = {"scene_token": scene["scene_token"], "planning_settings": settings,
                   'terminal_return': terminal_return, 'carrying_binding': carrying_binding,
                   'return_after_place': bool(scene.get('return_after_place')),
                   "start_joints_deg": {a: np.rad2deg(observation["arms"][a]["joints_rad"]).tolist() for a in ("A", "B")},
                   "goal_joints_deg": {a: np.rad2deg(goals[a]).tolist() for a in ("A", "B")},
                   "gripper_joint_positions_rad": {a: observation["arms"][a]["gripper_position_rad"] for a in ("A", "B")}}
        if moving_arm is not None:
            if moving_arm not in ('A', 'B') or terminal_return or carrying_binding is not None:
                raise ValueError('invalid_single_arm_observation_return')
            peer = 'B' if moving_arm == 'A' else 'A'
            payload['moving_arm'] = moving_arm
            payload['goal_joints_deg'][peer] = payload['start_joints_deg'][peer]
        result = self.request("/tools/plan_dual_observation", payload)
        if moving_arm is not None:
            fixed = np.asarray(result.get('trajectories', {}).get(peer), dtype=float)
            if (result.get('moving_arm') != moving_arm or fixed.ndim != 2 or fixed.shape[1] != 7
                    or not len(fixed) or not np.all(fixed == payload['start_joints_deg'][peer])):
                raise AlgorithmError('observation_planner_changed_stationary_arm')
        if result.get("scene_token") != scene["scene_token"] or result.get("attached") is not (carrying_binding is not None):
            raise AlgorithmError("dual observation returned stale or attached trajectory")
        paths = {a: np.deg2rad(result["trajectories"][a]).tolist() for a in ("A", "B")}
        for arm, path in paths.items():
            check_planned_joints(arm, path, 'observation', scene['scene_token'], dt=result['sample_dt_s'])
        return {"paths": paths,
                "dt": result["sample_dt_s"], "scene_token": scene["scene_token"],
                **{key: result[key] for key in ("planning_time_s", "request_timings", "transport_timings") if key in result}}

    def validate_dual_observation(self, observation, scene, paths, *, planning_settings=None,
                                  terminal_return=False, carrying_binding=None):
        if carrying_binding is not None and not terminal_return:
            raise AlgorithmError('carrying observation return requires terminal policy')
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        for arm, path in paths.items():
            check_planned_joints(arm, path, 'dual_observation', scene['scene_token'])
        result = self.request("/tools/validate_dual_observation", {
            'terminal_return': terminal_return, 'carrying_binding': carrying_binding,
            'return_after_place': bool(scene.get('return_after_place')),
            "scene_token": scene["scene_token"], "planning_settings": settings,
            "expected_scene_token": scene["scene_token"],
            "points_deg": {a: np.rad2deg(paths[a]).tolist() for a in ("A", "B")},
            "gripper_joint_positions_rad": {a: observation["arms"][a]["gripper_position_rad"] for a in ("A", "B")}})
        if (result.get("scene_token") != scene["scene_token"] or result.get("collision_free") is not True
                or result.get('attached') is not (carrying_binding is not None)
                or result.get('command_point_count') != len(paths['A'])
                or (result.get('independent_arm_clearance') or {}).get('clear') is not True):
            raise AlgorithmError("dual observation command failed independent-arm collision checking")
        return result



    def _grasp_plan_evidence(self, candidate, item, phases, snapshot, target_id, arm, scene, settings, obstacles):
        raise NotImplementedError("grasp selection requires validated endpoint FK")

    def plan_grasp(self, snapshot, target_id, arm, evaluations, scene, *, planning_settings=None,
                   progress=None, cancelled=None):
        def check_cancelled():
            self._check_cancelled(cancelled)

        check_cancelled()
        self._binding(snapshot, target_id, scene)
        if arm not in {"A", "B"}:
            raise AlgorithmError("execution arm must be A or B")
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        evaluation = evaluations[arm]
        sampling = {key: deepcopy(evaluation[key]) for key in ("sampling_round", "sampling_evidence")
                    if key in evaluation}
        # Pool history contains prior batches. Embedding it in each new batch
        # recursively multiplies the archive when another pool is attempted.
        batch_sampling = {key: sampling[key] for key in ("sampling_round",) if key in sampling}
        replay_inputs = self._graspgen_replay_inputs(evaluation.get("graspgen_replay_inputs", {}))
        expected = {"arm": arm, "target_id": target_id, "generation": snapshot["generation"],
                    "scene_token": scene["scene_token"], "planning_settings": settings,
                    "tool_profile_revision": TOOL_PROFILE["revision"], "tcp_frame": TCP_FRAMES[arm]}
        for field, value in expected.items():
            if evaluation.get(field) != value:
                raise AlgorithmError(f"IK evaluation {field} differs from the requested plan",
                                     code="planning_stale_evaluation")
        peer = "B" if arm == "A" else "A"
        joint_drift = {}
        for field, checked_arm in (("start_joints_deg", arm), ("other_joints_deg", peer)):
            frozen = np.asarray(evaluation.get(field), dtype=float)
            current = np.rad2deg(snapshot["arms"][checked_arm]["joints_rad"])
            if frozen.shape != (7,) or not np.isfinite(frozen).all():
                raise AlgorithmError("IK evaluation has invalid frozen start joints")
            joint_drift[checked_arm] = float(np.max(np.abs(current - frozen)))
            if not joint_drift_within_limit(joint_drift[checked_arm]):
                raise AlgorithmError(f"arm {checked_arm} moved since goalset preparation",
                                     code="planning_start_changed", details={"joint_drift_deg": joint_drift,
                                     "threshold_deg": JOINT_FEEDBACK_TOLERANCE_DEG})
        failures, batches = [], []
        candidates = evaluation["valid_candidates"]
        indices = [candidate["candidate_index"] for candidate in candidates]
        if (len(indices) != len(set(indices)) or any(type(index) is not int for index in indices)
                or any(not np.isfinite(candidate["score"]) for candidate in candidates)):
            raise AlgorithmError("IK evaluation has invalid candidate indices or scores")
        planner_fields = ("freq_hz", "approach_axis", "approach_offset_m", "approach_in_tool_frame",
                          "lift_axis", "lift_offset_m", "lift_in_tool_frame",
                          "trajectory_collision_clearance_m", "optimizer_collision_activation_distance_m")
        request_base = {"arm": arm, "start_joints_deg": evaluation["start_joints_deg"],
                        "other_joints_deg": evaluation["other_joints_deg"], "scene_token": scene["scene_token"],
                        "gripper_joint_positions_rad": {a: snapshot['arms'][a]['gripper_position_rad'] for a in ('A', 'B')},
                        "planning_settings": settings,
                        **{key: settings[key] for key in planner_fields}}
        planned_count = 0
        measured_start = np.asarray(snapshot["arms"][arm]["joints_rad"], dtype=float)
        goalset_limit = settings['grasp_goalset_size']
        # Prefer enough pad coverage, then down/forward approach. Past half the
        # pad length there is no reward for driving closer to the support.
        from ..robot.frames import TCP_POSITION_TOLERANCE_M
        from .grasp.poses import RAG_PAD_HALF_Y, RAG_PAD_Z, measured_finger_obstacles, obb_pad_alignment

        target = self._target(snapshot, target_id)
        obb = current_object_obb(snapshot, target) if target.get('cad') is None else None
        if obb is not None:
            box = np.asarray(obb['T_world_obb'])
            half_size = np.asarray(obb['dimensions_m']) / 2

        def grasp_metrics(pose):
            metrics = grasp_direction(pose)
            if obb is not None:
                metrics.update(obb_pad_alignment(pose, box, half_size))
            return metrics

        def priority(direction, contact, score, *, lift_collisions=None):
            depth = direction['pad_overlap_m'] if obb is not None else contact.get('engagement_m', 0.)
            coverage = min(depth, (RAG_PAD_Z[1] - RAG_PAD_Z[0]) / 2)
            outside_pad = max(0., direction.get('pad_center_offset_m', 0.) - RAG_PAD_HALF_Y)
            return (outside_pad, -coverage, lift_collisions, direction['direction_cost_deg'], -score)

        # The solver can select any member of a goalset. Keep centered OBB grasps
        # with at least one pad width of engagement separate from shallow grasps.
        preferred, others = [], []
        for candidate in candidates:
            metrics = grasp_metrics(candidate['T_world_tcp'])
            centered = (obb is not None and metrics['pad_center_offset_m'] <= RAG_PAD_HALF_Y
                        and metrics['pad_overlap_m'] >= 2 * RAG_PAD_HALF_Y)
            rank = priority(metrics, candidate.get('rag_contact', {}), candidate['score'])
            pool = preferred if centered else others
            pool.append((rank, candidate['candidate_index'], candidate))

        group_size = min(goalset_limit, max(1, math.ceil(len(candidates) / (1 + GRASP_COMPARISON_ATTEMPTS))))
        chunks = []
        for pool in (preferred, others):
            ranked = [candidate for _, _, candidate in sorted(pool)]
            chunks.extend(ranked[i:i + group_size] for i in range(0, len(ranked), group_size))
        remaining_candidates = [c for chunk in chunks for c in chunk]
        choices = []
        first_success_batch = None
        candidate_groups = {c['candidate_index']: group for group, chunk in enumerate(chunks, 1) for c in chunk}
        # One frozen observation for this plan. Bound every accepted FK endpoint,
        # including its full allowed error, and still check the actual pose of each solution.
        obstacles = measured_finger_obstacles(snapshot, target_id, arm,
            [c['nominal_T_world_tcp'] for c in candidates], endpoint_tolerance=TCP_POSITION_TOLERANCE_M)
        original_group_count = len(chunks)
        for batch_index, chunk in enumerate(chunks, 1):
            check_cancelled()
            request = {**request_base, "comparison_only": bool(choices), "goal_matrices_world":
                       [rigid_matrix(candidate["T_world_tcp"]).tolist() for candidate in chunk]}
            batch_data = {**batch_sampling, "arm": arm, "planning_stage": "grasp", "batch_index": batch_index,
                          "batch_count": len(chunks), "goalset_limit": goalset_limit,
                          "request_index": batch_index, "comparison_only": request["comparison_only"],
                          "candidate_group_index": candidate_groups[chunk[0]['candidate_index']],
                          "candidate_group_count": original_group_count,
                          "candidate_indices": [candidate["candidate_index"] for candidate in chunk],
                          "duration_s": 0., "success_count": 0}
            if progress is not None:
                progress("planning_batch_start", "cuRoboV2-Fast plan_grasp goalset 开始", batch_data)
            check_cancelled()
            started = time.monotonic()
            try:
                response = self.request("/tools/plan_grasp", request)
            except AlgorithmError:
                check_cancelled()
                raise
            check_cancelled()
            if progress is not None:
                progress("planning_batch_replay", "保存官方goalset候选与选中轨迹", {
                    **batch_data, "candidate_replay": {**replay_inputs, **batch_sampling,
                        "stage": "after_plan_grasp", "target_id": target_id,
                        "candidate_indices": batch_data["candidate_indices"],
                        "planning_candidates": deepcopy(chunk),
                        "request": deepcopy(request), "response": deepcopy(response),
                        "measured_points_world_m": np.asarray(
                            self._target(snapshot, target_id)["points_world_m"]).copy()}})
            if response.get('scene_token') != scene['scene_token']:
                raise AlgorithmError('grasp goalset returned a stale scene', code='planning_stale_scene')
            selected = response.get('goalset_index')
            if selected is None:
                failure = {'stage': 'planner', 'status': response.get('status'), 'error': response.get('error'),
                    'phase_success': {phase: response.get(phase + '_success')
                                      for phase in ('goalset', 'approach', 'grasp', 'lift')}}
                if response.get('goalset_success') is not False or not determinate_grasp_failure(failure):
                    raise AlgorithmError('official goalset returned unresolved evidence',
                        code='grasp_goalset_failed', details=response)
                selected_pairs = [(candidate, response) for candidate in chunk]
            elif type(selected) is not int or not 0 <= selected < len(chunk):
                raise AlgorithmError('invalid official goalset index', code='algorithm_invalid_response')
            else:
                selected_pairs = [(chunk[selected], response)]
            accepted = None
            batch_failures = []
            for candidate, item in selected_pairs:
                check_cancelled()
                phases = self._plan_phases(item, arm)
                if phases is None:
                    batch_failures.append({"candidate_index": candidate["candidate_index"],
                                           "stage": "planner",
                                           "score": candidate["score"], "status": item.get("status"),
                                           "error": item.get("error"),
                                           "lift_direction": item.get("lift_direction"),
                                           "phase_success": {phase: item[f"{phase}_success"]
                                                             for phase in ("goalset", "approach", "grasp", "lift")}})
                    continue
                try:
                    goal_evidence = self._grasp_plan_evidence(
                        candidate, item, phases, snapshot, target_id, arm, scene, settings, obstacles)
                except AlgorithmError as error:
                    if error.code not in {"planning_grasp_endpoint_rejected", "gripper_sweep_table_collision"}:
                        raise
                    batch_failures.append({"candidate_index": candidate["candidate_index"],
                        "score": candidate["score"], "code": error.code,
                        "stage": "grasp_endpoint_validation", "details": error.details})
                    continue
                # Joint travel breaks ties after orientation and grasp quality.
                positions = np.concatenate([measured_start[None, :], *[
                    np.asarray(phases[name]["positions_rad"], dtype=float)
                    for name in ("approach", "grasp", "lift")]])
                travel = float(np.abs(np.diff(positions, axis=0)).sum())
                check_cancelled()
                try:
                    phases = build_execution_phases(phases, settings["time_scale"])
                except (TypeError, ValueError) as error:
                    raise AlgorithmError(f"cannot prepare Hermite execution trajectory: {error}") from error
                checking = {**snapshot, 'arms': deepcopy(snapshot['arms'])}
                checks = {}
                try:
                    for name in ("approach", "grasp", "lift"):
                        check_cancelled()
                        current = np.asarray(checking["arms"][arm]["joints_rad"], dtype=float)
                        command = phases[name]
                        points = np.asarray(command["positions_rad"], dtype=float)
                        drift = float(np.max(np.abs(current - points[0])))
                        if not joint_feedback_matches(current, points[0]):
                            raise AlgorithmError("grasp phase start differs from measured joints",
                                code="planning_phase_start_changed",
                                details={"phase": name, "maximum_drift_deg": float(np.rad2deg(drift))})
                        if name != "lift":
                            command = connect_measured_start(command, current)
                            checks[name] = self.validate_execution(
                                checking, arm, scene, "approach_grasp" if name == "approach" else "grasp",
                                command, planning_settings=settings,
                                contact_goal_pose_world=candidate["T_world_tcp"])
                        else:
                            checks[name] = self.validate_execution(checking, arm, scene, 'grasp_lift',
                                command, planning_settings=settings)
                        checking["arms"][arm]["joints_rad"] = points[-1].tolist()
                except AlgorithmError as error:
                    check_cancelled()
                    if error.code not in {"planning_phase_start_changed", "execution_collision",
                                          "planning_joint_limit_exceeded", "execution_observation_coverage_insufficient"}:
                        raise
                    batch_failures.append({"candidate_index": candidate["candidate_index"],
                        "score": candidate["score"], "joint_travel_rad": travel,
                        "stage": "command_validation", "code": error.code,
                        "error": str(error), "details": error.details})
                    continue
                check_cancelled()
                accepted = {"candidate_index": candidate["candidate_index"], "score": candidate["score"],
                        "insertion_reference": candidate.get("insertion_reference"),
                        "insertion_m": candidate.get("insertion_m"),
                        "T_world_tcp": candidate["T_world_tcp"], "phases": phases,
                        "joint_travel_rad": travel, "command_checks": checks, **goal_evidence}
                achieved = goal_evidence['grasp_endpoint_fk']['T_world_tcp']
                metrics = {**grasp_metrics(achieved), 'candidate_index': candidate['candidate_index'],
                           'request_index': batch_index, 'goalset_index': selected,
                           'goalset_candidate_count': len(chunk), 'score': candidate['score'],
                           'lift_endpoint_self_collision': checks['lift']['lift_endpoint_self_collision'],
                           'joint_travel_rad': travel}
                contact = goal_evidence['final_grasp_validation'].get('cad_contact')
                if contact:
                    metrics['cad_contact'] = contact
                choices.append((metrics, accepted, response['lift_direction']))
                if first_success_batch is None:
                    first_success_batch = batch_index
            failures.extend(batch_failures)
            planned_count += len(selected_pairs)
            attempted_indices = {row['candidate_index'] for row, _ in selected_pairs}
            remaining_candidates = [row for row in remaining_candidates if row['candidate_index'] not in attempted_indices]
            remaining_chunk = [row for row in chunk if row['candidate_index'] not in attempted_indices]
            remaining_count = len(remaining_candidates)
            stop = first_success_batch is not None and (
                remaining_count == 0 or batch_index - first_success_batch >= GRASP_COMPARISON_ATTEMPTS)
            completed = {**batch_data, "duration_s": time.monotonic() - started,
                         "success_count": int(accepted is not None),
                         "solver_success_count": int(response.get('success') is True),
                         "fresh_backend_verification_skipped": response.get("fresh_backend_verification_skipped"),
                         "command_validated_candidate_count": int(accepted is not None),
                         "failures": batch_failures,
                         "stopped_early": stop and remaining_count > 0,
                         "unplanned_candidate_count": remaining_count,
                         "effective_config": response.get("effective_config")}
            batches.append(completed)
            if progress is not None:
                progress("planning_batch_complete", "cuRoboV2-Fast plan_grasp goalset 完成", completed)
            check_cancelled()
            if batch_failures and not all(determinate_grasp_failure(row) for row in batch_failures):
                # Never substitute an earlier success for a stale or inconclusive check.
                choices.clear()
                break
            if stop:
                break
            if remaining_chunk:
                chunks.insert(batch_index, remaining_chunk)
        if choices:
            def preference(choice):
                metrics = choice[0]
                # Only checked lift endpoints have an FK uncertainty measurement.
                return (priority(metrics, metrics.get('cad_contact', {}), metrics['score'],
                                 lift_collisions=metrics['lift_endpoint_self_collision']['colliding_count']),
                        metrics['joint_travel_rad'], metrics['candidate_index'])

            winner, best, lift_direction = min(choices, key=preference)
            return {**best, **sampling, "arm": arm, "scene_token": scene["scene_token"], "target_id": target_id,
                    'lift_direction': lift_direction,
                    "excluded_object_ids": list(scene.get("excluded_object_ids", ())), "prior_failures": failures, "batches": batches,
                    "planned_candidate_count": planned_count,
                    "unplanned_candidate_indices": [row['candidate_index'] for row in remaining_candidates],
                    "selection": {"rule": "centered_obb_grasp" if obb is not None else "best_verified_down_forward_grasp",
                        "goalset_index": winner['goalset_index'],
                        "goalset_candidate_count": winner['goalset_candidate_count'],
                        "request_index": winner['request_index'],
                        "validated_directions": [metrics for metrics, _, _ in choices],
                        "additional_attempt_limit": GRASP_COMPARISON_ATTEMPTS,
                        "scope": "bounded_ranked_goalsets", "goalset_limit": goalset_limit,
                        "group_size": group_size,
                        "complete_goalset_submitted": group_size == len(candidates),
                        "raw_complete_candidate_count": len(candidates),
                        "command_validated_candidate_count": len(choices),
                        "lift_command_collision_checked": True,
                        "lift_attachment_applied": False,
                        "start_joints_rad": measured_start.tolist(),
                        "joint_names": [f"Joint{i}_{'L' if arm == 'A' else 'R'}" for i in range(1, 8)]},
                    "planning_settings": settings, "time_scale": settings["time_scale"],
                    "raw_duration_s": sum(phase["raw_duration_s"] for phase in best["phases"].values()),
                    "command_duration_s": sum(phase["command_duration_s"] for phase in best["phases"].values()),
                    "time_stretch_method": "quintic_hermite_point_insertion",
                    "start_joints_deg": evaluation["start_joints_deg"],
                    "other_joints_deg": evaluation["other_joints_deg"], "joint_drift_deg": joint_drift,
                    "joint_drift_threshold_deg": JOINT_FEEDBACK_TOLERANCE_DEG}
        exhaustion = {**expected, "scope": "internal_frozen_candidate_pool",
            "sampling_round": evaluation.get("sampling_round"),
            "start_joints_deg": deepcopy(evaluation["start_joints_deg"]),
            "other_joints_deg": deepcopy(evaluation["other_joints_deg"]),
            "candidate_indices": indices, "planned_candidate_count": planned_count,
            "unplanned_candidate_indices": [row['candidate_index'] for row in remaining_candidates],
            "outcome": "determinate_planner_failure" if candidates and len(failures) == len(candidates)
                and all(determinate_grasp_failure(row) for row in failures) else "pool_expansion_not_permitted"}
        raise AlgorithmError(f"no valid three-phase grasp plan for arm {arm}: {failures}",
            code="planning_no_valid_candidate", details={"arm": arm, "failures": failures,
                "batches": batches, "pool_exhaustion": exhaustion})

    def _complete_place_candidate(self, observation, arm, scene, binding, raw, settings, *, cancelled=None):
        phases = build_execution_phases(raw, settings["time_scale"])
        if not np.allclose(phases['approach']['positions_rad'][-1], phases['place']['positions_rad'][0],
                           atol=1e-6, rtol=0.):
            raise AlgorithmError('Release descent must start at the checked approach endpoint',
                                 code='algorithm_invalid_response')
        checks = {}
        checking = {**observation, 'arms': deepcopy(observation['arms'])}
        for name in ("approach", "place"):
            self._check_cancelled(cancelled)
            checks[name] = self.validate_execution(checking, arm, scene, name, phases[name], binding,
                                                   planning_settings=settings)
            checking["arms"][arm]["joints_rad"] = phases[name]["positions_rad"][-1]
        from ..robot.kinematics import robot_tcp

        release_tcp = np.asarray(robot_tcp(checking["arms"], arm), dtype=float)
        limits = tcp_pose_limits(PlanningSettings.model_validate(settings))
        axes = tcp_axis_check(release_tcp, arm, limits)
        checks['planned_release_axes'] = {**axes, 'arm': arm, 'limits_deg': limits, 'source': 'planned_release_joints_fk'}
        if axes['exceeded']:
            raise AlgorithmError('Planned release TCP exceeds the carrying arm orientation limits',
                                 code='place_tcp_axis_limit', details=checks['planned_release_axes'])
        # The gripper opens at release. Its collision attachment stays active through withdrawal.
        open_position = checking['arms'][arm]['gripper_limits_rad'][0]
        checks['release_collision_check'] = self.validate_execution(checking, arm, scene, 'open',
            {'positions_rad': [checking['arms'][arm]['joints_rad']], 'dt': phases['place']['dt']}, binding,
            planning_settings=settings, gripper_end_position_rad=open_position, retain_attachment_after_open=True)
        checking["arms"][arm].update(gripper_position_rad=open_position, gripper_pose_source='planned_open_for_collision_check')
        checking["arms"][arm]["tcp"] = release_tcp.tolist()
        self._check_cancelled(cancelled)
        # Both transfer offsets are fixed at +100 mm in base Z. Retrace only the
        # descent to the checked approach endpoint, with a new open-hand check.
        place = phases['place']
        phases['retreat'] = {**place, 'positions_rad': place['positions_rad'][::-1]}
        checks['retreat'] = self.validate_execution(checking, arm, scene, 'retreat', phases['retreat'],
                                                    binding, planning_settings=settings)
        self._check_cancelled(cancelled)
        return phases, checks
