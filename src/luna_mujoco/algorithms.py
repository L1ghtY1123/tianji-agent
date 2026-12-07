"""Synchronous boundaries to the independent GraspGen and cuRoboV2-Fast services."""

import hashlib
import json
import logging
import os
import threading
import time
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import TCP_FRAMES, TOOL_PROFILE, graspgen_tcp_binding, rigid_matrix
from .placement import observed_object
from .planning_settings import PlanningSettings
from .robot_errors import JOINT_FEEDBACK_TOLERANCE_DEG, joint_drift_within_limit, joint_feedback_matches
from .trajectory_postprocessing import build_execution_phases


GRASPGEN_CANDIDATE_COUNT = 400


class AlgorithmError(RuntimeError):
    def __init__(self, message, *, code="algorithm_error", details=None):
        super().__init__(message)
        self.code = code
        self.details = details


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
        'nominal_position_tolerance_exceeded': position > pos_limit + 1e-9,
        'nominal_rotation_tolerance_exceeded': rotation > rot_limit + 1e-9,
    }
    reasons = proof.get('reason')
    if not isinstance(reasons, str) or not reasons:
        return False
    return set(reasons.split(';')) == {reason for reason, rejected in checks.items() if rejected}


def determinate_grasp_failure(failure):
    """Accept finite completed numeric rejections, never missing/invalid evidence."""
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


def solver_payload(body):
    if not body or 'planning_settings' not in body:
        return body
    # Jaw insertion and container pitch are encoded in TCP goals. Base applies the optional
    # post-gripper dwell. Hash and send the same planner request.
    settings = {k: v for k, v in body['planning_settings'].items()
                if not k.startswith(('table_position_', 'box_position_', 'grasp_tcp_'))
                and k not in {'rag_mount_advance_m', 'rag_grasp_insertion_m', 'post_gripper_hold_s', 'container_release_pitch_deg'}}
    return {**body, 'planning_settings': settings}


class Algorithms:
    def __init__(self, *, curobov2fast_request=None, graspgen_client=None, perception=None, workspace_lookup=None,
                 cad_grasp_library=None):
        from graspgen_service.client import GraspGenClient

        from .perception import Perception
        from .workspace import WorkspaceAtlas
        self.curobov2fast_url = os.getenv("LUNA_CUROBOV2FAST_URL", "http://127.0.0.1:8310")
        self.graspgen = graspgen_client or GraspGenClient(
            os.getenv("LUNA_GRASPGEN_URL", "http://127.0.0.1:8323"))
        self.request = curobov2fast_request or self._request
        self.perception = perception if perception is not None else Perception()
        self.workspace_lookup = workspace_lookup or WorkspaceAtlas().query
        self.cad_grasp_library = cad_grasp_library
        self._client = None
        self._client_lock = threading.Lock()

    def close(self):
        """Release the transport after the application drains algorithm workers."""
        with self._client_lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    @staticmethod
    def table_sweep_scope(scene, observation, settings, *, release_goal=None):
        from .robot_skills.container_geometry import container_occupied_bounds

        scope = {'scene_token': scene['scene_token']}
        uncertainty = float(observation['table']['uncertainty_m'])
        if not scene.get('table_collision_enabled', scene.get('table') is not None):
            if any(observation.get(key) != scene[key] for key in ('observation_id', 'generation')):
                raise AlgorithmError('Stale gripper support observation', code='gripper_sweep_support_unobserved')
            support = observation.get('anonymous_gripper_support') or {}
            if support and any(support.get(key) != scene[key] for key in ('observation_id', 'generation')):
                raise AlgorithmError('Stale gripper support measurement', code='gripper_sweep_support_unobserved')
            scope['anonymous_support'] = support
            if support.get('status') == 'measured':
                uncertainty = float(support['uncertainty_m'])
            release = (release_goal or {}).get('release_reference', {})
            if release.get('release_mode') == 'container_release':
                box = observed_object(observation, release_goal['destination_id'])
                bounds = container_occupied_bounds(box, scene, observation)
                facet = box['placement_reference']['region_measurement']
                if (bounds != release.get('rim_provenance') or bounds['maximum_world_m'][2] != release['rim_z_m']
                        or facet.get('method') != 'registered_catalog_support_facet'
                        or facet.get('catalog_support', {}).get('kind') != 'interior_floor'
                        or any(facet.get(key) != bounds.get(key) for key in ('asset_id', 'mesh_sha256', 'generation'))
                        or facet.get('observation_id') != bounds.get('geometry_observation_id')):
                    raise AlgorithmError('Release container geometry changed', code='gripper_sweep_support_unobserved')
                scope['release_container'] = {'bounds': bounds, 'floor_facet': facet}
                uncertainty = max(uncertainty, float(box['uncertainty_m']))
        if not np.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError('invalid measured table uncertainty')
        return {**scope, 'required_clearance_m': uncertainty
                + PlanningSettings.model_validate(settings).trajectory_collision_clearance_m}

    def gripper_table_clearances(self, scope, arm, poses, driver_range_rad=None):
        payload = {**scope, 'arm': arm, 'poses': poses}
        if driver_range_rad is not None:
            interval = np.asarray(driver_range_rad, dtype=float)
            if interval.shape != (2,) or not np.isfinite(interval).all():
                raise ValueError('invalid gripper sweep driver interval')
            # The geometry RPC accepts lower/upper bounds, independently of command direction.
            payload['driver_range_rad'] = np.sort(interval).tolist()
        result = self.request('/tools/gripper_table_sweep', payload)
        gaps = np.asarray(result.get('minimum_clearances_m'), dtype=float)
        if (result.get('ok') is not True or result.get('scene_token') != scope['scene_token']
                or result.get('required_clearance_m') != scope['required_clearance_m']
                or gaps.shape != (len(poses),) or not np.isfinite(gaps).all()
                or ('anonymous_support' in scope and (len(result.get('support_covered', [])) != len(poses)
                    or not all(type(value) is bool for value in result['support_covered'])))):
            raise AlgorithmError('Invalid gripper-to-table sweep result', code='gripper_sweep_unverified')
        return result

    def require_gripper_table_clearance(self, scope, arm, pose, driver_range_rad=None):
        result = self.gripper_table_clearances(scope, arm, [pose], driver_range_rad)
        if result.get('support_covered') == [False]:
            raise AlgorithmError('Gripper goal lies outside measured support coverage',
                                 code='gripper_sweep_support_unobserved', details=result)
        if result['minimum_clearances_m'][0] <= scope['required_clearance_m']:
            raise AlgorithmError('Gripper travel crosses the measured table clearance',
                                 code='gripper_sweep_table_collision', details=result)
        return result

    def check_release_opening(self, scene, observation, settings, holding, goal, arm, tcp, driver_range):
        from .cad_support_clearance import certified_holding, destination_fingertip_clearance

        scope = self.table_sweep_scope(scene, observation, settings, release_goal=goal)
        sweep = self.require_gripper_table_clearance(scope, arm, tcp, driver_range)
        if certified_holding(holding):
            sweep['destination_fingertip_clearance'] = destination_fingertip_clearance(
                scene, observation, goal, holding, tcp, scope['required_clearance_m'])
        return sweep

    def _request(self, path, body=None):
        body = solver_payload(body)
        started = time.perf_counter()
        try:
            with self._client_lock:
                if self._client is None:
                    self._client = httpx.Client(timeout=600)
                client = self._client
            response = (client.get(self.curobov2fast_url + path) if body is None
                        else client.post(self.curobov2fast_url + path, json=body))
            received = time.perf_counter()
        except httpx.TimeoutException as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: request timed out ({type(error).__name__})",
                                 code="algorithm_request_timeout") from error
        except httpx.HTTPError as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: service unavailable ({error})",
                                 code="algorithm_service_unavailable") from error
        try:
            result = response.json()
        except ValueError as error:
            raise AlgorithmError(f"cuRoboV2-Fast {path}: response is not valid JSON",
                                 code="algorithm_invalid_response") from error
        if not isinstance(result, dict):
            raise AlgorithmError(f"cuRoboV2-Fast {path}: expected a JSON object",
                                 code="algorithm_invalid_response")
        result['transport_timings'] = {
            'request_encode_http_roundtrip_s': received - started,
            'response_decode_s': time.perf_counter() - received,
            'response_bytes': len(response.content),
            'server_timing': response.headers.get('Server-Timing'),
        }
        logging.getLogger(__name__).info('cuRoboV2-Fast request path=%s transport=%s service=%s',
            path, result['transport_timings'], result.get('request_timings'))
        if response.is_error or result.get("ok") is False:
            error = result.get("error")
            if isinstance(error, dict):
                code = self._service_error_code(error)
                details = error.get("details")
                if code in {"CUROBOV2FAST_TRAJOPT_FAILED", "CUROBOV2FAST_CUDA_CONTEXT_LOST",
                            "CUROBOV2FAST_WORKSPACE_BLOCK_COORDINATES_INVALID"}:
                    details = dict(details) if isinstance(details, dict) else {}
                    details.update(endpoint=path, http_status=response.status_code)
                    details.setdefault("message", error.get("message", "service error"))
                raise AlgorithmError(f"cuRoboV2-Fast {path}: {error.get('message', 'service error')}",
                                     code=code, details=details)
            raise AlgorithmError(f"cuRoboV2-Fast {path}: {error or f'HTTP {response.status_code}'}")
        return result

    @staticmethod
    def _service_error_code(error):
        code = error.get("code")
        message = error.get("message")
        if code == "ValueError" and isinstance(message, str) and message.isascii() and message.isidentifier():
            return message
        return code or "algorithm_error"

    def health(self):
        result = {}
        try:
            result["curobov2fast"] = self.request("/health")
        except (AlgorithmError, OSError, ValueError) as error:
            result["curobov2fast"] = {"ready": False, "error": str(error)}
        try:
            value = self.graspgen.health()
            result["graspgen"] = {**value, "ready": value.get("model_ready") is True}
        except (OSError, ValueError) as error:
            result["graspgen"] = {"ready": False, "error": str(error)}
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
        source_hint = {**(source_hint or {}), 'observation_progress': progress}
        return self.perception.observe(capture, instruction=instruction, checkpoint=checkpoint,
                                       source_hint=source_hint)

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

    def build_scene(self, snapshot, target_id, *, planning_settings=None, exclusion_state="selected",
                    head_only=False):
        from .cameras import letterbox_view
        from .collision_objects import mapping_strategy
        from .semantic_transport import encode_project_semantic_request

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
        from .container_occupancy import completed_box_entries
        objects = {entity['id']: entity for entity in entities}
        delivered = completed_box_entries(objects)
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
        evidence = (snapshot.get('visual_identity') or {}).get('evidence', {})
        quotes = set(evidence.get('declared_scene_quotes', ()))
        # Older captures preserve confirmed group-to-ID bindings for this observation.
        confirmed_ids = set(evidence.get('committed_group_ids', {}).values())
        declared_ids = set()
        for key, entity in objects.items():
            if key in delivered:
                continue
            query = entity.get('segmentation_query') or {}
            original = (entity.get('initial_reference') or {}).get('declaration') or {}
            quote = query.get('scene_quote') or original.get('scene_quote')
            if quote and entity.get('kind') not in {'marker', 'table'}:
                if quote in quotes or ('declared_scene_quotes' not in evidence and key in confirmed_ids):
                    declared_ids.add(key)
        if target_id and target_id not in declared_ids:
            raise AlgorithmError('target_missing_task_declaration')
        map_ids = declared_ids
        if lifecycle.get('requested_scope') == 'local':
            changed = set(lifecycle.get('changed_by_operation_ids', ())) | set(lifecycle.get('invalidated_entity_ids', ()))
            if exclusion_state == 'selected' and target_id:
                changed.add(target_id)
            map_ids = declared_ids & changed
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

                from .cameras import deproject_view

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
        payload['mapping_lifecycle'] = lifecycle
        payload['declared_geometry_ids'] = sorted(declared_ids)
        lifecycle['required_entity_ids'] = sorted(set(lifecycle['required_entity_ids']) & declared_ids)

        visible_ids = set().union(*(set(view['instance_masks']) for view in views.values()))
        if 'retained_visible_sources' in lifecycle:
            lifecycle['retained_visible_sources'] = {key: frame for key, frame in lifecycle['retained_visible_sources'].items()
                                                     if key in visible_ids}
        from .object_obb import current_object_obb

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
                            "full_observation_complete": snapshot.get('observation_pose_verified') is True,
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
        result.pop('tsdf_surfaces', None)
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
        from .object_surface import current_mask_points, ranked_mask_views

        selection = target['measurement_camera_selection']
        camera = ranked_mask_views(selection['contributing_camera_ids'], selection['valid_depth_pixels_by_camera'])[0]
        measured = current_mask_points(snapshot, target, camera_id=camera)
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
        from .cad_grasps import CadGraspError, CadGraspLibrary

        cad = target['cad']
        if (cad.get('instance_id') != target['id'] or any(cad.get(key) != snapshot.get(key)
                for key in ('observation_id', 'generation'))):
            raise AlgorithmError('cad_pose_binding_stale')
        if cad.get('pose_validation', {}).get('accepted') is not True:
            raise AlgorithmError('cad_pose_not_validated')
        library = self.cad_grasp_library or CadGraspLibrary(
            os.getenv('LUNA_CAD_ROOT', str(Path(__file__).resolve().parents[3] / 'CAD')))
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
    def _batch_items(response, count, scene_token, operation):
        if response.get("scene_token") != scene_token:
            raise AlgorithmError(f"{operation} returned a different scene token")
        items = response.get("items")
        if type(response.get("batch_size")) is not int or response["batch_size"] != count:
            raise AlgorithmError(f"{operation} returned an invalid batch size")
        if not isinstance(items, list) or len(items) != count:
            raise AlgorithmError(f"{operation} returned an invalid number of results")
        for index, item in enumerate(items):
            if (not isinstance(item, dict) or type(item.get("candidate_index")) is not int
                    or item["candidate_index"] != index or type(item.get("success")) is not bool):
                raise AlgorithmError(f"{operation} returned invalid candidate indices or success flags")
        return items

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
        from .observation_geometry import measured_position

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

    def evaluate_arms(self, snapshot, target_id, grasps, scene, *, planning_settings=None,
                      progress=None, cancelled=None, destination_id=None, requested_arm=None, placement_request):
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
                  ('source_batch', 'source_index', 'source', 'grasp_id', 'base_grasp_id', 'roll_variant_deg', 'rag_contact',
                   'insertion_reference', 'insertion_m', 'cad_fingertip_check', 'cad_support_scope') if key in candidate},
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
        if destination_id is not None:
            observed_object(snapshot, destination_id)
            result.update(destination_id=destination_id, feasibility_scope="nominal_goalset_pending_official_ik_selection",
                          place_planning_stage="after_grasp_attachment")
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
                           contact_goal_pose_world=None, previous_check=None):
        self._binding(observation, scene["target_id"], scene)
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
            "fixed_open" if binding is None and phase in {"approach_grasp", "grasp", "grasp_lift", "close", "open_grasp", "retreat"}
            else "actual")
        if binding is not None:
            payload["carrying_binding"] = binding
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

    def prepare_carrying(self, observation, arm, scene, holding, *, planning_settings=None,
                         placement_request=None):
        self._binding(observation, holding["instance_id"], scene)
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        binding = self._held_binding(observation, holding["instance_id"], arm, scene, holding)
        payload = self._motion_request(observation, arm, scene, observation["arms"][arm]["tcp"], settings)
        if placement_request and (placement_request.get('transport_region') or placement_request.get('region')):
            payload['next_motion_kind'] = 'place'
        result = self.request("/carrying/prepare", {**payload, "carrying_binding": binding})
        expected = {key: binding[key] for key in ('arm', 'instance_id', 'observation_id', 'generation', 'scene_token')}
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
        return {"paths": {a: np.deg2rad(result["trajectories"][a]).tolist() for a in ("A", "B")},
                "dt": result["sample_dt_s"], "scene_token": scene["scene_token"],
                **{key: result[key] for key in ("planning_time_s", "request_timings", "transport_timings") if key in result}}

    def validate_dual_observation(self, observation, scene, paths, *, planning_settings=None,
                                  terminal_return=False, carrying_binding=None):
        if carrying_binding is not None and not terminal_return:
            raise AlgorithmError('carrying observation return requires terminal policy')
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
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



    def _grasp_plan_evidence(self, candidate, item, phases, snapshot, target_id, arm, scene, settings):
        return {}

    def plan_grasp(self, snapshot, target_id, arm, evaluations, scene, *, planning_settings=None,
                   progress=None, cancelled=None, destination_id=None):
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
        if destination_id is not None and evaluation.get("destination_id") != destination_id:
            raise AlgorithmError("paired IK destination differs from place target", code="planning_stale_evaluation")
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
        # Keep candidate identity/order while official ranked IK selects its goal.
        indices = [candidate["candidate_index"] for candidate in candidates]
        planner_fields = ("freq_hz", "approach_axis", "approach_offset_m", "approach_in_tool_frame",
                          "lift_axis", "lift_offset_m", "lift_in_tool_frame",
                          "trajectory_collision_clearance_m", "optimizer_collision_activation_distance_m")
        request_base = {"arm": arm, "start_joints_deg": evaluation["start_joints_deg"],
                        "other_joints_deg": evaluation["other_joints_deg"], "scene_token": scene["scene_token"],
                        "gripper_joint_positions_rad": {a: snapshot['arms'][a]['gripper_position_rad'] for a in ('A', 'B')},
                        "planning_settings": settings,
                        **{key: settings[key] for key in planner_fields}}
        planned_count = 0
        remaining_candidates = list(candidates)
        measured_start = np.asarray(snapshot["arms"][arm]["joints_rad"], dtype=float)
        goalset_limit = settings['grasp_goalset_size']
        # Contact filtering and ranking are complete. Give ranked IK full batches before retrying.
        chunks = [candidates[i:i + goalset_limit] for i in range(0, len(candidates), goalset_limit)]
        candidate_groups = {c['candidate_index']: group for group, chunk in enumerate(chunks, 1) for c in chunk}
        original_group_count = len(chunks)
        for batch_index, chunk in enumerate(chunks, 1):
            check_cancelled()
            request = {**request_base, "goal_matrices_world":
                       [rigid_matrix(candidate["T_world_tcp"]).tolist() for candidate in chunk]}
            batch_data = {**batch_sampling, "arm": arm, "planning_stage": "grasp", "batch_index": batch_index,
                          "batch_count": len(chunks), "goalset_limit": goalset_limit,
                          "request_index": batch_index,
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
            batch_failures, feasible = [], []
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
                        candidate, item, phases, snapshot, target_id, arm, scene, settings)
                except AlgorithmError as error:
                    if error.code not in {"planning_grasp_endpoint_rejected", "gripper_sweep_table_collision"}:
                        raise
                    batch_failures.append({"candidate_index": candidate["candidate_index"],
                        "score": candidate["score"], "code": error.code,
                        "stage": "grasp_endpoint_validation", "details": error.details})
                    continue
                # Score the returned samples, including the measured start and
                # phase connections. Interpolate only the selected candidate.
                positions = np.concatenate([measured_start[None, :], *[
                    np.asarray(phases[name]["positions_rad"], dtype=float)
                    for name in ("approach", "grasp", "lift")]])
                travel = float(np.abs(np.diff(positions, axis=0)).sum())
                feasible.append((travel, candidate, phases, goal_evidence))
            best = None
            for travel, candidate, phases, goal_evidence in feasible:
                check_cancelled()
                try:
                    phases = build_execution_phases(phases, settings["time_scale"])
                except (TypeError, ValueError) as error:
                    raise AlgorithmError(f"cannot prepare Hermite execution trajectory: {error}") from error
                checking = deepcopy(snapshot)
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
                            if drift > 1e-8:
                                command = {**command, "positions_rad": np.vstack((current, points)).tolist()}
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
                                          "execution_observation_coverage_insufficient"}:
                        raise
                    batch_failures.append({"candidate_index": candidate["candidate_index"],
                        "score": candidate["score"], "joint_travel_rad": travel,
                        "stage": "command_validation", "code": error.code,
                        "error": str(error), "details": error.details})
                    continue
                check_cancelled()
                best = {"candidate_index": candidate["candidate_index"], "score": candidate["score"],
                        "insertion_reference": candidate.get("insertion_reference"),
                        "insertion_m": candidate.get("insertion_m"),
                        "T_world_tcp": candidate["T_world_tcp"], "phases": phases,
                        "joint_travel_rad": travel, "command_checks": checks, **goal_evidence}
                if destination_id is not None:
                    best["place_preflight"] = {"destination_id": destination_id,
                        "scope": "deferred_until_attachment", "formal_place_requires_attachment": True}
                break
            failures.extend(batch_failures)
            planned_count += len(selected_pairs)
            attempted_indices = {row['candidate_index'] for row, _ in selected_pairs}
            remaining_candidates = [row for row in remaining_candidates if row['candidate_index'] not in attempted_indices]
            remaining_chunk = [row for row in chunk if row['candidate_index'] not in attempted_indices]
            remaining_count = len(remaining_candidates)
            completed = {**batch_data, "duration_s": time.monotonic() - started,
                         "success_count": int(best is not None),
                         "solver_success_count": int(response.get('success') is True),
                         "command_validated_candidate_count": int(best is not None),
                         "failures": batch_failures,
                         "stopped_early": best is not None and remaining_count > 0,
                         "unplanned_candidate_count": remaining_count,
                         "effective_config": response.get("effective_config")}
            batches.append(completed)
            if progress is not None:
                progress("planning_batch_complete", "cuRoboV2-Fast plan_grasp goalset 完成", completed)
            check_cancelled()
            if best is not None:
                return {**best, **sampling, "arm": arm, "scene_token": scene["scene_token"], "target_id": target_id,
                        'lift_direction': response['lift_direction'],
                        "excluded_object_ids": list(scene.get("excluded_object_ids", ())), "prior_failures": failures, "batches": batches,
                        "planned_candidate_count": planned_count,
                        "unplanned_candidate_indices": [row['candidate_index'] for row in remaining_candidates],
                        "selection": {"rule": "official_ranked_ik_goalset_selection",
                            "goalset_index": selected,
                            "goalset_candidate_count": len(chunk),
                            "scope": "bounded_ranked_goalset", "goalset_limit": goalset_limit,
                            "complete_goalset_submitted": len(chunk) == len(candidates),
                            "raw_complete_candidate_count": len(candidates),
                            "command_validated_candidate_count": 1,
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
            if batch_failures and all(determinate_grasp_failure(row) for row in batch_failures):
                if remaining_chunk:
                    chunks.insert(batch_index, remaining_chunk)
            else:
                break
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
        checks = {}
        checking = {**observation, 'arms': deepcopy(observation['arms'])}
        for name in ("approach", "place"):
            self._check_cancelled(cancelled)
            checks[name] = self.validate_execution(checking, arm, scene, name, phases[name], binding,
                                                   planning_settings=settings)
            checking["arms"][arm]["joints_rad"] = phases[name]["positions_rad"][-1]
        # Plan the third stage with an open, detached model. This is hypothetical;
        # the runtime's logical attachment remains held until execution opens it.
        from .kinematics import robot_tcp

        checking["arms"][arm].update(gripper_position_rad=0., gripper_pose_source='planned_open_for_collision_check')
        release_tcp = np.asarray(robot_tcp(checking["arms"], arm), dtype=float)
        checking["arms"][arm]["tcp"] = release_tcp.tolist()
        retreat_goal = release_tcp.copy()
        offset = np.eye(3)["xyz".index(settings["place_retreat_axis"])] * settings["place_retreat_offset_m"]
        if settings["place_retreat_in_tool_frame"]:
            offset = release_tcp[:3, :3] @ offset
        retreat_goal[:3, 3] += offset
        self._check_cancelled(cancelled)
        retreat = self.plan_retreat(checking, arm, scene, retreat_goal.tolist(), planning_settings=settings,
                                    start_state=raw['place'].get('terminal_state'))
        self._check_cancelled(cancelled)
        phases["retreat"], checks["retreat"] = retreat["command"], retreat["check"]
        return phases, checks

    def plan_retreat(self, observation, arm, scene, goal, *, planning_settings=None, start_state=None):
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        payload = self._motion_request(observation, arm, scene, goal, settings)
        payload.update(departure_axis=settings['place_retreat_axis'],
                       departure_in_tool_frame=settings['place_retreat_in_tool_frame'])
        if start_state is not None:
            payload['departure_start_state'] = deepcopy(start_state)
        response = self.request("/tools/plan_to_pose", payload)
        if response.get("scene_token") != scene["scene_token"] or response.get("attached") is not False:
            raise AlgorithmError("retreat requires a detached current scene")
        raw = self._native_phases({"retreat": response["trajectory"]}, arm)
        command = build_execution_phases(raw, settings["time_scale"])["retreat"]
        check = self.validate_execution(observation, arm, scene, "retreat", command, planning_settings=settings)
        return {"command": command, "check": check}
