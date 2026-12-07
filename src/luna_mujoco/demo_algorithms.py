"""Demo policies composed over the existing service and execution boundaries."""

import hashlib
import time
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .algorithms import AlgorithmError, Algorithms
from .cad_support_clearance import certified_pool, check_cad_pose, require_cad_pose, source_plane_scope
from .demo_grasp import prepare_graspgen_candidates, screen_grasp_poses
from .demo_placement import fixed_release_goal
from .demo_sampling import grasp_candidate_count
from .geometry import TCP_FRAMES, front_tcp_offset, rigid_matrix
from .kinematics import link_poses
from .placement import measured_object_geometry, observed_object
from .planning_settings import PlanningSettings
from .robot_errors import joint_feedback_matches
from .robot_skills.placement_selection import (
    check_goal_workspace,
)
from .scene_update import SCENE_INVALIDATION_SOURCES


@lru_cache(maxsize=8)
def registered_grasp_geometry(asset_id, mesh_key, source_sha256, mesh_sha256):
    from .cad_perception import CadCatalog

    catalog = CadCatalog.from_file()
    geometry = catalog.geometry(mesh_key)
    if any(geometry[key] != value for key, value in (
            ('asset_id', catalog.record(asset_id)['asset_id']), ('source_sha256', source_sha256), ('mesh_sha256', mesh_sha256))):
        raise ValueError('cad_grasp_geometry_binding_changed')
    # Preserve authored surface recesses for contact screening; a convex hull
    # would incorrectly fill openings between the gripping pads.
    return np.unique(geometry['vertices_m'], axis=0)



class DemoAlgorithms(Algorithms):
    def evaluate_reachability(self, snapshot, target_id, destination_id=None, *, requested_arm=None,
                              placement_request=None, planning_settings=None, scene=None, release_mode=None):
        from .transfer_reachability import evaluate_transfer_workspace

        if destination_id is None:
            raise ValueError('single_arm_transfer_requires_destination')
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        return evaluate_transfer_workspace(self.workspace_lookup, snapshot, target_id, destination_id,
            requested_arm=requested_arm, settings=settings, scene=scene, release_mode=release_mode)

    def verify_release(self, capture, binding, reference, instruction=""):
        return self.perception.verify_release(capture, binding, reference, instruction)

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

    @staticmethod
    def _grasp_pose_validation(nominal, achieved, settings):
        position = float(np.linalg.norm(achieved[:3, 3] - nominal[:3, 3]))
        rotation = float(np.arccos(np.clip((np.trace(nominal[:3, :3].T @ achieved[:3, :3]) - 1) / 2, -1, 1)))
        reasons = []
        if position > settings["ik_position_threshold_m"] + 1e-9:
            reasons.append("nominal_position_tolerance_exceeded")
        if rotation > settings["ik_rotation_threshold_rad"] + 1e-9:
            reasons.append("nominal_rotation_tolerance_exceeded")
        return {"accepted": not reasons, "reason": "accepted" if not reasons else ";".join(reasons),
                "position_error_m": position, "rotation_error_rad": rotation,
                "position_threshold_m": settings["ik_position_threshold_m"],
                "rotation_threshold_rad": settings["ik_rotation_threshold_rad"],
                "reference": "prepared_tianji_front_tcp_after_insertion"}


    def _grasp_plan_evidence(self, candidate, item, phases, snapshot, target_id, arm, scene, settings):
        endpoint = item.get("grasp_endpoint_fk")
        side = "L" if arm == "A" else "R"
        achieved = self._bound_tool_fk(endpoint, phases["grasp"]["positions_rad"][-1],
            [f"Joint{i}_{side}" for i in range(1, 8)], arm, scene)
        validation = self._grasp_pose_validation(rigid_matrix(candidate["nominal_T_world_tcp"]),
            achieved, settings)
        if not validation["accepted"]:
            raise AlgorithmError("planned grasp endpoint violates the original nominal goal bounds",
                                 code="planning_grasp_endpoint_rejected", details=validation)
        scope = self.table_sweep_scope(scene, snapshot, settings)
        if 'cad_fingertip_check' in candidate:
            bound = source_plane_scope(scene, snapshot, target_id, scope)
            closure = {'planned_cad_fingertip_clearance': require_cad_pose(candidate, achieved, bound),
                       'cad_fingertip_check': deepcopy(candidate['cad_fingertip_check']), 'cad_support_scope': bound}
        else:
            closure = {'planned_closure_table_sweep': self.require_gripper_table_clearance(scope, arm, achieved.tolist())}
        return {key: deepcopy(candidate[key]) for key in (
            "nominal_T_world_tcp", "source_ik_fk", "fk_goal_validation", "ik",
            "source_batch", "source_index") if key in candidate} | {
                "grasp_endpoint_fk": deepcopy(endpoint), "final_grasp_validation": validation,
                **closure}

    @staticmethod
    def _completed_object_geometry(snapshot, target):
        """Use registered CAD surface vertices or the original unknown surface."""
        cad = target.get('cad')
        if cad is not None:
            if (cad.get('instance_id') != target['id'] or any(cad.get(key) != snapshot.get(key)
                    for key in ('observation_id', 'generation'))):
                raise ValueError('cad_pose_binding_stale')
            if cad.get('pose_validation', {}).get('accepted') is not True:
                raise ValueError('cad_pose_not_validated')
            vertices = registered_grasp_geometry(cad['asset_id'], cad['mesh_key'],
                cad['source_sha256'], cad['mesh_sha256'])
            transform = rigid_matrix(cad['T_world_object'])
            return vertices @ transform[:3, :3].T + transform[:3, 3]
        return measured_object_geometry(target)

    def generate_grasps(self, snapshot, target_id, *, planning_settings=None, sampling_round=1, progress=None, cancelled=None):
        self._check_cancelled(cancelled)
        candidate_count = grasp_candidate_count(sampling_round)
        settings = PlanningSettings.model_validate(planning_settings or {})
        target = observed_object(snapshot, target_id)
        result = super().generate_grasps(
            snapshot, target_id, candidate_count=candidate_count,
            progress=progress, cancelled=cancelled)
        result["sampling_round"] = sampling_round
        offline = result.get('source') == 'cad_offline_library'
        if offline:
            candidate_count = result['requested_candidate_count']
        input_source = result.get('graspgen_input_source', result.get('source'))
        result["raw_candidate_count"] = sum(batch["candidate_count"] for batch in result["batches"])
        graspgen_request = result.pop("graspgen_input", None)
        if graspgen_request is not None:
            digest = hashlib.sha256()
            for key in ("scene_points_camera_m", "object_points_camera_m"):
                values = graspgen_request[key]
                digest.update(str((key, values.shape, values.dtype)).encode())
                digest.update(values.tobytes())
            digest.update(graspgen_request["gripper_config_id"].encode())
            result["sampling_input_digest"] = digest.hexdigest()
            # Identity and frame origin retain the measured cloud separately.
            # The inference digest/count describe the exact submitted array.
            result["measured_cloud_reference"] = self._cloud_reference(target)
            input_points = graspgen_request["object_points_camera_m"]
            result["cloud"] = {
                "id": hashlib.sha256(input_points.tobytes()).hexdigest(),
                "frame": f"cloud:{target_id}", "hash_frame": f"cloud:{target_id}",
                "point_count": len(input_points),
                "source": input_source,
                "measured_point_count": len(input_points),
                "camera_id": result["camera_id"],
                "synthetic_point_count": 0}
        all_generated = result.pop('all_generated_candidates', result['candidates'])
        if offline:
            # CAD poses are already located at the calibrated finger-front TCP.
            candidates = result['candidates']
            evidence = {'input_count': len(all_generated), 'prepared_count': len(candidates),
                        'candidate_order': 'cad_library_order', 'rejected_candidates': [],
                        'operation_order': ['expand_local_z_roll_variants', 'register_cad_front_tcp']}
        else:
            candidates, evidence = prepare_graspgen_candidates(
                all_generated, planning_settings=settings,
                target_surface=target['points_world_m'], uncertainty_m=target['uncertainty_m'])
            if not candidates:
                raise AlgorithmError('No candidate fits the measured target at the Tianji finger pads',
                                     code='no_tianji_contact_candidate', details=evidence)
        replay = {"stage": "generated_front_poses", "target_id": target_id, "sampling_round": sampling_round,
            "all_generated_candidates": all_generated, "prepare_all_generated": not offline,
            "requested_candidate_count": candidate_count, "raw_candidate_count": result["raw_candidate_count"],
            "measured_points_world_m": np.asarray(target["points_world_m"]).copy(),
            "T_world_cloud": result.get("T_world_cloud"),
            "observation_id": snapshot.get("observation_id"),
            "graspgen_request": graspgen_request, "graspgen_input_source": input_source,
            "cad_library": ({key: deepcopy(result[key]) for key in
                ('library_id', 'library_sha256', 'asset_id', 'source_sha256', 'T_world_source')}
                if offline else None),
            "measurement_camera_selection": deepcopy(target.get("measurement_camera_selection")),
            "graspgen_input_cloud": deepcopy(result.get("cloud")),
            "measured_cloud_reference": deepcopy(result.get("measured_cloud_reference")),
            "candidate_preparation": evidence}
        return {**result, 'target_id': target_id, 'candidates': candidates, 'candidate_count': len(candidates),
                'candidate_preparation': evidence, 'candidate_replay': replay}

    def filter_grasp_poses(self, generated, arm, planning_settings, *, table_scope):
        if generated.get('tcp_frame') != 'gripper_front' or generated.get('arm') is not None:
            raise ValueError('grasp_pose_filter_requires_common_front_tcp')
        candidates, evidence = screen_grasp_poses(generated['candidates'], arm, planning_settings)
        if not candidates:
            raise AlgorithmError('No grasp satisfies the selected arm TCP limits',
                                 code='no_grasp_within_tcp_axis_limits', details=evidence)
        retained = []
        if certified_pool(generated):
            bound = table_scope['cad_support']
            covered = [True] * len(candidates)
            checks = []
            for candidate in candidates:
                check = check_cad_pose(candidate['cad_fingertip_check'], candidate['T_world_tcp'],
                                       candidate['T_world_tcp'], bound)
                checks.append({'index': candidate['index'], **check})
                if check['accepted']:
                    retained.append({**candidate, 'cad_support_scope': bound})
                else:
                    evidence['rejected_candidates'].append({'index': candidate['index'],
                        'reason': 'cad_fingertip_support_clearance', **check})
            evidence['cad_fingertip_clearances'] = {'support': bound, 'candidates': checks}
        else:
            sweep = self.gripper_table_clearances(table_scope, arm, [c['T_world_tcp'] for c in candidates])
            covered = sweep.get('support_covered', [True] * len(candidates))
            for candidate, gap, measured in zip(candidates, sweep['minimum_clearances_m'], covered):
                if not measured:
                    evidence['rejected_candidates'].append({'index': candidate['index'],
                        'reason': 'gripper_sweep_support_unobserved'})
                elif gap <= sweep['required_clearance_m']:
                    evidence['rejected_candidates'].append({'index': candidate['index'],
                        'reason': 'gripper_sweep_table_collision', 'minimum_clearance_m': gap})
                else:
                    retained.append(candidate)
            evidence['closure_table_sweep'] = {**sweep, 'candidate_indices': [c['index'] for c in candidates]}
        evidence.update(accepted_count=len(retained), rejected_count=len(evidence['rejected_candidates']))
        candidates = retained
        if not candidates:
            raise AlgorithmError('All grasp candidates cross the table clearance during closure',
                                 code='no_grasp_with_table_clearance' if all(covered) else 'gripper_sweep_support_unobserved',
                                 details=evidence)
        replay = {**generated['candidate_replay'], 'stage': 'before_ik', 'arm': arm,
                  'pose_filter': evidence, 'candidates_before_ik': candidates,
                  'goalset_candidate_indices': [candidate['index'] for candidate in candidates]}
        return {**generated, 'arm': arm, 'tcp_frame': TCP_FRAMES[arm], 'candidates': candidates,
                'candidate_count': len(candidates), 'pose_filter': evidence, 'candidate_replay': replay}

    def measure_local_object(self, capture, work_area, appearance):
        from .local_object_obstacle import measure_object_obstacle

        cameras = ['3'] if appearance == 'unpacked' else ['3', '2', '1']
        attempts = []
        for camera_id in cameras:
            try:
                measured = measure_object_obstacle(capture, self.perception.detector, work_area,
                                                    appearance, camera_id=camera_id)
                return measured
            except ValueError as error:
                if str(error) != 'local_object_depth_missing':
                    raise
                attempts.append(getattr(error, 'details', {'camera_id': camera_id}))
                if camera_id == cameras[-1]:
                    error.details = {'camera_attempts': attempts}
                    raise

    def measured_object_workspace(self, measurement, arm):
        points = np.asarray(measurement['points_world_m'], float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all():
            raise ValueError('local_object_depth_missing')
        center = ((points.min(axis=0) + points.max(axis=0)) / 2).tolist()
        result = self.workspace_lookup(arm, [center])[0]
        return {**result, 'arm': arm, 'observation_id': measurement['observation_id'],
            'source': 'current_rgbd_object_center_and_offline_workspace',
            'scope': 'position_workspace_only_grasp_pose_and_path_not_yet_planned'}

    def invalidate_scene_entity(self, scene, target_id, action_id, source="base_vla"):
        """Record geometry changed by an action; never invent replacement occupancy."""
        if (not isinstance(target_id, str) or not target_id
                or not isinstance(action_id, str) or not action_id
                or source not in SCENE_INVALIDATION_SOURCES):
            raise ValueError("invalid scene invalidation provenance")
        result = self.request("/perception/update", {
            "scene_token": scene["scene_token"], "generation": scene["generation"],
            "target_id": target_id, "operation": "invalidate", "exclusion_state": "released",
            "action_id": action_id, "source": source})
        if not isinstance(result.get("scene_token"), str) or not result["scene_token"]:
            raise AlgorithmError("scene invalidation did not return a scene token")
        return {**scene, **result}

    def plan_dual_vla_motion(self, observation, scene, goals, *, planning_settings=None, cancelled=None):
        """Use the dual joint planner and validate its already interpolated command."""
        self._check_cancelled(cancelled)
        self._binding(observation, scene["target_id"], scene)
        if scene.get("exclusion_state") != "observation" and not scene.get("return_after_place"):
            raise AlgorithmError("VLA motion requires a retained target-inclusive scene")
        if not isinstance(goals, dict) or set(goals) != {"A", "B"}:
            raise ValueError("VLA motion requires both seven-joint goals in degrees")
        goals = {arm: np.asarray(goals[arm], dtype=float) for arm in ("A", "B")}
        if any(q.shape != (7,) or not np.isfinite(q).all() for q in goals.values()):
            raise ValueError("VLA goals must contain seven finite angles per arm")
        goals = {arm: q.tolist() for arm, q in goals.items()}
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        result = self.request("/tools/plan_dual_observation", {
            "scene_token": scene["scene_token"], "planning_settings": settings,
            "return_after_place": bool(scene.get("return_after_place")),
            "start_joints_deg": {a: np.rad2deg(observation["arms"][a]["joints_rad"]).tolist() for a in ("A", "B")},
            "goal_joints_deg": goals,
            "gripper_joint_positions_rad": {a: observation["arms"][a]["gripper_position_rad"] for a in ("A", "B")}})
        self._check_cancelled(cancelled)
        if result.get("scene_token") != scene["scene_token"] or result.get("attached") is not False:
            raise AlgorithmError("dual VLA plan returned stale or attached geometry")
        try:
            paths = {a: np.deg2rad(result["trajectories"][a]) for a in ("A", "B")}
            dt = float(result["sample_dt_s"])
            if (not np.isfinite(dt) or dt <= 0 or paths["A"].shape != paths["B"].shape
                    or any(q.ndim != 2 or q.shape[1] != 7 or len(q) < 2 or not np.isfinite(q).all()
                           for q in paths.values())):
                raise ValueError("invalid paired trajectories")
        except (KeyError, TypeError, ValueError) as error:
            raise AlgorithmError("dual VLA plan returned invalid trajectories") from error
        if any(not joint_feedback_matches(paths[a][-1], np.deg2rad(goals[a])) for a in ("A", "B")):
            raise AlgorithmError("VLA trajectory does not reach the requested joint posture")
        paths = {a: q.tolist() for a, q in paths.items()}
        check = self.validate_dual_observation(observation, scene, paths, planning_settings=settings)
        self._check_cancelled(cancelled)
        return {"paths": paths, "dt": dt, "scene_token": scene["scene_token"], "command_check": check,
                "goal_joints_deg": goals, "planning_settings": settings}

    @staticmethod
    def gripper_release_spheres(observation, arm):
        """Current closed and fully open gripper endpoint spheres, in front frame."""
        from .carrying import configure_gripper_feedback

        root = Path(__file__).resolve().parents[2]
        urdf_path = root / "assets/marvin_urdf/marvin_with_grippers.urdf"
        config = yaml.safe_load((root / "resources/robot/marvin_gui_dual.yml").read_text(encoding="utf-8"))
        feedback = {name: float(value["gripper_position_rad"]) for name, value in observation["arms"].items()}
        config = configure_gripper_feedback(config, feedback, urdf_path)
        kin = config["robot_cfg"]["kinematics"]
        prefix = "gripL_" if arm == "A" else "gripR_"
        tool = "TCP_Link_L" if arm == "A" else "TCP_Link_R"
        driver = prefix + "finger_joint"
        closed = kin["lock_joints"][driver]
        angles = (closed, 0.)
        spheres = []
        for angle in angles:
            arms = deepcopy(observation['arms'])
            arms[arm]['gripper_position_rad'] = float(angle)
            selected = [link for link in kin['collision_link_names'] if link.startswith(prefix) or link == tool]
            poses = link_poses(arms, list(dict.fromkeys([tool, *selected])))
            tool_rotation = poses[tool][:3, :3]
            for link in selected:
                rotation = poses[link][:3, :3]
                buffer = kin['collision_sphere_buffer']
                if isinstance(buffer, dict):
                    buffer = buffer.get(link, 0.)
                for sphere in kin['collision_spheres'][link]:
                    center_world = poses[link][:3, 3] + rotation @ np.asarray(sphere['center'])
                    center_tool = tool_rotation.T @ (center_world - poses[tool][:3, 3]) - front_tcp_offset(arm)
                    radius = float(sphere['radius']) + buffer
                    spheres.append([*center_tool.tolist(), radius])
        return spheres


    def prepare_fixed_placement(self, observation, target_id, arm, scene, holding, destination_id, *,
                          placement_request, placement_zone, planning_settings=None, progress=None, cancelled=None):
        from .robot_skills.placement_resolution import digest, placement_input_digest, resolution_input

        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        if placement_zone['destination_id'] != destination_id:
            raise ValueError('placement_destination_changed')
        resolved = self._resolve_place_goal(observation, target_id, arm, scene, holding, destination_id,
            planning_settings=settings, placement_request=placement_request, progress=progress, cancelled=cancelled)
        inputs = resolution_input(observation, target_id, arm, scene, holding, destination_id, placement_request, settings)
        candidate = {'candidate_id': 'placement-0', 'request': deepcopy(placement_request), **resolved}
        candidates = [candidate]
        result = {'status': 'success', 'candidates': candidates, 'candidate_failures': [],
            'selection_evidence': {'source': 'operator_configured_tcp_point', 'candidate_count': len(candidates),
                'xy_search_performed': False, 'height_search_performed': False},
            'semantic_selection': {'status': 'success', 'scope': 'configured_xy',
                                   'candidate_ids': [c['candidate_id'] for c in candidates]},
            'placement_zone': deepcopy(placement_zone), 'trajectory_checked': False,
            'robot_feedback': deepcopy(inputs['robot_feedback']),
            'robot_feedback_time': observation.get('feedback_time'), 'input_digest_version': 2,
            'input_digest': placement_input_digest(inputs, 2)}
        result['resolution_id'] = digest(result)
        return result

    def _plan_resolved_placement(self, observation, target_id, arm, scene, holding, destination_id, *,
                                planning_settings, placement_request, resolution, progress, cancelled):
        from .robot_skills.placement_resolution import (
            RETRYABLE_PLACEMENT_ERRORS,
            resolution_input,
            validate_resolution,
        )

        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        # Cached endpoint evidence is historical when servo feedback changes.
        # Only fixed poses and immutable scene/holding/semantic bindings survive;
        # each candidate still needs a new current-feedback path and all phase checks.
        feedback_check = validate_resolution(resolution, resolution_input(observation, target_id, arm, scene, holding,
            destination_id, placement_request, settings), require_same_feedback=False)
        if resolution['placement_zone'].get('semantic_scope'):
            selection = resolution.get('semantic_selection', {})
            accepted = set(selection.get('candidate_ids', []))
            if selection.get('status') != 'success' or any(
                    candidate['candidate_id'] not in accepted for candidate in resolution['candidates']):
                raise ValueError('placement_semantic_selection_required')
        failures = []
        for index, candidate in enumerate(resolution['candidates']):
            self._check_cancelled(cancelled)
            try:
                result = self._plan_place_at_reference(observation, target_id, arm, scene, holding, destination_id,
                    placement_request=candidate['request'], planning_settings=settings,
                    progress=progress, cancelled=cancelled, resolved=candidate)
            except AlgorithmError as error:
                if error.code not in RETRYABLE_PLACEMENT_ERRORS:
                    raise
                failures.append({'candidate_id': candidate['candidate_id'], 'code': error.code, 'details': error.details})
                continue
            feedback_check.update(authorization='current_mode_specific_trajectory_checks',
                reference_endpoint_proof_current=bool(feedback_check['consistent']))
            result.update(placement_request=deepcopy(placement_request),
                resolution_feedback_check=feedback_check,
                placement_zone=deepcopy(resolution['placement_zone']), resolution_id=resolution['resolution_id'],
                candidate_count=len(resolution['candidates']), attempted_candidate_count=index + 1,
                candidate_failures=failures)
            result['selection_evidence'].update(candidate_id=candidate['candidate_id'],
                candidate_index=index, rule='bound_placement_candidates_then_validated_path',
                candidate_count=len(resolution['candidates']), resolution=deepcopy(resolution['selection_evidence']))
            if 'semantic_selection' in resolution:
                result['selection_evidence']['semantic_selection'] = deepcopy(resolution['semantic_selection'])
            return result
        raise AlgorithmError('No resolved placement candidate produced a checked path for its bound release mode',
            code='place_no_valid_candidate', details={'candidate_failures': failures,
                'resolution_id': resolution['resolution_id'], 'whole_destination_infeasible': False})

    def plan_place(self, observation, target_id, arm, scene, holding, destination_id, *,
                   planning_settings=None, placement_request=None, progress=None, cancelled=None,
                   placement_resolution=None):
        if placement_resolution is not None:
            return self._plan_resolved_placement(observation, target_id, arm, scene, holding, destination_id,
                planning_settings=planning_settings, placement_request=placement_request,
                resolution=placement_resolution, progress=progress, cancelled=cancelled)
        raise AlgorithmError('fixed placement must be bound before plan_place',
                             code='placement_resolution_required')

    def _resolve_place_goal(self, observation, target_id, arm, scene, holding, destination_id, *,
                            planning_settings=None, placement_request=None, progress=None, cancelled=None):
        self._check_cancelled(cancelled)
        self._binding(observation, target_id, scene)
        if not holding.get('verified') or not holding.get('attached'):
            raise AlgorithmError('place requires verified attachment', code='place_requires_attachment')
        if holding['arm'] != arm or holding['instance_id'] != target_id:
            raise AlgorithmError('held object mismatch', code='place_holding_mismatch')
        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        destination = observed_object(observation, destination_id)
        request = deepcopy(placement_request)
        prepared = holding.get('attachment_evidence', {})
        if 'attachment_spheres_tool_m' not in prepared:
            prepared = self.prepare_carrying(observation, arm, scene, holding, planning_settings=settings)
        if prepared.get('scene_token', scene['scene_token']) != scene['scene_token']:
            raise AlgorithmError('attachment belongs to another scene', code='planning_stale_scene')
        release_margin = settings['place_bottom_clearance_m']
        if request['release_mode'] == 'container_release':
            from .container_release import container_release_reference

            rim = container_release_reference(destination, scene, observation, settings)
            request.update(release_surface_z_m=rim['rim_z_m'], rim_provenance=rim['rim_provenance'],
                           scene_token=scene['scene_token'])
            release_margin = rim['release_margin_m']
        goal = fixed_release_goal(destination, holding, request, prepared['attachment_spheres_tool_m'],
            self.gripper_release_spheres(observation, arm), clearance_m=settings['trajectory_collision_clearance_m'],
            observation_id=observation['observation_id'], release_margin_m=release_margin,
            container_pitch_deg=settings['container_release_pitch_deg'])
        goal['release_reference']['goal_workspace'] = check_goal_workspace(self.workspace_lookup, arm,
            np.asarray(goal['T_world_tcp'])[:3, 3].tolist())
        binding = self._held_binding(observation, target_id, arm, scene, holding)
        payload = self._motion_request(observation, arm, scene, goal['T_world_tcp'], settings)
        payload.update(carrying_binding=binding, approach_axis=settings['place_approach_axis'],
            approach_offset_m=settings['place_approach_offset_m'], approach_in_tool_frame=settings['place_approach_in_tool_frame'],
            lift_axis=settings['place_retreat_axis'], lift_offset_m=settings['place_retreat_offset_m'],
            lift_in_tool_frame=settings['place_retreat_in_tool_frame'],
            trajectory_collision_clearance_m=settings['trajectory_collision_clearance_m'],
            optimizer_collision_activation_distance_m=settings['optimizer_collision_activation_distance_m'])
        return {'goal': goal, 'payload': payload, 'binding': binding, 'settings': settings}


    def _plan_place_at_reference(self, observation, target_id, arm, scene, holding, destination_id, *,
                    planning_settings=None, placement_request=None, progress=None, cancelled=None, resolved=None):
        self._check_cancelled(cancelled)
        self._binding(observation, target_id, scene)
        resolved = (self._resolve_place_goal(observation, target_id, arm, scene, holding, destination_id,
            planning_settings=planning_settings, placement_request=placement_request,
            progress=progress, cancelled=cancelled) if resolved is None else deepcopy(resolved))
        goal, payload, binding, settings = (resolved[key] for key in ('goal', 'payload', 'binding', 'settings'))
        if placement_request['release_mode'] != goal['release_reference']['release_mode']:
            raise ValueError('placement_release_mode_changed')
        gripper = observation['arms'][arm]
        opening = self.check_release_opening(scene, observation, settings, holding, goal, arm, goal['T_world_tcp'],
                                             (gripper['gripper_position_rad'], gripper['gripper_limits_rad'][0]))
        # The pose stays frozen; trajectory planning starts from current joint feedback.
        payload.update(self._motion_request(observation, arm, scene, goal['T_world_tcp'], settings))
        if progress:
            progress("planning_start", "cuRoboV2-Fast 固定单目标放置开始", {"arm": arm, "candidate_count": 1,
                     "release_reference": goal["release_reference"]})
        self._check_cancelled(cancelled)
        started = time.monotonic()
        try:
            response = self.request('/tools/plan_place', payload)
        except AlgorithmError:
            self._check_cancelled(cancelled)
            raise
        self._check_cancelled(cancelled)
        if response.get("scene_token") != scene["scene_token"]:
            raise AlgorithmError("place plan returned a stale scene token", code="planning_stale_scene")
        if response.get("collision_evidence", {}).get("optimizer_attachment") is not True:
            raise AlgorithmError("place plan did not optimize the carried object", code="attachment_not_applied")
        if not isinstance(response.get('phases'), dict) or set(response['phases']) != {'approach', 'place'}:
            raise AlgorithmError('place plan has incomplete phases', code='algorithm_invalid_response')
        raw = self._native_phases(response['phases'], arm)
        phases, checks = self._complete_place_candidate(
            observation, arm, scene, binding, raw, settings, cancelled=cancelled)
        checks['planned_opening_table_sweep'] = opening
        selection = {"candidate_index": 0, "rule": "fixed_release_point_with_bound_rotation",
                     "retreat_checked": True, "release_mode": goal["release_reference"]["release_mode"], "orientation_policy": goal["release_reference"]["orientation_policy"], "candidate_count": 1}
        if progress:
            progress("planning_complete", "cuRoboV2-Fast 放置模式对应轨迹校验完成",
                     {**selection, "duration_s": time.monotonic() - started})
        return {"arm": arm, "target_id": target_id, "destination_id": destination_id,
            "observation_id": observation["observation_id"], "generation": observation["generation"],
            "scene_token": scene["scene_token"], "phases": phases, "goal": goal,
            "carrying_binding": binding, "collision_evidence": response["collision_evidence"],
            "holding_reference": deepcopy(holding["points_tool_m"]), "command_checks": checks,
            "retreat_requires_replan": False, "planning_settings": settings,
            "time_scale": settings["time_scale"], "candidate_count": 1, "candidate_failures": [],
            "selection_evidence": selection, "placement_request": deepcopy(placement_request)}
