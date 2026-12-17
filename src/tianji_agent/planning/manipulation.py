"""Grasp and release planning through the configured algorithm services."""
from ..paths import PROJECT_ROOT

import hashlib
import time
from copy import deepcopy
from functools import lru_cache

import numpy as np
import yaml

from .services import AlgorithmError, Algorithms
from .grasp.poses import (
    cad_contact, measured_finger_obstacles, open_finger_contact, open_finger_geometry, MEASUREMENT_RESERVE_M,
    prepare_graspgen_candidates, screen_pad_opening,
)
from ..task_graph.evidence_versions import digest
from .grasp.sampling import grasp_candidate_count
from ..robot.frames import TCP_FRAMES, front_tcp_offset, rigid_matrix, tcp_position_evidence
from ..robot.kinematics import link_poses
from .place.surfaces import measured_object_geometry
from ..perception.geometry.observation_geometry import observed_object
from .settings import PlanningSettings
from .tcp_orientation import screen_tcp_poses, tcp_axis_check, tcp_pose_limits
from ..robot.errors import joint_feedback_matches
from ..robot_skills.placement_selection import (
    check_goal_workspace,
)
from ..scene.update import SCENE_INVALIDATION_SOURCES


@lru_cache(maxsize=2)
def _collision_config(path, mtime_ns):
    # configure_gripper_feedback copies this model before applying measured joint angles.
    with path.open(encoding='utf-8') as source:
        return yaml.load(source, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))


def _tool_spheres(kin, arms, arm, links):
    """Express this hand's mounted collision geometry in its finger-front frame."""
    tool = 'TCP_Link_L' if arm == 'A' else 'TCP_Link_R'
    poses = link_poses(arms, list(dict.fromkeys([tool, *links])))
    buffer = kin['collision_sphere_buffer']
    for link in links:
        padding = buffer.get(link, 0.) if isinstance(buffer, dict) else buffer
        for sphere in kin['collision_spheres'][link]:
            world = poses[link][:3, 3] + poses[link][:3, :3] @ np.asarray(sphere['center'])
            center = poses[tool][:3, :3].T @ (world - poses[tool][:3, 3]) - front_tcp_offset(arm)
            yield [*center.tolist(), float(sphere['radius']) + padding]


@lru_cache(maxsize=8)
def _registered_grasp_mesh(asset_id, mesh_key, source_sha256, mesh_sha256):
    import trimesh
    from ..cad.catalog import CadCatalog

    catalog = CadCatalog.from_file()
    geometry = catalog.geometry(mesh_key)
    if any(geometry[key] != value for key, value in (
            ('asset_id', catalog.record(asset_id)['asset_id']), ('source_sha256', source_sha256), ('mesh_sha256', mesh_sha256))):
        raise ValueError('cad_grasp_geometry_binding_changed')
    # Preserve authored surface recesses for contact screening; a convex hull
    # would incorrectly fill openings between the gripping pads.
    return trimesh.Trimesh(vertices=geometry['vertices_m'], faces=geometry['faces'], process=False)


def _contact_for_cad(snapshot, target_id, candidate, tcp):
    target = observed_object(snapshot, target_id)
    cad = target['cad']
    mesh = _registered_grasp_mesh(cad['asset_id'], cad['mesh_key'], cad['source_sha256'], cad['mesh_sha256'])
    return cad_contact(mesh, target, candidate, tcp, snapshot)


class ManipulationPlanner(Algorithms):
    def health(self):
        status = super().health()
        if status['curobov2fast'].get('ready'):
            try:
                for arm in ('A', 'B'):
                    open_finger_geometry(arm)
                status['open_grasp_geometry'] = {'ready': True}
            except (OSError, RuntimeError, ValueError) as error:
                status['open_grasp_geometry'] = {'ready': False, 'error': str(error)}
        return status

    def evaluate_reachability(self, snapshot, target_id, destination_id=None, *, requested_arm=None,
                              planning_settings=None):
        from .transfer_reachability import evaluate_transfer_workspace

        if destination_id is None:
            raise ValueError('single_arm_transfer_requires_destination')
        return evaluate_transfer_workspace(self.workspace_lookup, snapshot, target_id, destination_id,
            requested_arm=requested_arm)

    def verify_release(self, capture, binding, reference, instruction=""):
        return self.perception.verify_release(capture, binding, reference, instruction)

    @staticmethod
    def _grasp_pose_validation(nominal, achieved, settings):
        position = tcp_position_evidence(achieved, nominal)
        rotation = float(np.arccos(np.clip((np.trace(nominal[:3, :3].T @ achieved[:3, :3]) - 1) / 2, -1, 1)))
        reasons = []
        if not position["position_within_tolerance"]:
            reasons.append("nominal_position_tolerance_exceeded")
        if rotation > settings["ik_rotation_threshold_rad"] + 1e-9:
            reasons.append("nominal_rotation_tolerance_exceeded")
        return {"accepted": not reasons, "reason": "accepted" if not reasons else ";".join(reasons),
                **position, "rotation_error_rad": rotation,
                "rotation_threshold_rad": settings["ik_rotation_threshold_rad"],
                "reference": "prepared_tianji_front_tcp_after_insertion"}


    def _grasp_plan_evidence(self, candidate, item, phases, snapshot, target_id, arm, scene, settings, obstacles):
        endpoint = item.get("grasp_endpoint_fk")
        side = "L" if arm == "A" else "R"
        achieved = self._bound_tool_fk(endpoint, phases["grasp"]["positions_rad"][-1],
            [f"Joint{i}_{side}" for i in range(1, 8)], arm, scene)
        validation = self._grasp_pose_validation(rigid_matrix(candidate["nominal_T_world_tcp"]),
            achieved, settings)
        axis_check = tcp_axis_check(achieved, arm, tcp_pose_limits(PlanningSettings.model_validate(settings)))
        validation.update(axis_check)
        if axis_check['exceeded']:
            validation.update(accepted=False, reason='grasp_tcp_axis_limit')
        if validation['accepted']:
            contact = open_finger_contact(achieved, arm, obstacles)
            if contact:
                validation.update(accepted=False, reason='non_target_at_open_finger', finger_contact=contact)
        if validation['accepted'] and candidate.get('cad_fingertip_check'):
            contact = _contact_for_cad(snapshot, target_id, candidate, achieved)
            validation['cad_contact'] = contact
            if contact['reason'] == 'gripper_sweep_table_collision':
                raise AlgorithmError('CAD finger sweep clearance insufficient', code=contact['reason'],
                    details={'minimum_clearances_m': [contact['sweep_clearance_m']],
                             'required_clearance_m': MEASUREMENT_RESERVE_M, 'scene_token': scene['scene_token']})
            if not contact['accepted']:
                validation.update(accepted=False, reason=contact['reason'])
        if not validation["accepted"]:
            raise AlgorithmError("planned grasp endpoint failed geometry or pose validation",
                                 code="planning_grasp_endpoint_rejected", details=validation)
        return {key: deepcopy(candidate[key]) for key in (
            "nominal_T_world_tcp", "source_ik_fk", "fk_goal_validation", "ik",
            "source_batch", "source_index", "graspgen_index", "roll_variant_deg") if key in candidate} | {
                "grasp_endpoint_fk": deepcopy(endpoint), "final_grasp_validation": validation}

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
            mesh = _registered_grasp_mesh(cad['asset_id'], cad['mesh_key'], cad['source_sha256'], cad['mesh_sha256'])
            vertices = np.unique(mesh.vertices, axis=0)
            transform = rigid_matrix(cad['T_world_object'])
            return vertices @ transform[:3, :3].T + transform[:3, 3]
        return measured_object_geometry(target)

    def generate_grasps(self, snapshot, target_id, *, planning_settings=None, sampling_round=1, destination_id=None, progress=None, cancelled=None):
        self._check_cancelled(cancelled)
        # Archived calls may include destination_id. Grasp generation uses the target alone.
        candidate_count = grasp_candidate_count(sampling_round)
        settings = PlanningSettings.model_validate(planning_settings or {})
        target = observed_object(snapshot, target_id)
        result = super().generate_grasps(snapshot, target_id, candidate_count=candidate_count,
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

    def filter_grasp_poses(self, generated, arm, planning_settings, *, observation=None):
        if generated.get('tcp_frame') != 'gripper_front' or generated.get('arm') is not None:
            raise ValueError('grasp_pose_filter_requires_common_front_tcp')
        candidates, evidence = screen_tcp_poses(generated['candidates'], arm, planning_settings, operation='grasp')
        if not candidates:
            raise AlgorithmError('No grasp satisfies the selected arm TCP limits',
                                 code='no_grasp_within_tcp_axis_limits', details=evidence)
        if observation is not None and any(
                observation.get(k) != generated.get(k) for k in ('observation_id', 'generation')):
            raise AlgorithmError('grasp obstacle measurements changed', code='planning_stale_evaluation')
        evidence['axis_accepted_count'] = len(candidates)
        if generated.get('source') == 'cad_offline_library':
            clear = []
            for candidate in candidates:
                pose = rigid_matrix(candidate['T_world_tcp'])
                contact = _contact_for_cad(observation, generated['target_id'], candidate, pose)
                if contact['accepted']:
                    clear.append({**candidate, 'rag_contact': contact})
                else:
                    evidence['rejected_candidates'].append({'index': candidate['index'], **contact})
            candidates = clear
        else:
            candidates, rejected = screen_pad_opening(
                candidates, generated['candidate_replay']['measured_points_world_m'],
                generated['candidate_preparation']['measurement_uncertainty_m'])
            evidence['rejected_candidates'].extend(rejected)
        evidence.update(pad_accepted_count=len(candidates), accepted_count=len(candidates),
                        rejected_count=len(evidence['rejected_candidates']))
        if not candidates:
            raise AlgorithmError('No candidate fits the measured target at the Tianji finger pads',
                                 code='no_tianji_contact_candidate', details=evidence)
        if observation is not None:
            poses = [candidate['T_world_tcp'] for candidate in candidates]
            obstacles = measured_finger_obstacles(observation, generated['target_id'], arm, poses)
            clear = []
            for candidate in candidates:
                contact = open_finger_contact(rigid_matrix(candidate['T_world_tcp']), arm, obstacles)
                if contact:
                    evidence['rejected_candidates'].append({'index': candidate['index'],
                        'reason': 'non_target_at_open_finger', 'finger_contact': contact})
                else:
                    clear.append(candidate)
            candidates = clear
            evidence.update(accepted_count=len(clear), rejected_count=len(evidence['rejected_candidates']))
            if not clear:
                raise AlgorithmError('Every open grasp endpoint intersects another measured surface',
                                     code='no_clear_open_grasp_endpoint', details=evidence)
        replay = {**generated['candidate_replay'], 'stage': 'before_ik', 'arm': arm,
                  'pose_filter': evidence, 'candidates_before_ik': candidates,
                  'goalset_candidate_indices': [candidate['index'] for candidate in candidates]}
        return {**generated, 'arm': arm, 'tcp_frame': TCP_FRAMES[arm], 'candidates': candidates,
                'candidate_count': len(candidates), 'pose_filter': evidence, 'candidate_replay': replay}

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
        """Fully open release geometry in the front frame. The opening sweep is checked separately."""
        from .carrying import configure_gripper_feedback

        root = PROJECT_ROOT
        urdf_path = root / "assets/marvin_urdf/marvin_with_grippers.urdf"
        path = root / 'config/robot/collision.yml'
        config = _collision_config(path, path.stat().st_mtime_ns)
        feedback = {name: float(value["gripper_position_rad"]) for name, value in observation["arms"].items()}
        feedback[arm] = 0.
        config = configure_gripper_feedback(config, feedback, urdf_path)
        kin = config["robot_cfg"]["kinematics"]
        prefix = "gripL_" if arm == "A" else "gripR_"
        links = [name for name in kin['collision_link_names'] if name.startswith(prefix)]
        arms = deepcopy(observation['arms'])
        arms[arm]['gripper_position_rad'] = 0.
        tool = "TCP_Link_L" if arm == "A" else "TCP_Link_R"
        return list(_tool_spheres(kin, arms, arm, [tool, *links]))

    def prepare_placement(self, observation, target_id, arm, scene, holding, destination_id, *,
                          placement_request, placement_zone, planning_settings=None, progress=None, cancelled=None):
        from .place.resolution import placement_input_digest, resolution_input

        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        if placement_zone['destination_id'] != destination_id:
            raise ValueError('placement_destination_changed')
        candidates, failures = self._resolve_place_goals(observation, target_id, arm, scene, holding, destination_id,
            planning_settings=settings, placement_request=placement_request, cancelled=cancelled,
            placement_zone=placement_zone)
        inputs = resolution_input(observation, target_id, arm, scene, holding, destination_id, placement_request, settings, placement_zone)
        result = {'status': 'success', 'candidates': candidates, 'candidate_failures': failures,
            'selection_evidence': {'source': placement_zone['policy'], 'orientation_policy': placement_zone['policy'],
                'candidate_count': len(candidates), 'observation_id': observation['observation_id']},
            'semantic_selection': {'status': 'success', 'scope': placement_zone.get('semantic_scope', 'configured_xy'),
                                   'candidate_ids': [c['candidate_id'] for c in candidates],
                                   'evidence': placement_zone.get('semantic_evidence')},
            'placement_zone': deepcopy(placement_zone), 'trajectory_checked': False,
            'robot_feedback': deepcopy(inputs['robot_feedback']),
            'robot_feedback_time': observation.get('feedback_time'), 'input_digest_version': 2,
            'input_digest': placement_input_digest(inputs, 2)}
        result['resolution_id'] = digest(result)
        return result

    def _plan_resolved_placement(self, observation, target_id, arm, scene, holding, destination_id, *,
                                planning_settings, placement_request, resolution, progress, cancelled):
        from .place.resolution import resolution_input, validate_resolution

        settings = PlanningSettings.model_validate(planning_settings or {}).model_dump()
        # Cached endpoint evidence is historical when servo feedback changes.
        # Only fixed poses and immutable scene/holding/semantic bindings survive;
        # each candidate still needs a new current-feedback path and all phase checks.
        feedback_check = validate_resolution(resolution, resolution_input(observation, target_id, arm, scene, holding,
            destination_id, placement_request, settings, resolution['placement_zone']), require_same_feedback=False)
        if resolution['placement_zone'].get('semantic_scope'):
            selection = resolution.get('semantic_selection', {})
            if (selection.get('status') != 'success' or selection.get('candidate_ids')
                    != [candidate['candidate_id'] for candidate in resolution['candidates']]):
                raise ValueError('placement_semantic_selection_required')
        self._binding(observation, target_id, scene)
        binding = self._held_binding(observation, target_id, arm, scene, holding)
        self._check_cancelled(cancelled)
        candidates = resolution['candidates']
        matrices = [candidate['goal']['T_world_tcp'] for candidate in candidates]
        payload = self._release_motion_request(observation, arm, scene, matrices[0], settings, binding)
        payload['release_goalset_world'] = matrices
        if progress:
            progress('planning_start', 'cuRoboV2-Fast 求解带载放置轨迹',
                     {'arm': arm, 'candidate_count': len(candidates),
                      'candidate_indices': [row['goal']['candidate_index'] for row in candidates],
                      'candidate_ids': [row['candidate_id'] for row in candidates], 'release_goalset_world': matrices})
        started = time.monotonic()
        self._check_cancelled(cancelled)
        response = self.request('/tools/plan_place', payload)
        self._check_cancelled(cancelled)
        if response.get('scene_token') != scene['scene_token']:
            raise AlgorithmError('place plan returned a stale scene token', code='planning_stale_scene')
        collision = response.get('collision_evidence') or {}
        if collision.get('optimizer_attachment') is not True:
            raise AlgorithmError('place plan did not optimize the carried object', code='attachment_not_applied')
        group = collision.get('release_goalset') or {}
        selected = group.get('goalset_index')
        if (type(selected) is not int or not 0 <= selected < len(candidates)
                or group.get('candidate_count') != len(candidates)
                or set(response.get('phases') or {}) != {'approach', 'place'}):
            raise AlgorithmError('Invalid placement selection or trajectory', code='algorithm_invalid_response')
        candidate = candidates[selected]
        goal = candidate['goal']
        phases, checks = self._complete_place_candidate(observation, arm, scene, binding,
            self._native_phases(response['phases'], arm), settings, cancelled=cancelled)
        indices = [row['goal']['candidate_index'] for row in candidates]
        rejected = {row['candidate_index'] for row in group['candidate_failures']}
        evidence = resolution['placement_zone'].get('semantic_evidence', {})
        selection = {'candidate_id': candidate['candidate_id'], 'candidate_index': goal['candidate_index'],
                     'request_hash': evidence.get('request_hash'),
                     'generated_count': evidence.get('generated_count', len(candidates)),
                     'wait_s': evidence.get('wait_s', 0.), 'screened_indices': indices,
                     'goalset_batches': [[indices[i] for i in batch] for batch in group['batches']],
                     'unverified_indices': [index for i, index in enumerate(indices) if i != selected and i not in rejected],
                     'verified_indices': [goal['candidate_index']],
                     'goalset_index': selected, 'rule': 'held_release_goalset', 'retreat_checked': True,
                     'retreat_source': 'reversed_place',
                     'solver_attempts': len(group['batches']), 'solver_failures': group['candidate_failures'],
                     'release_mode': placement_request['release_mode'], 'orientation_policy': goal['source'],
                     'candidate_count': len(candidates), 'duration_s': time.monotonic()-started,
                     'resolution': deepcopy(resolution['selection_evidence'])}
        if progress:
            progress('planning_complete', 'cuRoboV2-Fast 已核验带载放置轨迹', selection)
        feedback_check.update(authorization='current_mode_specific_trajectory_checks',
                              reference_endpoint_proof_current=bool(feedback_check['consistent']))
        return {'arm': arm, 'target_id': target_id, 'destination_id': destination_id,
                'observation_id': observation['observation_id'], 'generation': observation['generation'],
                'scene_token': scene['scene_token'], 'phases': phases, 'goal': goal, 'carrying_binding': binding,
                'collision_evidence': collision, 'holding_reference': deepcopy(holding['points_tool_m']),
                'command_checks': checks, 'retreat_requires_replan': False, 'planning_settings': settings,
                'time_scale': settings['time_scale'], 'candidate_count': len(candidates),
                'attempted_candidate_count': len(candidates), 'candidate_failures': resolution['candidate_failures'],
                'selection_evidence': selection, 'placement_request': deepcopy(placement_request),
                'semantic_selection': deepcopy(resolution.get('semantic_selection')),
                'resolution_feedback_check': feedback_check, 'placement_zone': deepcopy(resolution['placement_zone']),
                'resolution_id': resolution['resolution_id']}

    def plan_place(self, observation, target_id, arm, scene, holding, destination_id, *,
                   planning_settings=None, placement_request=None, progress=None, cancelled=None,
                   placement_resolution=None):
        if placement_resolution is not None:
            return self._plan_resolved_placement(observation, target_id, arm, scene, holding, destination_id,
                planning_settings=planning_settings, placement_request=placement_request,
                resolution=placement_resolution, progress=progress, cancelled=cancelled)
        raise AlgorithmError('Placement goals must be bound before plan_place',
                             code='placement_resolution_required')

    def _resolve_place_goals(self, observation, target_id, arm, scene, holding, destination_id, *,
                            planning_settings, placement_request, placement_zone, cancelled):
        from .place.object_goals import release_geometry, release_goal, release_references

        self._check_cancelled(cancelled)
        self._binding(observation, target_id, scene)
        if not holding.get('verified') or not holding.get('attached'):
            raise AlgorithmError('place requires verified attachment', code='place_requires_attachment')
        if holding['arm'] != arm or holding['instance_id'] != target_id:
            raise AlgorithmError('held object mismatch', code='place_holding_mismatch')
        prepared = holding.get('attachment_evidence') or {}
        if (prepared.get('attached') is not True or prepared.get('scene_token') != scene['scene_token']
                or prepared.get('attachment_spheres_tool_m') is None):
            raise AlgorithmError('Missing or stale attachment evidence', code='place_requires_attachment')
        destination = observed_object(observation, destination_id)
        refs = list(release_references(observation, target_id, destination, placement_zone, scene))
        clearance = planning_settings['trajectory_collision_clearance_m']
        geometry = release_geometry(observation, destination, holding, placement_request, placement_zone, scene,
                                    self.gripper_release_spheres(observation, arm), clearance)
        limits = tcp_pose_limits(PlanningSettings.model_validate(planning_settings))
        candidates, failures = [], []
        for reference in refs:
            self._check_cancelled(cancelled)
            index = reference['candidate_index']
            try:
                goal = release_goal(observation, destination, holding, placement_request, placement_zone,
                                    geometry, clearance, reference)
            except ValueError as error:
                if str(error) not in {'release_support_clearance', 'release_bin_depth_collision',
                                      'release_outside_bound_region', 'release_outside_measured_support',
                                      'release_violates_relation'}:
                    raise
                failures.append({'candidate_index': index, 'reason': str(error)})
                continue
            pose = rigid_matrix(goal['T_world_tcp'])
            axes = tcp_axis_check(pose, arm, limits)
            workspace = check_goal_workspace(self.workspace_lookup, arm, pose[:3, 3].tolist())
            if axes['exceeded'] or not workspace['reachable']:
                failures.append({'candidate_index': index, 'reason': 'place_tcp_axis_limit'
                                 if axes['exceeded'] else 'place_goal_workspace_rejected'})
                continue
            goal['release_reference'].update(tcp_axis_check=axes, goal_workspace=workspace)
            candidates.append({'candidate_id': f'placement-{index}', 'goal': goal})
        if not candidates:
            raise AlgorithmError('No placement satisfies the current attachment and scene', code='place_no_valid_candidate',
                                 details={'candidate_failures': failures})
        return candidates, failures

    def _release_motion_request(self, observation, arm, scene, tcp, settings, binding):
        payload = self._motion_request(observation, arm, scene, tcp, settings)
        payload.update(carrying_binding=binding, approach_axis=settings['place_approach_axis'],
            approach_offset_m=settings['place_approach_offset_m'], approach_in_tool_frame=settings['place_approach_in_tool_frame'],
            lift_axis=settings['place_retreat_axis'], lift_offset_m=settings['place_retreat_offset_m'],
            lift_in_tool_frame=settings['place_retreat_in_tool_frame'],
            trajectory_collision_clearance_m=settings['trajectory_collision_clearance_m'],
            optimizer_collision_activation_distance_m=settings['optimizer_collision_activation_distance_m'])
        return payload
