"""Shared motion, sensing, and recording primitives for the Responses program runner."""
import asyncio
import copy
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
import json
import logging
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from ..robot.motion_sequence import CONTROLLER_DT_S, controller_points
from pydantic import BaseModel

from ..planning.observation_motion import (
    OBSERVATION_RETURN_TOLERANCE_DEG,
    near_observation_goal,
    initial_view_evidence,
    observation_poses,
    source_view_evidence,
    standalone_place_view_evidence,
)
from ..perception.errors import PerceptionError
from ..planning.carrying import selected_grasp_pose
from ..planning.place.surfaces import carrying_binding, grasp_support_reference, held_height_observation, restore_legacy_grasp_binding
from ..perception.geometry.observation_geometry import observed_object
from ..planning.settings import PlanningSettings
from ..planning.timing import collect_timings, timed_stage
from ..planning.trajectories import connect_measured_start
from ..robot.errors import BaseStateError, JOINT_FEEDBACK_TOLERANCE_DEG, joint_endpoint_evidence, joint_feedback_matches
from ..task_graph.registry import Registry
from ..lab.scheduling import foreground_task
from ..planning.workspace import WorkspaceAtlas

LOGGER = logging.getLogger(__name__)


class TrajectoryStartError(ValueError):
    """Preserve the start guard while recording the measured joint mismatch."""

    code = "active_arm_moved_since_trajectory_start"

    def __init__(self, arm, actual, start, feedback):
        super().__init__(self.code)
        actual, start = np.asarray(actual), np.asarray(start)
        drift = np.abs(actual - start)
        joint = int(np.argmax(drift))
        self.details = {
            "arm": arm,
            "joint_name": f"Joint{joint + 1}_{'L' if arm == 'A' else 'R'}",
            "maximum_drift_deg": float(np.rad2deg(drift[joint])),
            "threshold_deg": JOINT_FEEDBACK_TOLERANCE_DEG,
            "actual_joints_rad": actual.tolist(),
            "trajectory_start_joints_rad": start.tolist(),
            "generation": feedback.get("generation"),
            "feedback_time": feedback.get("feedback_time", feedback.get("time")),
        }


def public_summary(value):
    """Keep trace evidence usable without streaming thousands of cloud/trajectory entries."""
    if type(value) in (str, int, float, bool) or value is None:
        return value
    if is_dataclass(value) and not isinstance(value, type):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, BaseModel):
        value = value.model_dump(mode='json')
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return public_summary(value.tolist())
        if len(value) > 8:
            return {"count": len(value), "first": [public_summary(item) for item in value[:3]]}
        return [public_summary(item) for item in value]
    if isinstance(value, dict):
        return {str(k): list(v) if k == "candidate_indices" and isinstance(v, (list, tuple)) else public_summary(v)
                for k, v in value.items() if not str(k).startswith("_")
                and k not in {"rgb", "depth_m", "valid_depth", "instance_masks", "masks", "mask",
                              "valid_depth_mask", "pixels_rc", "completed_geometry_points_world_m",
                              "points_world_m", "points_object_m", "points_tool_m", "point_sources", "views",
                              "silhouette_mask", "raw_identity_mask", "points", "pixels", "view"}}
    if isinstance(value, (list, tuple)):
        if len(value) > 8:
            return {"count": len(value), "first": [public_summary(v) for v in value[:3]]}
        return [public_summary(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Runner:
    def __init__(self, simulation, algorithms, *, data_dir,
                 planning_settings=None, experiments=None):
        self.simulation = simulation
        self.algorithms = algorithms
        self.data_dir = Path(data_dir)
        self.planning_settings = planning_settings or PlanningSettings()
        self.registry = Registry()
        self._event_lock = threading.RLock()
        self.runtime_timings = {}
        self.worker = None
        self.events = []
        self.state = self.idle_state()
        self.run_id = None
        self.experiments = experiments
        self.experiment = None
        self.run_started_at = time.monotonic()
        # Background requests keep the initiating skill ID across await and to_thread.
        self._invocation_id = ContextVar('skill_invocation', default=None)
        self.invocation_count = 0
        self.algorithm_call_count = 0
        self.recorded_observations = set()
        self.planning_workers = {}
        self.algorithm_cleanup_worker = None
        self.algorithm_cleanup_error = None
        self.algorithm_cleanup_revision = 0
        self.holding_state = None
        self._transfer_motion = None
        self.task_progress = None
        from ..memory.objects import ObjectMemory
        from ..scene.memory import SpatialMemory
        self.object_memory = ObjectMemory()
        self.spatial_memory = SpatialMemory()
        self.geometry_measurements = {}
        self.planning_regions = {}
        self.workspace_atlas = WorkspaceAtlas()

    def visual_audit_sink(self):
        experiment, run_id = self.experiment, self.run_id
        done = experiment.retain_visual_call() if experiment is not None else threading.Event()

        def audit(evidence):
            self.record_model_call(evidence, experiment=experiment, run_id=run_id)
        return audit, done

    def record_model_call(self, evidence, *, experiment, run_id):
        """Keep actual image requests outside compact trace state."""
        artifact = experiment.model_call(evidence) if experiment is not None else None
        if run_id != self.run_id or self.state['status'] != 'running':
            return
        summary = {key: evidence.get(key) for key in
                   ('observation_id', 'request_hash', 'elapsed_s', 'http_status', 'error',
                    'model_call', 'validation_errors', 'call_id', 'client_http_phases_s')}
        summary.update(artifact=artifact, question_count=len(evidence['request'].get('questions', [])),
                       purpose=evidence.get('purpose'), endpoint=evidence['endpoint'],
                       response=evidence.get('response'))
        if 'http_finished_monotonic_s' in evidence:
            summary['provider_processing_ms'] = (evidence.get('response_headers') or {}).get('openai-processing-ms')
            summary['request_start_s'] = evidence['http_started_monotonic_s'] - self.run_started_at
            summary['request_end_s'] = evidence['http_finished_monotonic_s'] - self.run_started_at
        summary['image_selection'] = evidence.get('image_selection')
        from ..orchestration.visual_image_selection import decision_image_count

        summary['image_count'] = decision_image_count(evidence['request'])
        title = 'Decisions 执行臂腕图验握' if summary['endpoint'] == '/v1/decisions' else '视觉模型请求'
        if summary['purpose'] == 'judge_predicate':
            title = 'Decisions 核验单个视觉条件'
        if summary['purpose'] == 'verify_placement':
            title = 'Decisions 放置效果核验'
        if summary['endpoint'] == '/v1/responses':
            title = ('Responses 当前框选、同物关联与任务角色' if summary['purpose'] == 'locate_and_assign_instances' else
                     'Responses 同物关联与任务角色' if summary['purpose'] == 'scene_identity_and_roles' else
                     'Responses 拆包验收与产物定位' if summary['purpose'] == 'verify_unpacking' else
                     'Responses 图分支条件' if summary['purpose'] == 'evaluate_graph_condition' else
                     'Responses 额外视觉验收' if summary['purpose'] == 'verify_task_visual_conditions' else
                     'Responses 首帧编排与场景定位' if summary['purpose'] == 'compile_task' else f"Responses {summary['purpose']}")
        trigger = (summary.get('model_call') or {}).get('trigger')
        if summary['endpoint'] == '/v1/responses' and trigger:
            title = 'Responses · ' + trigger
        if evidence.get('missing_required_subjects'):
            summary['missing_required_subjects'] = evidence['missing_required_subjects']
            title = 'Responses 首帧未见任务所需物体'
        self.emit('vision_model_call', title, summary)

    @staticmethod
    def idle_state():
        return {"status": "idle", "instruction": "", "task": None, "target_id": None,
                "arm": None, "destination_id": None, "facts": {}, "error": None, "error_code": None,
                "current_step": None, "failed_step": None,
                "planning_attempts": []}

    @property
    def active(self):
        return self.worker is not None and not self.worker.done()

    @property
    def algorithm_pending(self):
        return any(worker is not None and not worker.done()
                   for worker in (*self.planning_workers, self.algorithm_cleanup_worker))

    def emit(self, kind, title, data):
        with self._event_lock:
            self._publish_event(kind, title, data)

    def memory_state(self, *, objects=None):
        """Capture detached workbench data when a reader or a checkpoint needs it."""
        from .memory import execution_snapshot

        if self.task_progress is None:
            return {}
        if objects is None:
            objects = self.object_memory.snapshot()
        return {'task_progress': execution_snapshot(self.task_progress, self.object_memory,
                    self.geometry_measurements, self.planning_regions, memory=objects),
                'temporal_memory': objects}

    def _publish_event(self, kind, title, data):
        def encode_numpy(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(f"Cannot serialize {type(value).__name__} in run log")

        event = {"id": len(self.events) + 1, "time": time.time(), "kind": kind,
                 "title": title, "data": public_summary(data),
                 "t_s": time.monotonic() - self.run_started_at,
                 "target_id": self.state.get("target_id"),
                 "arm": self.state.get("arm"),
                 "invocation_id": self._invocation_id.get(),
                 "parent_invocation_id": self._invocation_id.get() if kind not in
                 {"skill_start", "skill_complete", "skill_error", "planning_attempt_failed"} else None}
        # Preserve model control inputs/outputs; summarize bulky algorithm payloads.
        if kind == "skill_program":
            event["data"] = data
        if self.experiment is not None:
            self.experiment.event(event, data)
        self.events.append(event)
        if self.run_id and self.experiment is None and not self.state.get("log_error"):
            try:
                events_dir = self.data_dir / "event-logs"
                events_dir.mkdir(parents=True, exist_ok=True)
                with (events_dir / (self.run_id + ".jsonl")).open("a", encoding="utf-8") as file:
                    file.write(json.dumps(event, ensure_ascii=False, default=encode_numpy) + "\n")
            except OSError as error:
                # Keep terminal events available over HTTP/WS even when disk logging fails.
                self.state["log_error"] = "run_log_write_failed:" + type(error).__name__
                LOGGER.exception("Run event could not be written")

    def check_log(self):
        if self.state.get("log_error"):
            raise RuntimeError(self.state["log_error"])

    def begin_step(self, skill):
        self.state["current_step"] = {"skill": skill, "started_at": time.time()}
        self._invocation_id.set(None)
        if skill in self.registry.contracts:
            self.invocation_count += 1
            self._invocation_id.set(f"skill-{self.invocation_count:04d}")
            self.state["current_step"]["invocation_id"] = self._invocation_id.get()
        if skill in {"plan_grasp", "execute_grasp"}:
            self.state["collision_model"] = {"gripper": "phase_specific", "attached": False,
                                              "lift_carried_collision_checked": False}
        elif skill in {"move_to_observe", "plan_pose", "execute_place"}:
            self.state["collision_model"] = {"gripper": "actual_feedback",
                                              "attached": bool(self.holding_state and self.holding_state.get("attached"))}

    def open_experiment_memory(self, run_id):
        """Policy runners bind their persistent instance store before publishing a new run."""

    async def start(self, instruction, *, experiment=None):
        if self.active:
            raise ValueError("run_already_active")
        if self.algorithm_pending:
            raise ValueError("algorithm_request_pending")
        if self.algorithm_cleanup_error:
            raise ValueError("algorithm_cleanup_failed_reset_to_retry")
        if not 1 <= len(instruction.strip()) <= 4000:
            raise ValueError("instruction_length_must_be_1_to_4000")
        from ..task_graph.task_instruction import task_text

        instruction = task_text(instruction)
        snapshot = self.simulation.robot_snapshot()
        if snapshot.get('available') is False or snapshot.get('physics_error'):
            from ..robot.contracts import RobotFeedbackUnavailable
            raise RobotFeedbackUnavailable(snapshot.get('generation'), snapshot)
        if not snapshot["confirmed"]:
            raise ValueError("confirm_scene_first")
        run_id = uuid.uuid4().hex
        self.run_id = run_id
        self.run_started_at = time.monotonic()
        self.invocation_count = 0
        self.algorithm_call_count = 0
        self.recorded_observations = set()
        self.experiment = None
        self.events = []
        self.state = {**self.idle_state(), "status": "running", "instruction": instruction.strip(),
                      "run_id": self.run_id, "generation": snapshot["generation"],
                      "planning_settings": self.planning_settings.model_dump(),
                      "settings_revision": self.planning_settings.revision()}
        # Missing facts already mean false in contracts. State them explicitly
        # so the decision model does not infer a previous run's scene or plans.
        self.state["facts"] = {fact: False for contract in self.registry.contracts.values()
                               for fact in (*contract.requires, *contract.provides)}
        if self.experiments is not None:
            from ..lab.store import ExperimentOptions
            try:
                with foreground_task(self.experiments.root):
                    self.experiment = self.experiments.start(self.run_id, self.state["instruction"],
                        experiment or ExperimentOptions(), {"planning_settings": self.state["planning_settings"],
                        "initial_robot_feedback": snapshot, "simulation_initial": self.simulation.snapshot()},
                        self.simulation)
                self.run_started_at = self.experiment.started_at
                self.state["experiment"] = self.experiment.summary()
            except Exception as error:
                reason = "experiment_start_failed:" + type(error).__name__
                self.state.update(status="failed", error_code="experiment_start_failed", error=reason, experiment={"error": reason})
                LOGGER.exception("Experiment recording could not start")
                raise RuntimeError(reason) from error
        try:
            self.open_experiment_memory(run_id)
            self.motion_epoch = self.simulation.motion_epoch()
        except Exception as error:
            self.state.update(status="failed", error_code="task_setup_failed", error=str(error))
            if self.experiment is not None:
                self.emit('run_end', '任务初始化失败', {'status': 'failed', 'error': str(error)})
                self.experiment.stop(self.state)
            raise
        self.worker = asyncio.create_task(self._run_foreground(self.run_id, snapshot))
        return copy.deepcopy(self.state)

    async def _run_foreground(self, run_id, initial):
        with foreground_task(self.experiments.root if self.experiments is not None else None), collect_timings() as timings:
            self.runtime_timings = timings
            await self._run(run_id, initial)

    async def cancel(self):
        # Stop invalidates motor epochs before cancelling async work.
        for cancelled in self.planning_workers.values():
            cancelled.set()
        if self.active:
            self.worker.cancel()
            try:
                await self.worker
            except asyncio.CancelledError:
                # Cancellation before the coroutine's first instruction skips its finally block.
                if self.state["status"] == "running":
                    self.state.update(status="cancelled", current_step=None)
                    self.emit('run_end', '任务已停止', {'status': 'cancelled'})
                    if self.experiment is not None:
                        self.experiment.stop(self.state)
        self.worker = None

    def clear(self):
        self.holding_state = None
        self.geometry_measurements = {}
        self.planning_regions = {}
        self.run_id = None
        self.events = []
        self.state = self.idle_state()
        self.experiment = None
        self._invocation_id.set(None)

    def clear_algorithm_state(self):
        """Queue Reset cleanup behind any old GPU request; new runs wait for both."""
        pending = (*self.planning_workers, self.algorithm_cleanup_worker)
        generation = self.simulation.snapshot()["generation"]
        self.algorithm_cleanup_revision += 1
        revision = self.algorithm_cleanup_revision
        self.algorithm_cleanup_error = None

        async def cleanup():
            for worker in pending:
                if worker is not None:
                    await asyncio.gather(asyncio.shield(worker), return_exceptions=True)
            # A later scene/reset schedules its own cleanup. Never clear its newer result.
            if (self.simulation.snapshot()["generation"] != generation
                    or self.algorithm_cleanup_revision != revision):
                return
            try:
                result = await asyncio.to_thread(self.algorithms.clear_carrying)
                if result.get("ok") is not True or result.get("attached") is not False:
                    raise ValueError("algorithm_cleanup_not_confirmed")
                if self.algorithm_cleanup_revision == revision:
                    self.algorithm_cleanup_error = None
            except Exception as error:
                if self.algorithm_cleanup_revision == revision:
                    self.algorithm_cleanup_error = type(error).__name__ + ":" + str(error)[:300]
                LOGGER.exception("Reset could not clear GPU scene and attachment")

        self.algorithm_cleanup_worker = asyncio.create_task(cleanup())

    def check_generation(self):
        if self.simulation.robot_snapshot(include_tcp=False)["generation"] != self.state["generation"]:
            from ..robot.errors import BaseFeedbackError
            raise BaseFeedbackError("robot_generation_changed")

    def record_failure(self, context, stage, code, evidence):
        if isinstance(evidence.get('details'), dict) and evidence['details'].get('status') == 'unknown':
            evidence = {**evidence, 'status': 'unknown'}
        self.task_progress.fail(self.state.get('target_id'), stage, code, public_summary(evidence))
        self.state['facts'].update(grasp_plan_ready=False, place_plan_ready=False)
        for key in ('plan', 'place_plan'):
            context.pop(key, None)
        self.state['failure'] = copy.deepcopy(self.task_progress.failure)
        self.state['failed_step'] = copy.deepcopy(self.state.get('current_step'))
        self.emit('task_failure', '失败证据，技能程序已停止', self.state['failure'])

    def reset_transfer(self, context):
        from .placement import discard_pose_request

        discard_pose_request(context)
        retained = {key: context[key] for key in ('initial', 'planning_settings', 'observation', 'objects_observation',
                    'initial_capture', 'fine_capture', 'latest_capture', 'post_place_capture', 'post_unpack_capture',
                    'single_transfer', 'current_camera_boxes', 'observation_view', 'delivery_view',
                    'post_place_verification_input',
                    'head_observation', 'identity_reference', 'frozen_table', 'normal_capture_count',
                    'observation_count', 'captured_observation_ids', 'analyzed_capture_ids', 'capture_epochs',
                    'scene_observation', 'registered_capture', 'placement_semantics',
                    'observation_pose_capture_id', 'observation_pose_reference',
                    'pending_transfer', 'pending_unpack_product',
                    'visual_inputs_consumed', 'scene_inputs_consumed',
                    'objects_updates', '_observation_analysis', 'initial_plan',
                    'grounded_refs', 'grounded_observation', '_grounding_attempt', '_responses_assignment',
                    'responses_source', 'responses_target_order', 'source_presence_evidence') if key in context}
        grounded = self.state['facts'].get('task_grounded', False)
        capture_ready = self.state['facts'].get('capture_ready', False)
        initial_capture = self.state['facts'].get('initial_capture', False)
        context.clear()
        context.update(retained)
        self.state.update(target_id=None, destination_id=None, arm=None, verification=None,
                          visual_result=None, planning_attempts=[], failure=None)
        self.state['facts'] = {fact: False for contract in self.registry.contracts.values()
                               for fact in (*contract.requires, *contract.provides)}
        collection = (self.task_progress.scope == 'collection'
                      or self.state['task'] != 'place' and self.task_progress.selection_order == 'visual')
        self.state['facts'].update(needs_place=self.state['task'] != 'grasp',
            destination_ready=self.state['task'] == 'grasp', collection_task=collection,
            task_grounded=grounded, capture_ready=capture_ready, initial_capture=initial_capture)
        self.state['facts']['observed'] = bool(context.get('observation'))
        scene = self.spatial_memory.scene
        map_current = bool(scene) and not self.spatial_memory.refresh_required
        self.state['facts']['observation_map_ready'] = (
            map_current and scene.get('exclusion_state') == 'observation'
            and scene.get('mapping_strategy', {}).get('requested_scope') == 'global'
            and scene.get('global_observation_id') == scene.get('observation_id')
            and scene.get('observation_id') == (context.get('observation') or {}).get('observation_id'))
        self.state['arm'] = self.task_progress.bound_arm()
        self.state['facts']['arm_selected'] = self.state['arm'] is not None
        self.state['facts'].update(transfer_pending=bool(context.get('pending_transfer')),
                                  collision_map_initialized=self.spatial_memory.initialized,
                                  scene_available=map_current)

    async def _run(self, run_id, initial):
        raise NotImplementedError("Use the Responses program runner")

    async def evaluate_grasp_candidates(self, snapshot, target, arm, context):
        return await self.call_algorithm(
            self.algorithms.evaluate_arms, snapshot, target, context['grasps'], self.spatial_memory.scene,
            requested_arm=arm,
            planning_settings=context['planning_settings'], report_progress=True)

    async def plan_grasp(self, snapshot, target, arm, context):
        binding = self.motion_plan_binding(context, observation=snapshot)
        attempt = {"arm": arm, "status": "running"}
        self.state["planning_attempts"].append(attempt)
        started = time.monotonic()
        try:
            result = await self.plan_grasp_candidates(snapshot, target, arm, context)
            binding.require_current(self.motion_plan_binding(context))
            result['input_binding'] = binding.model_dump()
            result['grasp_support_reference'] = grasp_support_reference(
                snapshot, target, result['T_world_tcp'], source_reference=result.get('lift_clearance'),
                scene_token=self.spatial_memory.motion_binding['scene_token'])
            attempt["status"] = "succeeded"
            return result
        except asyncio.CancelledError:
            attempt["status"] = "cancelled"
            raise
        except Exception as error:
            message = str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__
            attempt.update(status="failed", error=message[:1000],
                           code=getattr(error, "code", type(error).__name__),
                           details=copy.deepcopy(getattr(error, "details", None)))
            if getattr(error, 'code', None) == 'planning_no_valid_candidate':
                self.emit('planning_attempt_failed', '规划失败，技能程序已停止', attempt)
            raise
        finally:
            attempt["duration_s"] = time.monotonic() - started

    async def plan_grasp_candidates(self, snapshot, target, arm, context):
        evaluations = await self.evaluate_grasp_candidates(snapshot, target, arm, context)
        return await self.call_algorithm(
            self.algorithms.plan_grasp, snapshot, target, arm, evaluations, self.spatial_memory.scene,
            planning_settings=context["planning_settings"], report_progress=True)

    async def call_algorithm(self, function, *args, report_progress=False, timeout_s=None, **kwargs):
        """Bound the task wait without pretending a remote GPU request can be killed."""
        run_id = self.run_id
        skill = (self.state.get("current_step") or {}).get("skill", function.__name__)
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()

        def record_progress(kind, title, data):
            if cancelled.is_set() or self.run_id != run_id or self.state["status"] != "running":
                return
            step = self.state.get("current_step")
            if not step or step["skill"] != skill:
                return
            if kind == 'planning_batch_start':
                step.update(stage=kind.removesuffix('_start'), stage_started_at=time.time())
            if kind == 'observation_stage':
                step.update(stage=title, stage_started_at=time.time())
            for key in ("arm", "batch_index", "batch_count", "candidate_indices", "success_count",
                        "request_index", "candidate_group_index", "candidate_group_count",
                        "solver_success_count", "command_validated_candidate_count"):
                if key in data:
                    step[key] = data[key]
            if "error" in data:
                step["last_error"] = data["error"]
            self.emit(kind, title, data)
            if self.state.get("log_error"):
                cancelled.set()

        def progress(kind, title, data):
            if not cancelled.is_set() and not loop.is_closed():
                loop.call_soon_threadsafe(record_progress, kind, title, data)

        archive_call = self.experiment is not None
        self.algorithm_call_count += 1
        call_id = f"algorithm-{self.algorithm_call_count:04d}"
        call_started = time.monotonic()
        if archive_call:
            self.emit("algorithm_start", function.__name__, {"call_id": call_id,
                      "function": function.__name__, "args": args, "kwargs": kwargs})
        if report_progress:
            kwargs.update(progress=progress, cancelled=cancelled)
        worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        self.planning_workers[worker] = cancelled

        def consume_result(task):
            self.planning_workers.pop(task)
            # Reset/timeout may leave a remote request in flight; retrieve its eventual exception.
            if not task.cancelled():
                task.exception()

        worker.add_done_callback(consume_result)
        deadline = asyncio.timeout(timeout_s)
        try:
            async with deadline:
                result = await asyncio.shield(worker)
            if archive_call:
                self.emit("algorithm_complete", function.__name__, {"call_id": call_id, "result": result,
                          "duration_s": time.monotonic() - call_started})
            return result
        except TimeoutError as error:
            if archive_call:
                self.emit("algorithm_error", function.__name__, {"call_id": call_id, "error": "timeout",
                          "duration_s": time.monotonic() - call_started})
            if not deadline.expired():
                raise
            cancelled.set()
            raise RuntimeError(f"{skill}_timeout:{timeout_s:g}s") from error
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except Exception as error:
            if archive_call:
                self.emit("algorithm_error", function.__name__, {"call_id": call_id,
                          "error": str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__,
                          "sam3_queries": getattr(error, "sam3_queries", None),
                          "details": getattr(error, "details", None) or getattr(error, "evidence", None),
                          "duration_s": time.monotonic() - call_started})
            raise

    def refresh_observation_labels(self, context):
        observation = context.get('observation', {})
        capture = context.get('latest_capture', {})
        if (self.task_progress is not None and observation.get('observation_id')
                and observation.get('observation_id') == capture.get('observation_id')
                and observation.get('generation') == capture.get('generation')):
            self.update_objects_labels(observation)

    def update_objects_labels(self, observation):
        from ..perception.instances.observation_labels import make_object_labels

        labels = make_object_labels(observation, self.task_progress.records, self.task_progress.membership,
                                    holding=self.holding_state, destination_id=self.state.get('destination_id'),
                                    placement_regions=self.task_progress.placement_requests.values())
        if labels != self.state.get('object_labels'):
            self.state['object_labels'] = labels
            self.record_annotation(observation, labels)

    def record_annotation(self, capture, labels):
        self.state['object_labels'] = copy.deepcopy(labels)
        if self.experiment is None:
            return
        # Each revision has its own immutable image and status snapshot.
        path = f"observations/labels-{len(self.events) + 1:05d}"
        if capture.get('camera_ids'):
            capture = {**capture, 'views': {key: value for key, value in capture['views'].items()
                                          if key in capture['camera_ids']}}
        images = self.experiment.observation_images(path, capture, labels)
        self.emit('observation_annotated', '观测 RGB：身份与几何来源（无后续任务状态）', {
            'observation_id': capture['observation_id'], 'object_labels': labels, 'annotated_rgb': images})

    def task_budgets(self, context):
        progress = self.task_progress
        count = (sum(value == 'required' for value in progress.membership.values())
                 if progress is not None else 1)
        transfers = max(1, count)
        final_visual_capture = int(bool(context.get('identity_reference')))
        return {'normal': {'used': context.get('normal_capture_count', 0),
                           'limit': 2 * transfers + final_visual_capture}}

    async def capture_observation(self, context, *, capture=None, after_time=None):
        seen = context.setdefault('captured_observation_ids', set())
        if capture is not None and capture['observation_id'] in seen:
            return capture
        budget = self.task_budgets(context)['normal']
        if budget['limit'] > 0 and budget['used'] >= budget['limit']:
            raise ValueError('normal_observation_budget_exhausted')
        if capture is None:
            with timed_stage('rgbd_acquisition'):
                if after_time is None:
                    capture = await asyncio.to_thread(self.simulation.capture_rgbd)
                else:
                    capture = await asyncio.to_thread(self.simulation.fresh_scene_after, self.state['generation'], after_time)
            self.check_generation()
        seen.add(capture['observation_id'])
        context['normal_capture_count'] = budget['used'] + 1
        context['observation_count'] = context.get('observation_count', 0) + 1
        self.state['observation_budget'] = self.task_budgets(context)
        return capture

    async def observe(self, context, *, checkpoint=None, capture=None, camera_ids=None,
                      purpose=None):
        if purpose == 'scene':
            initialized = self.spatial_memory.scene or (self.task_progress and self.object_memory.observation_id)
            camera_ids = ['1', '2', '3'] if initialized else ['3']
        elif purpose == 'geometry' and self.spatial_memory.scene:
            camera_ids = ['1', '2', '3']
        if checkpoint is None:
            if self.state["facts"].get("released"):
                checkpoint = "post_place"
            elif self.state["facts"].get("lifted") and self.state["task"] != "place":
                checkpoint = "post_grasp"
            else:
                checkpoint = "standalone_place" if self.state["task"] == "place" else "initial"
        if checkpoint not in {"initial", "fine", "post_grasp", "post_place", "standalone_place"}:
            raise ValueError("observation_checkpoint_not_declared")
        capture = await self.capture_observation(context, capture=capture)
        context.setdefault('analyzed_capture_ids', set()).add(capture['observation_id'])
        self.record_observation({**capture, 'camera_ids': camera_ids or ['1', '2', '3']}, checkpoint)
        if checkpoint != 'initial' or 'initial_capture' not in context:
            context[checkpoint + "_capture"] = capture
        context['latest_capture'] = capture
        if checkpoint == "standalone_place":
            context["post_grasp_capture"] = capture
        if checkpoint in {'post_grasp', 'post_place', 'standalone_place'}:
            self.sync_result_evidence(context, 'post_grasp' if checkpoint == 'standalone_place' else checkpoint)
        self.check_generation()
        previous = context.get('objects_observation', context.get('observation'))
        observation_options = {"checkpoint": checkpoint, "instruction": self.state['instruction']}
        from .memory import perception_motion_context

        hint = {"kind": "any", "color": "any",
                'cad_motion_context': perception_motion_context(self.object_memory, self.spatial_memory)}
        world = {k: capture.get(k) for k in ('session_id', 'bridge_instance_id', 'geometry_revision')}
        world['run_id'] = self.run_id
        history = self.spatial_memory.geometry_history(capture['generation'],
            world=world)
        hint['invalid_geometry_ids'] = self.spatial_memory.lifecycle().get('invalidated_entity_ids', [])
        hint['local_geometry_only'] = self.spatial_memory.initialized
        if self.spatial_memory.initialized or history:
            hint['published_geometry'] = history
            self._check_mapping_frame(context, capture)
            hint['local_geometry_only'] = (self.spatial_memory.initialized and
                self.spatial_memory.scene.get('global_observation_id') == capture['observation_id'])
            if not hint['local_geometry_only']:
                from ..planning.observation_motion import collision_mapping_scope
                collision_mapping_scope(capture, capture, scope='global')
            if hint['local_geometry_only'] and self.task_progress is not None:
                current_ids = self.task_progress.current_geometry_ids(history)
                current_ids.update(hint['invalid_geometry_ids'])
                hint['current_geometry_ids'] = sorted(current_ids)
        hint['grounded_observation'] = context.get('grounded_observation')
        has_instance_memory = bool(self.object_memory.observation_id)
        if has_instance_memory:
            hint['scene_queries'] = self.object_memory.scene_queries()
            hint['scene_entities'] = {key: row for key, row in self.object_memory.entities().items() if row['status'] == 'active'}
            hint['visual_reference'] = context.get('identity_reference')
            # The compilation boxes belong to this immutable calibrated frame.
            # A fresh first observation must not relocate those boxes onto new pixels.
            hint['reference_capture'] = context.get('initial_capture')
        if previous and previous.get('generation') == capture['generation']:
            hint["table"] = context.get('frozen_table', previous["table"])
        if camera_ids is not None:
            hint["camera_ids"] = camera_ids
        observation_options["source_hint"] = hint
        # Containers can be the source support even when the destination is a marker.
        hint['include_containers'] = True
        # The execution adapter owns reuse of the full capture + identity-history inputs.
        # A second, appearance-only cache would hide changed history from perception.
        observation = copy.deepcopy(await self.call_algorithm(self.algorithms.observe, capture,
                                                              report_progress=True, **observation_options))
        context['analysis_count'] = context.get('analysis_count', 0) + 1
        if not isinstance(observation.get('visual_identity'), dict):
            raise PerceptionError('visual_identity_required')
        if observation.get("source") != "rgbd" or observation["generation"] != self.state["generation"]:
            raise ValueError("invalid_rgbd_observation_generation")
        if observation.get("observation_id") != capture["observation_id"]:
            raise ValueError("invalid_rgbd_observation_identity")
        observation["checkpoint"] = checkpoint
        observation['mapping_world'] = {key: capture.get(key) for key in
                                        ('session_id', 'bridge_instance_id', 'geometry_revision')}
        observation['mapping_world']['run_id'] = self.run_id
        observation['camera_ids'] = list(camera_ids or ('1', '2', '3'))
        if has_instance_memory:
            identifiers = [obj['id'] for obj in observation['objects']]
            declared = set(self.object_memory.entities()) | set(observation.get('scene_entities', {}))
            if len(set(identifiers)) != len(identifiers) or not set(identifiers) <= declared:
                raise PerceptionError('visual_identity_invalid_ids')
            surveyed = observation.get('visual_identity', {}).get('evidence', {}).get('searched_ids')
            observation['mapping_unresolved'] = [
                {'previous_id': identifier, 'status': 'unseen', 'candidates': [],
                 'reason': 'known_collision_entity_not_observed'}
                for identifier, entity in self.object_memory.entities().items()
                if entity.get('status', 'active') == 'active' and 'collision' in entity.get('roles', ()) and entity.get('kind') != 'table'
                and identifier not in identifiers and (surveyed is None or identifier in surveyed)]
            # Missing measurements do not erase a known obstacle. The map
            # publisher rejects this evidence; a final visual check can still
            # finish without requiring an otherwise unnecessary motion map.
        from ..planning.place.layout import identify_placement_regions

        identify_placement_regions(observation)
        if (camera_ids is None or purpose in {'scene', 'geometry'}) and self.task_progress is not None:
            self.record_object_observation(context, observation)
        context["observation"] = observation
        self.state['facts']['source_support_current'] = False
        self.state['facts'].update(scene_ready=False, scene_available=False, observation_map_ready=False,
                                   grasp_plan_ready=False, place_plan_ready=False)
        context['observation_purpose'] = purpose
        if camera_ids is None or purpose in {'scene', 'geometry'}:
            if self.task_progress is not None:
                self.task_progress.register_entities(self.object_memory.entities())
                self.task_progress.observe(observation['objects'], observation['observation_id'],
                    searched_ids=observation['visual_identity'].get('evidence', {}).get('searched_ids'))
                visual_identity = observation['visual_identity']
                if 'identity_reference' not in context:
                    context['identity_reference'] = copy.deepcopy(observation.get('visual_reference', observation))
                membership = {key: value for key, value in visual_identity.get('membership', {}).items()
                              if key in self.task_progress.records}
                self.task_progress.assess_observed_membership(membership)
                self.emit('visual_identity', '已登记的场景实例与身份', visual_identity)
                self.update_objects_labels(observation)
            context['objects_observation'] = copy.deepcopy(observation)
        context["observation_checkpoint"] = checkpoint
        if checkpoint == "post_grasp":
            context["post_grasp_processed"] = capture["observation_id"]
            context["observation_checkpoint"] = "post_grasp_semantic"
        if checkpoint == "post_place":
            context["post_place_processed"] = capture["observation_id"]
        if checkpoint in {"initial", "standalone_place"}:
            if purpose == 'scene':
                evidence = {'views_ready': False, 'purpose': 'objects_and_changes'}
            elif checkpoint == 'initial' and self.state['facts'].get('collection_task'):
                source = [obj for obj in observation['objects'] if obj['kind'] not in {'bin', 'marker'}]
                source_views = [source_view_evidence(observation, obj) for obj in source]
                evidence = {'views_ready': bool(source) and any(item['views_ready'] for item in source_views),
                    'source_ids': [obj['id'] for obj in source], 'source_views': source_views}
            elif checkpoint == "initial":
                evidence = initial_view_evidence(observation, self.state["task"], self.state.get("attributes", {}),
                                                 self.state.get("destination_attributes", {}))
            else:
                evidence = standalone_place_view_evidence(observation, self.state.get("destination_attributes", {}))
            context["view_evidence"] = evidence
            self.state["facts"]["views_ready"] = evidence["views_ready"]
        holding = context.get("holding")
        if holding and holding.get("verified"):
            self.check_holding(observation, holding)
        return observation

    def check_holding(self, observation, holding):
        holding['observation'] = held_height_observation(observation, holding['instance_id'])
        self.holding_state = copy.deepcopy(holding)

    def sync_result_evidence(self, context, phase):
        """Expose consumed versus new evidence, without choosing a next action."""
        identifier = context.get(phase + '_capture', {}).get('observation_id')
        verified = context.get(phase + '_verification_input', {})
        visual_id = context.get('visual_result', {}).get('observation_id')
        visual_current = bool(identifier and visual_id == identifier)
        pending = bool(identifier and (verified.get('observation_id') != identifier or
            visual_current and verified.get('visual_observation_id') != visual_id))
        fact = 'place_evidence_pending' if phase == 'post_place' else 'grasp_evidence_pending'
        active = bool(self.state.get('target_id'))
        self.state['facts'].update({fact: active and pending, 'result_capture_ready': active and bool(identifier),
                                    'result_inspected': active and visual_current})

    def record_observation(self, capture, checkpoint):
        if self.experiment is None or capture["observation_id"] in self.recorded_observations:
            return
        self.recorded_observations.add(capture["observation_id"])
        path = f"observations/frame-{len(self.recorded_observations):04d}"
        reference = self.experiment.artifact(path, {"checkpoint": checkpoint, "capture": capture})
        self.emit("observation_recorded", "保存算法观察", {"checkpoint": checkpoint,
                  "observation_id": capture["observation_id"], "observation_artifact": reference,
                  "camera_ids": capture.get('camera_ids', list(capture.get('views', {})))})
        self.record_annotation(capture, {'observation_id': capture['observation_id'],
            'generation': capture.get('generation'), 'analysis_status': 'unprocessed', 'items': []})

    def measured_state(self, context, *, motion_only=False):
        from .memory import planning_observation

        # The map owns its capture. Verification frames do not silently replace it.
        frozen = context.get('scene_observation') or context['observation']
        if motion_only:
            observation = {key: frozen[key] for key in ('observation_id', 'generation')}
        else:
            observation = planning_observation(frozen, self.object_memory, self.planning_regions)
        feedback = self.simulation.robot_snapshot(expected_generation=self.state['generation'])
        self.check_generation()
        observation["arms"] = feedback["arms"]
        observation["feedback_time"] = feedback["time"]
        return observation

    async def verify_scene(self, context):
        # Observations occur at named checkpoints. Planning consumes the frozen snapshot.
        self.check_generation()
        if self.spatial_memory.refresh_required:
            raise ValueError('motion_requires_fresh_collision_scene')
        scene = self.spatial_memory.motion_binding
        observation = (context.get('scene_observation') or context['observation'])
        if scene and scene["observation_id"] != observation["observation_id"]:
            raise ValueError("scene_observation_stale")
        if (scene and self.spatial_memory.validated_capture_id != context['observation']['observation_id']
                and context.get("observation_checkpoint") not in {"post_grasp", "post_grasp_semantic", "post_place", "standalone_place"}
                and scene["observation_id"] != context["observation"]["observation_id"]):
            raise ValueError("scene_observation_stale")

    def _delivery_reference_frame(self, context):
        # Anchor each usable view to its own action, including the no-motion review path.
        returned = context.get('delivery_view') or {}
        if returned.get('source') == 'post_retreat':
            frame = context.get('post_place_capture') or {}
            record = self.task_progress.records.get(returned['target_id'], {})
            receipt = self.task_progress.delivery_for(record)
            review = receipt.get('placement_observation') or {}
            opening = receipt.get('opening_feedback') or {}
            visual = (review.get('status') == 'yes' and review.get('session_id') == frame.get('session_id')
                      and review.get('observation_id') == frame.get('observation_id'))
            if (visual and returned['target_id'] == receipt.get('target_id')
                    and returned['release_id'] == frame.get('release_sample_id') == receipt.get('observation_id')
                    and returned.get('next_capture_id') == frame.get('observation_id')
                    and returned['generation'] == frame.get('generation') == receipt.get('generation')
                    and returned['session_id'] == frame.get('session_id') == opening.get('session_id')
                    and returned['epoch'] == context['capture_epochs'].get(frame['observation_id'])
                    and frame['time'] > returned['feedback_time']):
                return returned['release_id']
            return None
        if returned.get('processed_input_id'):
            records = self.task_progress.records
            root = records.get(returned['processed_input_id'], {})
            child = records.get(root.get('output_entity_id'), {})
            proof = child.get('creation_evidence') or {}
            if (proof.get('input_entity_id') == returned['processed_input_id']
                    and proof.get('process_id') == returned.get('process_id')
                    and proof.get('observation_id') == returned.get('next_capture_id')):
                return proof['before_observation_id']
            return None
        frame = (context.get('post_place_capture') or {}).get('observation_id')
        return frame if frame == returned.get('release_id') else None

    def _check_mapping_frame(self, context, observation):
        """Check the capture chain for the requested map."""

        frame = observation.get('observation_id')
        returned = context.get('delivery_view') or {}
        next_input = bool(frame and returned.get('next_capture_id') == frame)
        reference = self._delivery_reference_frame(context)
        if next_input and (returned.get('epoch') != self.observation_epoch
                           or returned.get('generation') != observation.get('generation')
                           or not reference or reference == frame):
            raise ValueError('collision_mapping_return_evidence_stale')
        if not self.spatial_memory.initialized and context.get('post_place_capture') and not next_input:
            raise ValueError('release_mapping_requires_global_parent')

    async def publish_map(self, context, *, scope, exclusion_state):
        if context.get('holding') or self.holding_state is not None:
            raise ValueError('grasp_scene_requires_empty_hands')
        observation = context["observation"]
        from ..memory.contracts import CollisionUpdate
        from ..planning.observation_motion import collision_mapping_scope

        self.check_generation()
        if observation.get('generation') != self.state['generation']:
            raise ValueError('collision_mapping_capture_generation_changed')
        scene = self.spatial_memory.scene
        target_id = self.state.get('target_id') if exclusion_state == 'selected' else None
        operation, reason = self.spatial_memory.mapping_operation(
            observation, scope=scope, exclusion_state=exclusion_state, target_id=target_id,
            rejected_global_token=context.get('rejected_global_token'))
        self._check_mapping_frame(context, observation)
        self.emit('collision_scene_decision', '碰撞场景复用与更新依据', {
            'operation': operation, 'reason': reason, 'observation_id': observation['observation_id'],
            'scope': scope, 'skill': f'{scope}_map',
            'parent_scene_token': (observation.get('collision_parent') or {}).get('scene_token'),
            'camera_ids': sorted(observation['views']),
            'generation': observation['generation'], 'database_revision': self.spatial_memory.database_revision,
            'scene_token': scene.get('scene_token'), 'exclusion_state': exclusion_state, 'target_id': target_id})
        if operation == 'reuse':
            self.state['facts'].update(scene_available=True, collision_map_initialized=True,
                                       scene_ready=exclusion_state == 'selected',
                                       observation_map_ready=scope == 'global' and exclusion_state == 'observation')
            return scene
        if operation == 'select':
            revision = self.spatial_memory.database_revision
            selected = await self.call_algorithm(self.algorithms.select_observed_target, scene, observation, target_id)
            self.check_generation()
            if self.state.get('target_id') != target_id or context['observation']['observation_id'] != observation['observation_id']:
                raise ValueError('collision_selection_target_changed')
            self.spatial_memory.select_observed_target(selected, previous_scene_token=scene['scene_token'], database_revision=revision)
            self.emit('collision_target_selected', '复用同帧碰撞图并绑定抓取目标', {
                'target_id': target_id, 'observation_id': observation['observation_id'],
                'parent_scene_token': scene['scene_token'], 'scene_token': selected['scene_token']})
            return self._finish_scene(context, observation, selected, exclusion_state, replacing_scene=True)
        feedback = observation
        if operation == 'global':
            feedback = await asyncio.to_thread(self.simulation.joint_feedback, self.state['generation'])
        strategy, pose = collision_mapping_scope(observation, feedback, scope=operation)
        self.spatial_memory.request_update(CollisionUpdate.model_validate(strategy))
        self.state['mapping_strategy'] = {**strategy, 'pose_evidence': pose}
        replacing_scene = bool(self.spatial_memory.scene)
        mapping_observation = {**observation, 'mapping_lifecycle': self.spatial_memory.lifecycle()}
        from ..memory.deliveries import observed_clear_stations

        if scope == 'global':
            clear_stations = observed_clear_stations(self.object_memory.entities(), observation)
            if clear_stations:
                mapping_observation['mapping_lifecycle']['observed_clear_stations'] = clear_stations
        previous_frame_ids = {key for key in self.spatial_memory.scene.get('object_layers', {}).get('entities', {})
                              if key.startswith('frame-obstacle:')} if replacing_scene else set()
        if previous_frame_ids:
            # When replacing an older map, retire temporary instance layers so current head depth owns them.
            lifecycle = mapping_observation['mapping_lifecycle']
            lifecycle['retired_entity_ids'] = sorted(set(lifecycle.get('retired_entity_ids', ())) | previous_frame_ids)
        if observation.get('mapping_world'):
            mapping_observation['mapping_lifecycle']['mapping_world'] = observation['mapping_world']
        if context.get('rejected_global_token'):
            mapping_observation['mapping_lifecycle']['rejected_global_token'] = context['rejected_global_token']
        if replacing_scene:
            lifecycle = mapping_observation['mapping_lifecycle']
            lifecycle['previous_scene_token'] = self.spatial_memory.motion_binding['scene_token']
        database_revision = self.spatial_memory.database_revision
        mapping_settings = context['planning_settings']
        if strategy['requested_scope'] == 'global':
            # The mapper receives this frame's measured reference for its independent exposure check.
            mapping_settings = {**mapping_settings, 'observation': pose['reference_joints_rad']}
        published_scene = await self.call_algorithm(
            self.algorithms.build_scene, mapping_observation, target_id,
            planning_settings=mapping_settings, exclusion_state=exclusion_state)
        if strategy['requested_scope'] == 'global':
            try:
                feedback = await asyncio.to_thread(self.simulation.joint_feedback, self.state['generation'])
                self._check_mapping_frame(context, observation)
                collision_mapping_scope(observation, feedback, scope=operation)
            except (ValueError, RuntimeError, OSError):
                context['rejected_global_token'] = published_scene['scene_token']
                self.spatial_memory.invalidate([])
                raise
        self.check_generation()
        context.pop('rejected_global_token', None)
        snapshot = published_scene.pop('collision_snapshot', None)
        from .memory import freeze_scene_observation

        frozen_observation = freeze_scene_observation(observation)
        self.spatial_memory.accept_publication(published_scene, observation, exclusion_state=exclusion_state,
                                               database_revision=database_revision)
        context['scene_observation'] = frozen_observation
        if scope == 'local':
            layers = published_scene['object_layers']
            parent_ids = set(scene['object_layers']['entities'])
            coverage = published_scene['coverage']
            work = published_scene['mapping_diagnostics']['workspace_mapping']
            self.emit('local_collision_update', '局部避障图的几何变化', {
                'parent_scene_token': layers['previous_scene_token'], 'scene_token': published_scene['scene_token'],
                'observation_id': observation['observation_id'], 'camera_ids': work['camera_ids'],
                'retained_ids': layers['retained_obstacle_ids'], 'measured_instance_ids': layers['observed_entity_ids'],
                'retired_parent_ids': sorted(parent_ids.intersection(layers['retired_entity_ids'])),
                'lost_ids': layers['lost_entity_ids'], 'stale_ids': coverage['stale_entity_ids'],
                'missing_ids': coverage['missing_entity_ids'], 'head_depth_pixels': work['head_depth_pixels'],
                'depth_filter': work['depth_filter'], 'semantic_analysis': False})
        if snapshot is not None and self.experiment is not None:
            if any(snapshot.get(key) != self.spatial_memory.scene.get(key)
                   for key in ('scene_token', 'observation_id', 'generation')):
                snapshot = {'status': 'unavailable', 'reason': 'collision_snapshot_binding_mismatch'}
            lifecycle = self.spatial_memory.lifecycle()
            stage_context = {
                'skill': f'{scope}_map', 'policy_node': copy.deepcopy(self.state.get('active_policy_node', {})),
                'scope': lifecycle['requested_scope'], 'reason': lifecycle['scope_reason'], 'pose_evidence': pose,
                'parent_scene_token': mapping_observation['mapping_lifecycle'].get('previous_scene_token'),
                'entity_ids': copy.deepcopy(lifecycle.get('required_entity_ids', [])),
                'retired_entity_ids': copy.deepcopy(lifecycle.get('retired_entity_ids', [])),
                'lost_entity_ids': copy.deepcopy(lifecycle.get('lost_entity_ids', [])),
                'exclusion_state': exclusion_state,
                'selected_instance_id': published_scene.get('target_id') if exclusion_state in ('selected', 'held') else None,
                'excluded_instance_id': next(iter(published_scene.get('excluded_object_ids', ())), None),
                'world_semantics': 'measured_updates_with_spatial_memory' if replacing_scene else 'initial_workspace_measurement',
                'object_labels': {key: value.get('description') or value.get('kind') or key
                                  for key, value in self.object_memory.entities().items()}
                                  if self.task_progress else {}}
            snapshot['stage_context'] = stage_context
            artifact = self.experiment.collision_scene(f'collision/stage-{len(self.events) + 1:05d}', snapshot)
            self.emit('collision_scene_archived', '空间记忆快照', {
                'snapshot_artifact': artifact, 'status': snapshot.get('status'),
                'scene_token': self.spatial_memory.motion_binding.get('scene_token'),
                'observation_id': self.spatial_memory.scene.get('observation_id'),
                'exclusion_state': exclusion_state, 'stage_context': stage_context,
                'target_id': self.state.get('target_id')})
        return self._finish_scene(context, observation, published_scene, exclusion_state, replacing_scene)

    def _finish_scene(self, context, observation, published_scene, exclusion_state, replacing_scene):
        table_cache = self.spatial_memory.scene.get('mapping_diagnostics', {}).get('table_cache', {})
        self.state['scene_evidence'] = {
            'scene_token': self.spatial_memory.motion_binding.get('scene_token'), 'exclusion_state': exclusion_state,
            'selected_instance_id': published_scene.get('target_id') if exclusion_state in ('selected', 'held') else None,
            'excluded_instance_id': next(iter(published_scene.get('excluded_object_ids', ())), None),
            'camera_ids': sorted(observation['views']),
            'observed_instance_ids': [item['id'] for item in observation['objects']],
            'table_cache': copy.deepcopy(table_cache),
            'object_layers': copy.deepcopy(self.spatial_memory.scene.get('object_layers', {})),
            'coverage': copy.deepcopy(self.spatial_memory.scene.get('coverage', {})),
            'mapping_strategy': copy.deepcopy(self.spatial_memory.scene.get('mapping_strategy', {})),
            'association_unresolved': copy.deepcopy(observation.get('mapping_unresolved', []))}
        table_model = self.spatial_memory.scene.get('table')
        if observation.get("demo_tables") and table_cache.get("table_revision"):
            if table_cache.get('primary_table_id') in table_cache.get('retained_table_ids', ()):
                # The release frame measures the landing. Its fit did not replace the collision table.
                frozen = context.get('frozen_table')
                if frozen is not None:
                    context['frozen_table'] = {**frozen, 'table_revision': table_cache['table_revision']}
            else:
                context["frozen_table"] = copy.deepcopy(observation["table"]) | {
                    "table_revision": table_cache["table_revision"],
                    "source_observation_id": table_cache["source_observation_id"],
                    "source": "initial_objects_ransac_table"}
                observation["table"] = copy.deepcopy(context["frozen_table"])
        elif table_model and table_cache.get('table_revision') and not observation.get('collision_parent'):
            context['frozen_table'] = copy.deepcopy(observation['table']) | {
                'position': [*table_model['pose'][:2], table_cache['measured_height_m']],
                'size': [*table_model['dims'][:2], .006],
                'surface_height_m': table_cache['measured_height_m'],
                'table_revision': table_cache['table_revision'],
                'initial_head_observation_id': table_cache['initial_head_observation_id'],
                'source': 'initial_head_measured_ransac_plane'}
            observation['table'] = copy.deepcopy(context['frozen_table'])
        if exclusion_state != 'observation':
            context.pop('pending_transfer', None)
            self.state['facts']['transfer_pending'] = False
        complete = not self.spatial_memory.refresh_required
        self.state['facts'].update(scene_available=complete,
                                  collision_map_initialized=self.spatial_memory.initialized,
                                  observation_map_ready=(complete and exclusion_state == 'observation'
                                      and published_scene['mapping_strategy']['requested_scope'] == 'global'),
                                  scene_ready=complete and exclusion_state != 'observation')
        for name in ("plan", "place_plan", "place_plan_observation_id"):
            context.pop(name, None)
        self.state["facts"].update(grasp_plan_ready=False, place_plan_ready=False)
        if replacing_scene and not context.get("holding"):
            if context.get('grasps_observation_id') != observation['observation_id']:
                context.pop('generated_grasps', None)
                context.pop('grasps', None)
                context.pop('grasp_sampling_input', None)
                self.state['facts'].update(grasp_candidates_generated=False, grasps_ready=False)
            bound_arm = self.task_progress.bound_arm() if self.task_progress else None
            self.state["facts"].update(arms_evaluated=False, arm_selected=bound_arm is not None)
            self.state.update(arm=bound_arm, planning_attempts=[])
        if not complete:
            coverage = self.spatial_memory.scene.get('coverage', {})
            missing = coverage.get('missing_entity_ids', [])
            stale = coverage.get('stale_entity_ids', [])
            return {**self.spatial_memory.scene, 'success': False, 'status': 'unknown',
                    'reason': 'collision_objects_incomplete', 'details': {
                        'component': 'perception_mapping', 'observation_id': observation['observation_id'],
                        'missing_entity_ids': missing, 'stale_entity_ids': stale,
                        'diagnostic_checks': [{'name': 'current_objects_geometry',
                            'question': '所有未退役物体记录实体是否具有当前有效的实测碰撞层？',
                            'status': 'unknown', 'actual': {'missing': missing, 'stale': stale},
                            'expected': {'missing': [], 'stale': []}}],
                        'sam3_queries': [{key: query[key] for key in
                            ('camera_id', 'prompt', 'candidate_count', 'candidate_scores', 'status') if key in query}
                            for query in observation.get('sam3_queries', [])]}}
        return self.spatial_memory.scene

    @staticmethod
    def offset_pose(pose, axis, distance, in_tool_frame):
        result = np.asarray(pose, dtype=float).copy()
        offset = np.eye(3)["xyz".index(axis)] * distance
        if in_tool_frame:
            offset = result[:3, :3] @ offset
        result[:3, 3] += offset
        return result.tolist()

    async def execution_stage(self, context, stage, function, *args, **kwargs):
        self.check_generation()
        skill = self.state["current_step"]["skill"]
        self.state["current_step"].update(stage=stage, stage_started_at=time.time())
        evidence = {"skill": skill, "stage": stage, "arm": self.state["arm"],
                    "generation": self.state["generation"]}
        self.emit("execution_stage_start", stage, evidence)
        self.check_log()
        started = time.monotonic()
        try:
            result = await function(*args, **kwargs)
            self.check_generation()
        except Exception as error:
            self.emit("execution_stage_error", stage,
                      {**evidence, "error": str(error)[:1000], "details": getattr(error, "details", {}),
                         "duration_s": time.monotonic() - started})
            raise
        self.emit("execution_stage_complete", stage,
                  {**evidence, "result": result, "duration_s": time.monotonic() - started})
        return result

    async def motor(self, function, *args, **kwargs):
        if function in (self.simulation.execute_trajectory, self.simulation.set_gripper):
            kwargs['execution_settings'] = self.state.get('planning_settings', self.planning_settings.model_dump())
        return await asyncio.to_thread(self.simulation.run_motor, self.motion_epoch,
            function, *args, self.state['generation'], **kwargs)

    async def validate_motion(self, context, phase, command, binding=None, *, measured_observation=None, **kwargs):
        measured = self.measured_state(context, motion_only=True) if measured_observation is None else measured_observation
        observation = {key: measured[key] for key in ('observation_id', 'generation', 'arms', 'feedback_time') if key in measured}
        scene = self.spatial_memory.motion_binding
        if binding is not None:
            expected = {'arm': self.state['arm'], 'instance_id': self.state['target_id'],
                        'generation': self.state['generation'], 'scene_token': self.spatial_memory.motion_binding['scene_token'],
                        'owner_id': self.run_id}
            if any(binding.get(key) != value for key, value in expected.items()):
                raise ValueError('holding_binding_mismatch')
            holding = context.get('holding')
            if phase == 'retreat' and holding is None:
                if not (self.state['facts'].get('attached') and context.get('release_feedback_sample')
                        and binding == context['place_plan']['carrying_binding']
                        and context['release_binding']['target_id'] == binding['instance_id']):
                    raise ValueError('place_retreat_attachment_changed')
            elif not holding or not holding.get('verified'):
                raise ValueError('carrying_requires_grasp_verification')
        return await self.call_algorithm(
            self.algorithms.validate_execution, observation, self.state["arm"],
            scene, phase, command, binding,
            planning_settings=context["planning_settings"], **kwargs)

    def prepare_command(self, command, *, feedback=None):
        positions = np.asarray(command["positions_rad"], dtype=float)
        feedback = self.simulation.robot_snapshot() if feedback is None else feedback
        current = np.asarray(feedback["arms"][self.state["arm"]]["joints_rad"])
        if positions.ndim != 2 or positions.shape[1] != 7 or not len(positions) or not np.isfinite(positions).all():
            raise ValueError("execution_requires_finite_joint_commands")
        if not joint_feedback_matches(current, positions[0]):
            raise TrajectoryStartError(self.state["arm"], current, positions[0], feedback)
        return connect_measured_start(command, current)

    async def open_gripper(self, context, **kwargs):
        return await self.motor(self.simulation.set_gripper, self.state['arm'], False, **kwargs)

    async def _dispatch_transfer(self, context, kind, motion_id, phases, binding, checks):
        from ..robot.motion_sequence import build_sequence
        arm = self.state['arm']
        planned = context['plan' if kind == 'grasp' else 'place_plan']
        self.require_plan_binding(context, planned)
        await self.verify_scene(context)
        fresh = self.measured_state(context, motion_only=True)
        checked_start = np.asarray(phases['approach']['positions_rad'][0])
        measured = np.asarray(fresh['arms'][arm]['joints_rad'])
        if kind == 'grasp' or not joint_feedback_matches(measured, checked_start):
            command = self.prepare_command(planned['phases']['approach'], feedback=fresh)
            options = {'contact_goal_pose_world': planned['T_world_tcp'],
                       'previous_check': planned.get('command_checks', {}).get('approach')} if kind == 'grasp' else {}
            checks['approach'] = await self.validate_motion(context,
                'approach_grasp' if kind == 'grasp' else 'approach', command, binding,
                measured_observation=fresh, **options)
            phases['approach'] = command
        # End the first arm motion at contact. Closing the jaw can change the next measured start.
        sequence = build_sequence(phases, ('approach', kind), gripper_events={}, gripper_transition_s=0.)
        try:
            executed = await self.execution_stage(context, kind + '_sequence', self.motor,
                self.simulation.execute_trajectory, arm, sequence['positions_rad'], phases['approach']['dt'],
                times_s=sequence['times_s'], gripper_events=sequence['events'], motion_id=motion_id)
            if kind == 'grasp':
                await self.verify_scene(context)
                from ..planning.tcp_orientation import tcp_axis_check, tcp_pose_limits
                from ..planning.services import AlgorithmError
                from ..robot.kinematics import robot_tcp

                measured_arms = self.measured_state(context, motion_only=True)['arms']
                current = measured_arms[arm]
                arrival = joint_endpoint_evidence(current.get('joints_rad'), phases['grasp']['positions_rad'][-1])
                if not arrival['reached']:
                    raise AlgorithmError('Grasp endpoint joints exceed the arrival tolerance',
                                         code='grasp_endpoint_not_reached', details=arrival)
                checks['measured_grasp_joints'] = arrival
                limits = tcp_pose_limits(PlanningSettings.model_validate(context['planning_settings']))
                attitude = tcp_axis_check(robot_tcp(measured_arms, arm), arm, limits)
                checks['measured_grasp_axes'] = {**attitude, 'limits_deg': limits, 'source': 'joint_feedback_fk'}
                if attitude['exceeded']:
                    raise AlgorithmError('Measured grasp attitude exceeds the configured limit before closing',
                                         code='grasp_tcp_axis_limit', details=checks['measured_grasp_axes'])
                closing = await self.execution_stage(context, 'grasp_close', self.motor,
                    self.simulation.execute_trajectory, arm, [current['joints_rad']], phases['grasp']['dt'],
                    times_s=[0.], gripper_events=[{'phase': 'grasp', 'closed': True, 'time_s': 0.}], motion_id=motion_id)
                for event in closing['gripper_events']:
                    event['time_s'] += sequence['times_s'][-1]
                closing['duration_s'] += executed['duration_s']
                closing['execution_steps'] = executed['execution_steps'] + closing['execution_steps']
                executed = closing
        except Exception as error:
            if kind == 'grasp' and (getattr(error, 'details', {}) or {}).get('dispatched') is not False:
                try:
                    generation = self.simulation.robot_snapshot(include_tcp=False)['generation']
                except Exception as feedback_error:
                    error.add_note(f'Grasp failure feedback unavailable: {feedback_error}')
                    generation = None
                if generation == self.state['generation']:
                    details = getattr(error, 'details', {}) or {}
                    self.record_motion_receipt(context, 'grasp_execution_unconfirmed', {
                        'source': 'grasp_dispatch_unconfirmed', 'reason': str(error)[:500],
                        'execution_id': details.get('execution_id'), 'segment_index': details.get('segment_index'),
                        'wait_kind': (details.get('error_details') or {}).get('wait_kind'),
                        'meaning': 'The previous support must be observed again.'})
            raise

        if kind == 'place':
            return await self._release_and_retreat(context, motion_id, phases['retreat'], binding, checks, executed)
        try:
            return await self._depart_after_gripper(context, motion_id, 'lift', phases['lift'], checks, executed)
        except Exception as error:
            if (getattr(error, 'details', {}) or {}).get('stage') == 'gripper_departure':
                sample = executed.get('execution', {}).get('grippers', {}).get('arms', {}).get(arm, {})
                error.details['closed_sample'] = {key: sample.get(key) for key in
                    ('state_code', 'state_name', 'position_counts', 'measured_at_mono_us')}
            try:
                self.record_motion_receipt(context, 'grasp_execution_unconfirmed', {
                    'source': 'grasp_closed_before_lift_failure', 'reason': str(error)[:500]})
            except Exception as receipt_error:
                error.add_note(f'Grasp contact record: {receipt_error}')
            raise

    async def _depart_after_gripper(self, context, motion_id, phase, planned, checks, preceding, *, binding=None):
        arm = self.state['arm']
        measured = self.measured_state(context, motion_only=True)
        command = self.prepare_command(planned, feedback=measured)
        hold = context['planning_settings']['post_gripper_hold_s']
        positions = command['positions_rad']
        if hold > 0.:
            hold_ticks = int(np.ceil(hold / command['dt'] - 1e-9))
            positions = [positions[0]] * hold_ticks + positions
            command = {**command, 'positions_rad': positions}
        times = (np.arange(len(positions)) * command['dt']).tolist()
        checks[phase] = await self.validate_motion(context, 'grasp_lift' if phase == 'lift' else 'retreat',
            command, binding, measured_observation=measured, previous_check=checks.get(phase))
        result = await self.execution_stage(context, 'grasp_lift' if phase == 'lift' else 'place_retreat',
            self.motor, self.simulation.execute_trajectory, arm, positions, command['dt'],
            times_s=times, motion_id=motion_id)
        result['gripper_events'] = preceding['gripper_events']
        result['execution_steps'] = preceding['execution_steps'] + result['execution_steps']
        result['duration_s'] += preceding['duration_s']
        return result

    async def _release_and_retreat(self, context, motion_id, planned_retreat, binding, checks, transport):
        from ..scene.occupancy import record_release_opening
        from ..planning.place.release_pose import release_endpoint_evidence
        from ..planning.services import AlgorithmError

        arm = self.state['arm']
        self.require_plan_binding(context, context['place_plan'])
        await self.verify_scene(context)
        measured = self.measured_state(context, motion_only=True)
        current = measured['arms'][arm]
        endpoint = release_endpoint_evidence(context['place_plan'], context['holding'], current)
        if not endpoint['at_release_goal']:
            raise AlgorithmError('release_endpoint_not_reached', code='release_endpoint_not_reached', details=endpoint)
        checks['measured_release_joints'] = endpoint['joint_arrival']
        checks['measured_release_axes'] = endpoint['tcp_axis_check']
        if checks['measured_release_axes']['exceeded']:
            raise AlgorithmError('Measured release TCP exceeds the carrying arm orientation limits before opening',
                                 code='place_tcp_axis_limit', details=checks['measured_release_axes'])
        opened = current['gripper_limits_rad'][0]
        checks['release_collision_check'] = await self.validate_motion(context, 'open',
            {'positions_rad': [current['joints_rad']], 'dt': planned_retreat['dt']},
            binding, measured_observation=measured, gripper_end_position_rad=opened, retain_attachment_after_open=True,
            previous_check=checks.get('release_collision_check'))
        try:
            opening = await self.execution_stage(context, 'place_open', self.motor,
                self.simulation.execute_trajectory, arm, [current['joints_rad']], planned_retreat['dt'],
                times_s=[0.], gripper_events=[{'phase': 'place', 'closed': False, 'time_s': 0.}], motion_id=motion_id)
        except Exception as error:
            try:
                record_release_opening(self, context, getattr(error, 'executed_gripper_events', ()),
                                       checks['release_collision_check'])
            except Exception as receipt_error:
                error.add_note(f'Gripper event receipt: {receipt_error}')
            raise
        if not record_release_opening(self, context, opening['gripper_events'], checks['release_collision_check']):
            raise ValueError('measured_opening_at_release_goal_unconfirmed')
        result = await self._depart_after_gripper(context, motion_id, 'retreat', planned_retreat, checks, opening,
                                                  binding=binding)
        detached = await self.execution_stage(context, 'place_detach', self.call_algorithm, self.algorithms.detach_carrying)
        if detached.get('ok') is not True or detached.get('attached') is not False:
            raise ValueError('place_retreat_detach_unconfirmed')
        self.state['facts']['attached'] = False
        checks['detach_after_retreat'] = detached
        result['transport_before_release'] = transport
        result['duration_s'] += transport['duration_s']
        return result

    async def capture_holding_reference(self, context, grasp_feedback, source_observation):
        arm, target = self.state["arm"], self.state["target_id"]
        plan = context['plan']
        selected_tcp = plan['T_world_tcp']
        observation = {**source_observation, 'arms': grasp_feedback['arms'], 'feedback_time': grasp_feedback['time']}
        binding = carrying_binding(observation, target, arm, self.spatial_memory.scene,
                                   owner_id=self.run_id, grasp_tcp=selected_tcp, candidate_index=plan['candidate_index'])
        binding.update(PlanningSettings.model_validate(context["planning_settings"]).attachment.model_dump())
        source = observed_object(observation, target)
        context["holding"] = {**binding, "state": "provisional", "verified": False, "attached": False,
                              "source_attributes": {"kind": source["kind"], "color": source["color"], "position": "any"},
                              "gripper_joint_positions_rad": {
                                  side: state["gripper_position_rad"] for side, state in observation["arms"].items()},
                              "observation": held_height_observation(source_observation, self.state['target_id']),
                              "grasp_support_reference": copy.deepcopy(plan['grasp_support_reference'])}
        from ..robot.frames import TOOL_PROFILE

        context['holding']['grasp_support_reference'].update(arm=arm,
            tool_profile_revision=TOOL_PROFILE['revision'], reference_phase='planner_selected_grasp',
            candidate_index=plan['candidate_index'], grasp_pose_source='selected_planned_gripper_front',
            feedback_id=f"feedback-{observation['generation']}-{observation['feedback_time']}",
            feedback_time=observation['feedback_time'])
        self.holding_state = copy.deepcopy(context["holding"])
        return {"source": "selected_planned_gripper_front", "observation_id": observation["observation_id"],
                "candidate_index": plan["candidate_index"], "selected_grasp_tcp": selected_tcp, "holding_verified": False}

    async def sample_gripper(self, context, arm, after_time, checkpoint):
        from ..robot_skills.grasp_verification import gripper_feedback_state

        epoch = self.observation_epoch
        single = context.get('single_transfer') is True
        key = (checkpoint, self.state['generation'], arm, after_time)
        if single:
            if checkpoint != 'verify_grasp':
                raise ValueError('single_transfer_gripper_capture_not_authorized')
            samples = context.setdefault('transfer_gripper_samples', {})
            if key in samples:
                if samples[key] is None or samples[key][0] != epoch:
                    raise ValueError('transfer_gripper_sample_unavailable')
                return samples[key][1]
            samples[key] = None
        capture = await asyncio.to_thread(self.simulation.gripper_verification_sample,
                                          arm, self.state['generation'], after_time)
        self.check_generation()
        if (epoch != self.observation_epoch or capture['generation'] != self.state['generation']
                or capture.get('arm') != arm):
            raise ValueError('gripper_verification_binding_changed')
        if single:
            samples[key] = (epoch, capture)
        self.emit('gripper_verification_feedback', checkpoint, {
            **gripper_feedback_state(capture, arm), 'feedback_id': capture['feedback_id'],
            'source': capture['source'], 'camera_ids': list(capture.get('views', {})),
            'wrist_error': capture.get('wrist_error')})
        if capture.get('views'):
            self.record_observation(capture, checkpoint)
        return capture

    async def verify_grasp(self, context):
        from ..robot_skills.grasp_verification import (
            gripper_feedback_state,
            inherit_grasp_identity,
        )
        from ..robot.errors import BaseFeedbackError
        from ..orchestration.visual_api import VisualDecisionError

        if context.get('grasp_execution', {}).get('completed') is not True:
            raise ValueError('grasp_verification_requires_completed_sequence')
        target, arm = self.state['target_id'], self.state['arm']
        after = context['grasp_execution']['completed_feedback_time_s']
        capture = await self.sample_gripper(context, arm, after, 'verify_grasp')
        context['grasp_verification_sample'] = capture
        measured = gripper_feedback_state(capture, arm)['measured']
        position = measured.get('position_state')
        if position is None:
            raise BaseFeedbackError('current_jaw_feedback_missing')
        if position == 'fully_closed':
            if not capture.get('views'):
                raise BaseFeedbackError('executing_wrist_capture_missing')
            try:
                holding_judgment = await self._judge_grasp(capture, arm)
            except VisualDecisionError as error:
                holding_judgment = {
                    'judgments': {'object_held': {'status': 'unknown', 'reason': 'visual_request_failed'}},
                    'evidence': {'source': 'openai_decisions', **copy.deepcopy(error.evidence), 'error': str(error)}}
        else:
            held = 'unknown' if position == 'fully_open' else 'yes'
            holding_judgment = {'judgments': {'object_held': {'status': held}},
                'evidence': {'source': 'tianji_base', 'observation_id': capture['observation_id'],
                             'model_called': False, 'position_counts': measured['position_counts']}}
        judgment = holding_judgment['judgments']['object_held']
        presence = ({'held': 'yes', 'empty': 'no'}.get(judgment.get('value'), 'unknown')
                    if position == 'fully_closed' else judgment['status'])
        source = holding_judgment['evidence']['source']
        presence_evidence = {'status': presence, 'position_counts': measured['position_counts'],
            'rule': 'executing_wrist_decision' if position == 'fully_closed' else 'measured_gripper_opening',
            'source': source,
            'observation_id': capture['observation_id']}
        identity_binding = None
        state = 'empty' if presence == 'no' else 'unknown'
        if presence == 'yes':
            try:
                identity_binding = inherit_grasp_identity(context['holding'], context['grasp_execution'], capture,
                    target_id=target, arm=arm, owner_id=self.run_id, motion_epoch=self.motion_epoch,
                    action_epoch=self.observation_epoch)
            except ValueError as error:
                identity_binding = {'source': 'continuous_grasp_execution', 'status': 'unknown',
                                    'reason': str(error), 'outcome': 'unknown', 'visual_identity_verified': False}
            else:
                state = 'held'
        answer = {'held': 'yes', 'empty': 'no'}.get(state, 'unknown')
        reason = None
        if position == 'fully_open':
            reason = 'gripper_unexpected_open_after_lift'
        elif state == 'empty':
            reason = 'gripper_grasp_empty'
        elif state == 'unknown':
            reason = (identity_binding or {}).get('reason') or capture.get('wrist_error') or 'visual_grasp_unknown'
        result = {'success': answer == 'yes', 'status': 'held' if answer == 'yes' else answer,
            'source': 'gripper_holding_and_execution_identity',
            'visual_evidence': {'source': presence_evidence['source'], 'observation_id': capture['observation_id'],
                'generation': capture['generation'], 'image_input': 'executing_wrist_rgb' if position == 'fully_closed' else None,
                'grasp_execution': copy.deepcopy(context['grasp_execution'])},
            'reason': reason,
            'observation_id': capture['observation_id'],
            'feedback_id': f"feedback-{capture['generation']}-{capture['time']}",
            'feedback_time': capture['time'], 'target_id': target, 'arm': arm,
            'generation': capture['generation'], 'action_epoch': self.observation_epoch,
            'invocation_id': self.state['current_step']['invocation_id']}
        result['holding_judgment'] = holding_judgment
        result['identity_binding'] = identity_binding
        result['target_identity_outcome'] = identity_binding['outcome'] if identity_binding else 'not_checked'
        result['verification_steps'] = {'holding_presence': presence, 'target_identity': result['target_identity_outcome']}
        result['grasp_state'] = state
        result['holding_presence'] = presence_evidence
        context['grasp_verification'] = result
        self.state['facts']['grasp_evidence_pending'] = False
        holding = context['holding']
        holding.update(state=state, verified=result['success'], verification=copy.deepcopy(result))
        if result['success']:
            holding.update(state='held', observation=held_height_observation(context['observation'], holding['instance_id']))
            self.state['facts'].update(grasp_held=True)
            self.holding_state = copy.deepcopy(holding)
            result['attachment'] = await self.prepare_attachment(context)
        else:
            holding['reason'] = result['reason']
            self.state['facts'].update(grasp_held=False, grasp_verified=False)
        self.holding_state = copy.deepcopy(holding)
        return result

    async def prepare_attachment(self, context, observation=None):
        """Prepare the carrying collision model after an independent grasp verdict."""
        holding = context['holding']
        if any(holding.get(key) != value for key, value in {
                'arm': self.state['arm'], 'instance_id': self.state['target_id'],
                'owner_id': self.run_id, 'generation': self.state['generation']}.items()):
            raise ValueError('attachment_holding_binding_mismatch')
        if not holding.get('verified'):
            raise ValueError('attachment_requires_verified_holding')
        observation = self.measured_state(context) if observation is None else observation
        self.check_generation()
        scene = self.spatial_memory.scene
        restore_legacy_grasp_binding(holding, scene)
        prepared = holding.get('attachment_evidence', {})
        expected = {'arm': self.state['arm'], 'instance_id': self.state['target_id'],
                    'carrying_owner_id': self.run_id, 'generation': scene['generation'],
                    'observation_id': scene['observation_id'], 'scene_token': scene['scene_token']}
        if holding.get('attached') and all(prepared.get(key) == value for key, value in expected.items()):
            selected_grasp_pose(holding, attached=True)
            return prepared
        holding['attached'] = False
        self.holding_state = copy.deepcopy(holding)
        self.state['facts']['attached'] = False
        prepared = await self.call_algorithm(self.algorithms.prepare_carrying, observation,
                                             self.state['arm'], scene, holding,
                                             planning_settings=context["planning_settings"])
        if prepared.get("attached") is not True:
            raise ValueError("attachment_preparation_failed")
        holding.update(attached=True, attachment_evidence=prepared, scene_token=self.spatial_memory.scene["scene_token"])
        from ..memory.contracts import ObjectOperation

        self.record_object_operation(context, ObjectOperation(entity_id=self.state['target_id'],
            event_key=self.run_id + ':' + holding['verification']['feedback_id'] + ':grasp_verified',
            kind='grasp_verified', current_region=None, observed_support=None,
            transport_status='held', evidence={'source': 'verified_holding_execution_identity_and_attachment',
                'identity_binding': copy.deepcopy(holding['verification']['identity_binding']),
                'holding_presence': copy.deepcopy(holding['verification']['holding_presence']),
                'candidate_index': holding['grasp_support_reference']['candidate_index'],
                'grasp_pose_source': holding['grasp_support_reference']['grasp_pose_source'],
                'T_world_grasp_tcp': copy.deepcopy(holding['grasp_support_reference']['T_world_tcp_at_grasp']),
                'arm': self.state['arm'], 'feedback_id': holding['verification']['feedback_id'],
                'observation_id': holding['verification']['observation_id'], 'scene_token': prepared['scene_token']}))
        self.spatial_memory.accept_attachment(self.state['target_id'], prepared)
        self.holding_state = copy.deepcopy(holding)
        self.state["facts"].update(attached=True, scene_ready=not self.spatial_memory.refresh_required)
        self.state["collision_model"] = {"gripper": "actual_feedback", "attached": True,
                                          "prepare_wall_ms": prepared.get("prepare_wall_ms")}
        return prepared

    def motion_plan_binding(self, context, *, observation=None):
        from ..task_graph.manipulation import MotionPlanBinding

        return MotionPlanBinding.capture(target_id=self.state['target_id'],
            destination_id=self.state['destination_id'], arm=self.state['arm'],
            observation=context['observation'] if observation is None else observation,
            scene=self.spatial_memory.motion_binding, planning_settings=context['planning_settings'])

    def require_plan_binding(self, context, plan):
        from ..task_graph.manipulation import MotionPlanBinding

        MotionPlanBinding.model_validate(plan['input_binding']).require_current(self.motion_plan_binding(context))

    def record_object_operation(self, context, operation):
        """Accept a typed physical receipt; the controller adds durable storage."""
        self.object_memory.record_operation(operation)

    def record_motion_receipt(self, context, kind, evidence):
        from ..memory.contracts import ObjectMotionReceipt, ObjectOperation

        feedback = self.simulation.robot_snapshot()
        self.check_generation()
        receipt = ObjectMotionReceipt(entity_id=self.state['target_id'], kind=kind,
            arm=self.state['arm'], generation=feedback['generation'],
            feedback_time_s=feedback['time'], evidence=evidence)
        # Contact may have moved the object even when execution stopped before lift.
        changes = ({'current_region': None, 'confirmed_observation_id': None,
                    'observed_support': None, 'transport_status': 'position_unconfirmed'}
                   if kind in ('lift_started', 'grasp_execution_unconfirmed') else {})
        operation = ObjectOperation(entity_id=receipt.entity_id,
            event_key=self.run_id + ':' + self.state['current_step']['invocation_id'] + ':' + kind,
            kind=kind, **changes, last_motion_receipt=receipt,
            evidence=receipt.model_dump(mode='json'))
        self.record_object_operation(context, operation)

    async def close_transfer_motion(self, error=None):
        if self._transfer_motion is None:
            return
        _, _, scope = self._transfer_motion
        self._transfer_motion = None
        if error is None:
            await scope.__aexit__(None, None, None)
        else:
            await scope.__aexit__(type(error), error, error.__traceback__)

    @asynccontextmanager
    async def _transfer_phase(self, phase):
        from ..robot.errors import StaleCommandError

        arm = self.state['arm']
        generation = self.state['generation']
        binding = (self.run_id, generation, self.motion_epoch, arm, self.state['target_id'])
        if phase == 'grasp':
            if self._transfer_motion is not None:
                raise StaleCommandError('grasp_place_motion_already_open')
            scope = self.simulation.motion_scope([arm], 'grasp', generation, self.motion_epoch)
            motion_id = await scope.__aenter__()
            self._transfer_motion = (binding, motion_id, scope)
        elif self._transfer_motion is None or self._transfer_motion[0] != binding:
            raise StaleCommandError('grasp_place_motion_owner_changed')
        try:
            yield self._transfer_motion[1]
        except BaseException as error:
            await self.close_transfer_motion(error)
            raise
        if phase == 'place' or not self.state['facts'].get('needs_place'):
            await self.close_transfer_motion()

    async def execute_grasp(self, context):
        arm, plan = self.state['arm'], context['plan']
        self.require_plan_binding(context, plan)
        await self.verify_scene(context)
        context['execution_started'] = True
        async with self._transfer_phase('grasp') as motion_id:
            await self.execution_stage(context, 'open_gripper', self.open_gripper, context, motion_id=motion_id)
            feedback = self.measured_state(context)
            phases = copy.deepcopy(plan['phases'])
            checks = {}
            checking = {key: feedback[key] for key in ('generation', 'observation_id', 'feedback_time')}
            checking['arms'] = copy.deepcopy(feedback['arms'])
            # Grasp and lift start at planned phase boundaries. The approach starts at the live arm.
            checking['arms'][arm]['joints_rad'] = phases['approach']['positions_rad'][-1]
            checks['grasp'] = await self.validate_motion(context, 'grasp', phases['grasp'],
                measured_observation=checking, contact_goal_pose_world=plan['T_world_tcp'],
                previous_check=plan.get('command_checks', {}).get('grasp'))
            checking['arms'][arm]['joints_rad'] = phases['grasp']['positions_rad'][-1]
            checks['lift'] = await self.validate_motion(context, 'grasp_lift', phases['lift'],
                measured_observation=checking,
                previous_check=plan.get('command_checks', {}).get('lift'))
            self.holding_state = {'owner_id': self.run_id, 'generation': self.state['generation'],
                'arm': arm, 'instance_id': self.state['target_id'], 'state': 'provisional',
                'verified': False, 'attached': False, 'reason': 'continuous_grasp_in_progress'}
            executed = await self._dispatch_transfer(context, 'grasp', motion_id, phases, None, checks)
            self.record_motion_receipt(context, 'lift_started', {
                'source': 'completed_grasp_sequence', 'meaning': 'Lift executed. Confirm holding before attaching.'})
        closed_at = next(event['feedback'] for event in executed['gripper_events'] if event['closed'])
        await self.capture_holding_reference(context, closed_at, feedback)
        result = {'arm': arm, 'motion_id': motion_id, 'candidate_index': plan.get('candidate_index'),
            'stages': {'continuous_sequence': executed}, 'command_checks': checks,
            'lift_carried_collision_checked': checks['lift'].get('lift_carried_collision_checked', False),
            'lift_gripper_geometry': checks['lift']['gripper_configuration_source'],
            'attachment_stage': 'after_lift_and_holding_verification',
            'holding_verification_required': True}
        completed = self.simulation.robot_snapshot()
        context['grasp_execution'] = {'arm': arm, 'completed': True, 'target_id': self.state['target_id'],
            'owner_id': self.run_id, 'motion_epoch': self.motion_epoch, 'action_epoch': self.observation_epoch,
            'observation_id': context['holding']['observation_id'],
            'scene_token': context['holding']['scene_token'],
            'completed_feedback_time_s': completed['time'],
            'generation': executed['generation'], 'duration_s': executed['duration_s']}
        return result

    async def _checked_place(self, context, motion_id):
        from ..planning.place.containers import release_mode

        plan = context['place_plan']
        arm = self.state['arm']
        self.require_plan_binding(context, plan)
        mode = release_mode(plan['placement_request'])
        if mode != plan['goal']['release_reference']['release_mode']:
            raise ValueError('placement_release_mode_changed')
        if set(plan['phases']) != {'approach', 'place', 'retreat'}:
            raise ValueError('place_requires_three_phases')
        await self.verify_scene(context)
        holding = context['holding']
        if not holding.get('attached') or not holding.get('verified'):
            raise ValueError('place_requires_verified_grasp_and_attachment')
        if not np.array_equal(holding['points_tool_m'], plan['holding_reference']):
            raise ValueError('holding_geometry_changed_since_place_plan')
        binding = copy.deepcopy(plan['carrying_binding'])
        checking = self.measured_state(context, motion_only=True)
        phases = copy.deepcopy(plan['phases'])
        phases['approach'] = self.prepare_command(phases['approach'], feedback=checking)
        checks = {}
        for phase in ('approach', 'place'):
            checks[phase] = await self.validate_motion(context, phase, phases[phase], binding,
                measured_observation=checking, previous_check=plan.get('command_checks', {}).get(phase))
            checking['arms'][arm]['joints_rad'] = phases[phase]['positions_rad'][-1]
        open_position = checking['arms'][arm]['gripper_limits_rad'][0]
        checks['release_collision_check'] = await self.validate_motion(context, 'open',
            {'positions_rad': [checking['arms'][arm]['joints_rad']], 'dt': phases['place']['dt']},
            binding, measured_observation=checking, gripper_end_position_rad=open_position, retain_attachment_after_open=True,
            previous_check=plan.get('command_checks', {}).get('release_collision_check'))
        checking['arms'][arm].update(gripper_position_rad=open_position, gripper_pose_source='planned_open_for_collision_check')
        checks['retreat'] = await self.validate_motion(context, 'retreat', phases['retreat'], binding,
            measured_observation=checking, previous_check=plan.get('command_checks', {}).get('retreat'))
        context.pop('release_opening_feedback', None)
        executed = await self._dispatch_transfer(context, 'place', motion_id, phases, binding, checks)
        return executed, checks

    async def execute_place(self, context):
        arm = self.state['arm']
        async with self._transfer_phase('place') as motion_id:
            executed, checks = await self._checked_place(context, motion_id)
        self.spatial_memory.invalidate([self.state['target_id']])
        self.state['facts'].update(scene_available=False, scene_ready=False, observation_map_ready=False)
        completed = self.simulation.robot_snapshot()
        self.check_generation()
        context['place_retreat_feedback'] = {key: completed[key] for key in ('generation', 'session_id', 'time')}
        return {'arm': arm, 'motion_id': motion_id, 'released': True, 'release_commanded': True,
            'stages': {**checks, 'continuous_sequence': executed},
            'completed_feedback': {key: completed[key] for key in ('generation', 'time')}}


    async def dispatch_observation_path(self, context, scene, plan, stage, *, arrival_tolerance_deg=None,
                                        moving_arms=('A', 'B'), goals=None, **validation):
        paths = {arm: np.asarray(plan['paths'][arm], dtype=float) for arm in ('A', 'B')}
        if len(paths['A']) != len(paths['B']):
            raise ValueError('dual_trajectory_sample_counts_differ')
        goals = goals or observation_poses(context['planning_settings'])
        fixed_goals = {a: goal for a, goal in goals.items() if a not in moving_arms}
        async with self.simulation.motion_scope(list(moving_arms), 'observe', self.state['generation'],
                                                self.motion_epoch) as motion_id:
            measured = self.measured_state(context)
            checked = {}
            for arm, path in paths.items():
                start = measured['arms'][arm]['joints_rad']
                if not joint_feedback_matches(start, path[0]):
                    raise TrajectoryStartError(arm, start, path[0], measured)
                if arm in fixed_goals:
                    if not near_observation_goal(measured, fixed_goals):
                        raise ValueError('stationary_arm_left_observation_tolerance')
                    path = np.broadcast_to(start, path.shape)
                sampled = controller_points(path, plan['dt'])
                command = connect_measured_start({'positions_rad': sampled, 'dt': CONTROLLER_DT_S},
                                                 np.asarray(start, dtype=float))
                checked[arm] = np.asarray(command['positions_rad']).tolist()
            # Both original paths must begin on the same tick. Hold the shorter
            # connector at its measured start, then validate the actual command.
            count = max(map(len, checked.values()))
            for arm, points in checked.items():
                checked[arm] = [points[0]] * (count - len(points)) + points
            await self.call_algorithm(self.algorithms.validate_dual_observation, measured, scene, checked,
                                      planning_settings=context['planning_settings'], **validation)
            await self.verify_scene(context)
            if len(moving_arms) == 1:
                arm = moving_arms[0]
                fresh = self.simulation.joint_feedback(self.state['generation'], refresh=True)
                if not near_observation_goal(fresh, fixed_goals):
                    raise ValueError('stationary_arm_left_observation_tolerance')
                for name in ('A', 'B'):
                    current = fresh['arms'][name]['joints_rad']
                    if not joint_feedback_matches(current, checked[name][0]):
                        raise TrajectoryStartError(name, current, checked[name][0], fresh)
                return await self.execution_stage(context, stage, self.motor,
                    self.simulation.execute_trajectory, arm, checked[arm], CONTROLLER_DT_S,
                    arrival_tolerance_deg=arrival_tolerance_deg, motion_id=motion_id)
            return await self.execution_stage(context, stage, self.motor,
                self.simulation.execute_dual_trajectory, checked, CONTROLLER_DT_S,
                execution_settings=context['planning_settings'], arrival_tolerance_deg=arrival_tolerance_deg, motion_id=motion_id)

    async def move_to_observe(self, context):
        if context.get("holding") or self.holding_state is not None:
            raise ValueError("observation_motion_requires_empty_hands")
        poses = observation_poses(context["planning_settings"])
        original_arm = self.state["arm"]
        results = {}
        try:
            retained_return = context.pop("use_retained_scene_for_return", False)
            observation = context['scene_observation'] if retained_return else context["observation"]
            scene = self.spatial_memory.scene
            if (self.spatial_memory.refresh_required or not retained_return and (
                    scene.get('exclusion_state') != 'observation'
                    or scene.get('observation_id') != observation.get('observation_id'))):
                raise ValueError('observation_motion_requires_current_map')
            if not scene:
                raise ValueError('observation_motion_requires_current_map')
            feedback = self.simulation.joint_feedback(self.state['generation'])
            if feedback.get('active_commands'):
                raise BaseStateError('observation_return_requires_idle_robot')
            already_at_pose = near_observation_goal(feedback, poses)
            moving_arms = ()
            if not already_at_pose:
                measured = self.measured_state(context)
                moving_arms = tuple(arm for arm in ('A', 'B')
                                    if not near_observation_goal(measured, {arm: poses[arm]}))
                already_at_pose = not moving_arms
                if moving_arms:
                    motion_scene = scene | {'return_after_place': retained_return}
                    single = {'moving_arm': moving_arms[0]} if len(moving_arms) == 1 else {}
                    plan = await self.call_algorithm(self.algorithms.plan_dual_observation_motion,
                        measured, motion_scene, poses, planning_settings=context["planning_settings"], **single)
                    results = await self.dispatch_observation_path(context, motion_scene, plan,
                        'observe_pose_' + ''.join(moving_arms), moving_arms=moving_arms,
                        arrival_tolerance_deg=OBSERVATION_RETURN_TOLERANCE_DEG)
            from .recovery_view import finish_observation_return

            movement = {'movements': results, 'moving_arms': list(moving_arms),
                        'already_at_observation_pose': already_at_pose}
            view, _ = await finish_observation_return(
                self, context, poses, movement, target_id=self.state['target_id'])
            # Keep the prior world for collision checks until a complete
            # fresh scene replaces it. It must not authorize manipulation.
            self.spatial_memory.invalidate([])
        finally:
            self.state["arm"] = original_arm
        for key in ("grasps", "plan"):
            context.pop(key, None)
        context['view_evidence'] = {'views_ready': False, 'geometry_analysis_pending': True,
            'reason': 'graph_observe_scene_required_after_movement'}
        context['observation_checkpoint'] = 'geometry_capture_pending'
        self.state["facts"].update(views_ready=False, grasp_view_ready=False, scene_ready=False,
                                  grasp_candidates_generated=False, grasps_ready=False, arms_evaluated=False,
                                  observation_map_ready=False, scene_available=False, geometry_capture_ready=False)
        return {**movement, 'observation_view': view, 'capture_required': True, 'semantic_processing': False}

    async def execute(self, skill, context, arguments=None):
        """Execute one shared primitive; task policy belongs to the registered graph."""
        if skill not in {'identify_target', 'plan_grasp', 'execute_grasp', 'verify_grasp', 'execute_place'}:
            raise ValueError("unknown_skill:" + skill)
        target, arm = self.state["target_id"], self.state["arm"]
        observation = context["observation"]
        if skill == "identify_target":
            target = arguments["target_id"]
            if target in ("missing", "ambiguous"):
                raise ValueError("target_" + target)
            source = observed_object(observation, target)
            if source["kind"] in {'bin', 'marker'}:
                raise ValueError("grasp_target_cannot_be_destination_bin")
            if self.task_progress is not None:
                self.task_progress.select(source)
                self.update_objects_labels(observation)
            self.state["target_id"] = target
            context['view_evidence'] = source_view_evidence(observation, source)
            if context.get('observation_purpose') == 'scene':
                context['view_evidence'].update(views_ready=False, geometry_analysis_pending=True)
            self.state['facts']['views_ready'] = context['view_evidence']['views_ready']
            if self.spatial_memory.scene.get('target_id') != target:
                self.state['facts']['scene_ready'] = False
            context["initial_points_world"] = np.asarray(source["points_world_m"]).copy()
            return {"target_id": target}
        if skill == "plan_grasp":
            await self.verify_scene(context)
            context["plan"] = await self.plan_grasp(observation, target, arm, context)
            return context["plan"]
        if skill == "execute_grasp":
            return await self.execute_grasp(context)
        if skill == "verify_grasp":
            result = await self.verify_grasp(context)
            self.refresh_observation_labels(context)
            if result["success"]:
                self.state["facts"].update(grasp_completed=True, grasp_held=True,
                                          attached=bool(context['holding'].get('attached')))
                for key in ("plan",):
                    context.pop(key, None)
            return result
        if skill == "execute_place":
            return await self.execute_place(context)
