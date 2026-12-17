"""Luna's robot boundary: all observations and physical commands go through Base."""
import asyncio
from contextlib import asynccontextmanager, closing, contextmanager

import hashlib
import json
import queue
import sys
import threading
import time
import uuid
from copy import deepcopy

import numpy as np

from .frames import front_tcp_pose
from .contracts import CAMERA_ROLES, RGBDCaptureIncomplete, detached_capture
from .errors import (JOINT_FEEDBACK_TOLERANCE_DEG, BaseFeedbackError, BaseStateError,
                     StaleCommandError, TrajectoryExecutionError)
from .interfaces import RobotGateway, RobotGeometry, VlaService


@contextmanager
def preserve_motion_failure():
    """A disable error is secondary when the motion has already failed."""
    primary = sys.exception()
    try:
        yield
    except Exception as cleanup_error:
        if primary is None:
            raise
        primary.add_note(f'Motion cleanup: {cleanup_error}')
        if isinstance(getattr(primary, 'details', None), dict):
            primary.details['motion_cleanup_error'] = getattr(cleanup_error, 'details', str(cleanup_error))


class RobotRuntime:
    def __init__(self, gateway: RobotGateway, geometry: RobotGeometry, vla: VlaService):
        self.gateway = gateway
        self.geometry = geometry
        self.vla = vla
        self._vla_generation = None
        self.url = gateway.endpoint
        self._lock = threading.RLock()
        self._motor_lock = threading.Lock()
        self._fk_lock = threading.Lock()
        self._epoch = 0
        self._command_revision = 0
        self._capture = None
        self._fk_key = None
        self._poses = None
        self._cancelled = threading.Event()
        self._prepared_identity = None

    @property
    def world_id(self):
        """Physical identity scope, independent of task cancellation generations."""
        state = self.gateway.robot_snapshot()
        if (state.get('runtime_mode') not in {'real', 'simulation'}
                or not state.get('robot_ip') or not state.get('session_id')):
            return None
        identity = {'endpoint': self.url, 'mode': state['runtime_mode'], 'robot_ip': state['robot_ip']}
        if state.get('world_revision'):
            identity['world_revision'] = state['world_revision']
        else:
            identity['controller_session'] = state['session_id']
        return 'robot-world-v2:' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def start(self):
        self.gateway.start()

    def close(self):
        self._cancelled.set()
        with closing(self.gateway), closing(self.vla):
            self.vla.stop()
            self.release_vla()

    def prepare(self):
        if self.vla.active or self.vla.release_pending:
            raise StaleCommandError('vla_busy')
        self._cancelled.clear()
        result = self.gateway.prepare_observation(cancelled=self._cancelled, progress_records=queue.SimpleQueue())
        self.gateway.refresh()
        state = self.gateway.robot_snapshot()
        self._tool_poses(state['arms'])
        self._prepared_identity = state['geometry_revision'], state['session_id']
        return result

    def _tool_poses(self, arms):
        signature = self.gateway.robot_snapshot().get('kinematics_sha256')
        key = (signature, *(value for arm in ('A', 'B') for value in
                    (*arms[arm]['joints_rad'], arms[arm]['gripper_position_rad'])))
        with self._fk_lock:
            if self._fk_key != key:
                result = self.geometry.query(arms, links=['TCP_Link_L', 'TCP_Link_R'])
                if not signature or result.get('kinematics_sha256') != signature:
                    raise ValueError('base_curobov2fast_kinematic_model_mismatch')
                self._poses = result['link_poses']
                self._fk_key = key
            poses = deepcopy(self._poses)
        for arm, link in (('A', 'TCP_Link_L'), ('B', 'TCP_Link_R')):
            arms[arm]['tcp_mount'] = poses[link]
            arms[arm]['tcp'] = front_tcp_pose(poses[link], arm).tolist()
            arms[arm]['tcp_front'] = arms[arm]['tcp']
            arms[arm]['tcp_frame'] = 'gripper_front_' + arm
            arms[arm]['fk_source'] = 'curobov2fast_v2_fast_0.9.0'
        return arms

    def robot_snapshot(self, *, include_tcp=True, expected_generation=None):
        state = (self.gateway.robot_snapshot() if expected_generation is None
                 else self.joint_feedback(expected_generation))
        if include_tcp and state.get('available') and any(
                'gripper_position_rad' not in state['arms'].get(arm, {}) for arm in ('A', 'B')):
            state = self.gateway.wait_for_gripper_feedback(['A', 'B'], state['generation'])
        if self.vla.active or self.vla.release_pending:
            state.update(ready=False, can_prepare=False, automatic_enable_ready=False)
        if self.vla.active:
            state['active_commands'] = [*state.get('active_commands', ()), 'vla_unpack']
        prepared = self._prepared_identity == (state.get('geometry_revision'), state.get('session_id'))
        state.update(confirmed=bool(prepared and state['ready'] and all(
            'gripper_position_rad' in state['arms'].get(arm, {}) for arm in ('A', 'B'))),
            manifest_revision=state.get('geometry_revision'), command_revision=self._command_revision,
            physics_error=state.get('error'), source='tianji_base')
        if include_tcp and state.get('available'):
            if any('gripper_position_rad' not in state['arms'].get(arm, {}) for arm in ('A', 'B')):
                raise BaseFeedbackError('robot_gripper_feedback_unavailable')
            state['arms'] = self._tool_poses(state['arms'])
            current = self.gateway.robot_snapshot()
            if state['generation'] != current['generation']:
                raise BaseFeedbackError('robot_session_changed_during_fk')
        return state

    def snapshot(self):
        return {**self.robot_snapshot(include_tcp=False), 'geometry_poses': [], 'objects': [],
                'base_url': self.url, 'scene_owner': 'luna'}

    def manifest(self):
        return self.gateway.viewer_manifest()

    def viewer_asset(self, path):
        return self.gateway.viewer_asset(path)

    def recording_job(self, identifier, operation, *, index=None):
        return self.gateway.recording_job(identifier, operation, index=index)

    def recording_views(self, after_sequence=None, recording_id=None):
        return self.gateway.recording_views(after_sequence=after_sequence, recording_id=recording_id)

    def end_recording(self, recording_id):
        return self.gateway.end_recording(recording_id)

    def recording_snapshot(self, known_revision=None):
        state = self.robot_snapshot(include_tcp=False)
        scene = self.gateway.viewer_scene()
        return {**state, 'geometry_poses': [], 'base_scene': scene}

    def collision_snapshot(self):
        from ..planning.grasp.contact import grasp_contact_links
        from .collision import configuration_spheres
        state = self.robot_snapshot(include_tcp=False)
        joints_deg = {arm: np.rad2deg(state['arms'][arm]['joints_rad']).tolist() for arm in ('A', 'B')}
        balls, links = configuration_spheres({'id': 'open_gripper_display',
            'joints_deg': joints_deg,
            'gripper_positions_rad': {'A': 0., 'B': 0.}})
        scene = self.gateway.viewer_configuration(joints_deg, {'A': 0., 'B': 0.})
        self.gateway.check_generation(state['generation'])
        contacts = {arm: grasp_contact_links(arm) for arm in ('A', 'B')}
        spheres = [{'id': f'collision::{i}', 'link': link, 'center_m': sphere[:3].tolist(),
                    'radius_m': float(sphere[3]), 'target_contact_arms': [arm for arm in contacts if link in contacts[arm]]}
                   for i, (sphere, link) in enumerate(zip(balls, links))]
        return {'simulation': {**state, 'geometry_poses': [], 'base_scene': scene}, 'source': 'cuRoboV2-Fast / config/robot/collision.yml',
                'gripper_state': 'open', 'radius_policy': 'original_yaml_plus_link_buffer',
                'sphere_count': len(spheres), 'link_count': len(set(links)), 'spheres': spheres}

    def joint_feedback(self, generation, *, refresh=False):
        """Read the current joint packet for pose checks, including Base's stale-cache recovery."""
        if refresh:
            self.gateway.refresh()
        state = self.gateway.check_generation(generation)
        if any(np.shape(state['arms'].get(arm, {}).get('joints_rad')) != (7,)
               or not np.isfinite(state['arms'][arm]['joints_rad']).all() for arm in ('A', 'B')):
            raise BaseFeedbackError('measured_dual_arm_feedback_unavailable')
        return state

    def recovery_gripper_feedback(self, arms, generation, *, after_time=None):
        """Wait for measured jaw positions from the current Base session."""
        return self.gateway.wait_for_gripper_feedback(arms, generation, after_time=after_time)

    def gripper_verification_sample(self, arm, generation, after_time):
        """Read post-action Base counts. Only a near-closed grasp requires a wrist image."""
        from ..robot_skills.grasp_verification import WRIST_CAMERAS, gripper_feedback_state

        camera = WRIST_CAMERAS[arm]
        if not isinstance(after_time, (int, float)) or not np.isfinite(after_time):
            raise ValueError('verification_action_timestamp_required')
        revision = self._command_revision

        def check_idle():
            state = self.gateway.check_generation(generation)
            if (self._cancelled.is_set() or revision != self._command_revision
                    or state.get('active_commands') or not state.get('session_id')):
                raise BaseFeedbackError('robot_changed_during_gripper_verification')
            return state

        deadline = time.monotonic() + 3.
        while True:
            requested_at = time.perf_counter_ns()
            self.gateway.refresh()
            state = check_idle()
            jaw = state['arms'].get(arm, {})
            stamp = jaw.get('gripper_measured_time_s')
            if type(stamp) in (int, float) and np.isfinite(stamp) and stamp > after_time and 'gripper_position_counts' in jaw:
                break
            if time.monotonic() >= deadline:
                stamp, jaw = state['time'], {}
                break
            self._cancelled.wait(.05)
        packet = {'observation_id': f"gripper-{generation}-{arm}-{state['feedback_id']}-{requested_at}",
            'feedback_id': state['feedback_id'], 'generation': generation, 'session_id': state['session_id'],
            'source': 'gripper_feedback', 'arm': arm, 'command_revision': revision,
            'bridge_instance_id': state['bridge_instance_id'], 'manifest_revision': state['geometry_revision'],
            'active_commands': [], 'captured_monotonic_s': time.monotonic(),
            'time': stamp, 'captured_perf_counter_ns': requested_at, 'arms': {**state['arms'], arm: jaw}}
        position = gripper_feedback_state(packet, arm)['measured'].get('position_state')
        if position is None:
            raise BaseFeedbackError('current_jaw_feedback_missing')
        if position != 'fully_closed':
            return packet
        capture = self.fresh_scene_after(generation, after_time, arm=arm)
        check_idle()
        if (capture['generation'] != generation or capture.get('session_id') != packet['session_id']
                or set(capture['views']) != {camera} or capture.get('active_commands')):
            raise BaseFeedbackError('wrist_verification_binding_changed')
        exposure = capture['views'][camera]
        capture['arms'] = exposure['arms']
        capture.update(arm=arm, feedback_id=packet['feedback_id'], source='gripper_wrist_rgbd',
                       command_revision=revision, manifest_revision=capture['geometry_revision'])
        return capture

    def fresh_scene_after(self, generation, after_time, *, arm=None):
        """Wait for a new sensor exposure after the physical event without dispatching motion."""
        revision = self._command_revision
        self.gateway.wait_for_gripper_feedback(['A', 'B'], generation, after_time=after_time)
        deadline = time.monotonic() + 4.
        while True:
            try:
                if arm is None:
                    capture = self.capture_rgbd()
                else:
                    from ..robot_skills.grasp_verification import WRIST_CAMERAS
                    camera = WRIST_CAMERAS[arm]
                    capture = self.gateway.capture_rgbd([camera])
                    if set(capture.get('views', {})) != {camera}:
                        raise BaseFeedbackError('executing_wrist_capture_missing')
                    view = capture['views'][camera]
                    view['arms'] = self._tool_poses(view['arms'])
            except RGBDCaptureIncomplete as error:
                # A frame may age out between the synchronized request and the reply.
                if set(error.codes) != {'frame_stale'} or time.monotonic() >= deadline:
                    raise
                state = self.gateway.check_generation(generation)
                if (self._cancelled.is_set() or revision != self._command_revision or state.get('active_commands')):
                    raise BaseFeedbackError('post_action_capture_invalidated') from error
                self._cancelled.wait(.05)
                continue
            if (capture['generation'] != generation or self._command_revision != revision
                    or capture.get('active_commands') or self._cancelled.is_set()):
                raise BaseFeedbackError('post_action_capture_invalidated')
            stamps = [view['capture_time'] for view in capture['views'].values()]
            if arm:
                feedback = view['arms'][arm]
                stamps.append(feedback.get('gripper_measured_time_s', -1))
            if stamps and min(stamps) > after_time:
                return capture
            if time.monotonic() >= deadline:
                raise BaseFeedbackError('post_action_rgbd_unavailable')
            self._cancelled.wait(.05)

    def capture_rgbd(self):
        expected = self.gateway.robot_snapshot()
        revision = self._command_revision
        if self._cancelled.is_set():
            raise StaleCommandError('capture_cancelled')
        capture = self.gateway.capture_rgbd(list(CAMERA_ROLES))
        if capture.get('active_commands'):
            raise RGBDCaptureIncomplete([{'error': 'robot_in_motion_during_capture'}])
        capture['arms'] = self._tool_poses(capture['arms'])
        for view in capture['views'].values():
            view['arms'] = self._tool_poses(view['arms'])
        geometry = self.geometry.query(capture['arms'], views=capture['views'])
        for name, view in capture['views'].items():
            view['robot_mask'] = geometry['views'][name]['robot_mask']
            view['robot_mask'].setflags(write=False)
            view['robot_mask_source'] = geometry['views'][name]['source']
        if (self.gateway.robot_snapshot()['generation'] != expected['generation']
                or revision != self._command_revision or self._cancelled.is_set()):
            raise BaseFeedbackError('robot_changed_during_observation')
        capture.update(manifest_revision=capture['geometry_revision'], command_revision=revision)
        with self._lock:
            self._capture = detached_capture(capture)
        return capture

    def latest_rgbd(self):
        with self._lock:
            if self._capture and self._capture['generation'] == self.gateway.robot_snapshot()['generation']:
                return detached_capture(self._capture)
        return None

    def preview_rgb(self):
        return self.gateway.preview_rgb()

    def motion_epoch(self):
        with self._lock:
            return self._epoch

    def run_motor(self, epoch, function, *args, **kwargs):
        with self._motor_lock:
            if self.vla.active:
                raise StaleCommandError('vla_busy')
            if epoch != self.motion_epoch():
                raise StaleCommandError('motion_cancelled')
            if self.vla.release_pending:
                self.release_vla()
                if epoch != self.motion_epoch():
                    raise StaleCommandError('motion_cancelled')
            self._command_revision += 1
            result = function(*args, **kwargs)
            if epoch != self.motion_epoch():
                raise StaleCommandError('motion_cancelled')
            return result

    def release_vla(self):
        """Restore the Agent's idle state separately from the unpack verdict."""
        if not self.vla.release_pending:
            return
        before = self.joint_feedback(self._vla_generation, refresh=True)
        if before['active_commands'] or not before.get('session_id'):
            raise BaseStateError('vla_handoff_changed')
        disabled = {'A': 0, 'B': 0}
        self.vla.release(already_disabled=before['enable_state'] == disabled)
        after = self.joint_feedback(self._vla_generation, refresh=True)
        if (after['enable_state'] != disabled or after['active_commands']
                or after['session_id'] != before['session_id']):
            raise BaseStateError('vla_handoff_unconfirmed')

    def stop_motion(self):
        with self._lock:
            self._epoch += 1
            self._command_revision += 1
            epoch = self._epoch
            self._capture = None
        self._cancelled.set()
        before = self.gateway.robot_snapshot()
        if self.vla.stop() or self.vla.release_pending:
            self.release_vla()
            result = {'ok': True, 'vla_stopped': True, 'disable_confirmed': True}
        else:
            result = self.gateway.stop('luna_cancelled')
        after = self.gateway.robot_snapshot()
        identity_fields = ('session_id', 'bridge_instance_id', 'geometry_revision', 'world_revision')
        identity_changed = (not all(after.get(key) for key in identity_fields[:3])
                            or any(before.get(key) != after.get(key) for key in identity_fields))
        with self._lock:
            if result.get('ok') is True and self._epoch == epoch:
                # A queued start keeps its cancelled event even after this stop returns.
                self._cancelled = threading.Event()
        return {**result, 'motion_epoch': epoch, 'previous_generation': before['generation'],
                'generation': after['generation'], 'robot_identity_changed': identity_changed,
                'world_continuity_confirmed': False,
                'world': {key: after.get(key) for key in identity_fields[:3]}, 'stopped_time_s': after['time']}

    def reset(self):
        result = self.stop_motion()
        return {'ok': result.get('ok', False), 'scope': 'luna_task', 'robot': self.snapshot()}

    @asynccontextmanager
    async def motion_scope(self, arms, kind, generation, epoch):
        # One Base owner spans the full motion, including its checked start.
        # Shield begin until its acknowledgement so cancellation cannot orphan an enabled arm.
        request_id = uuid.uuid4().hex
        begin = asyncio.create_task(asyncio.to_thread(self.run_motor, epoch, self.gateway.begin_motion,
            kind, generation, .02, mode='position', arms=arms, request_id=request_id))
        receipt = None
        reason = 'failed'
        try:
            try:
                receipt = await asyncio.shield(begin)
            except asyncio.CancelledError:
                receipt = await begin
                raise
            await asyncio.to_thread(self.gateway.refresh)
            yield receipt['motion_id']
            reason = 'completed'
        finally:
            with preserve_motion_failure():
                if receipt is not None:
                    result = await asyncio.to_thread(self.gateway.end_motion, reason, expected_id=receipt['motion_id'])
                    if result.get('disable_confirmed') is not True:
                        raise TrajectoryExecutionError('base_motion_disable_unconfirmed', result)
                elif self.motion_epoch() == epoch:
                    # A lost begin reply can still own the arm. Base reconciles by request ID.
                    await asyncio.to_thread(self.gateway.end_motion, 'failed', expected_request=request_id)

    def _motion(self, arms, generation, action, *, motion_id=None):
        if motion_id is not None:
            current = self.gateway.check_generation(generation).get('current_motion') or {}
            if current.get('motion_id') != motion_id or current.get('state') != 'enabled':
                raise BaseFeedbackError('transfer_motion_owner_changed')
            return action()
        self.gateway.check_generation(generation)
        completed = False
        try:
            self.gateway.begin_motion('observe' if len(arms) == 2 else 'grasp', generation, .02, mode='position', arms=arms)
            result = action()
            completed = True
            return result
        finally:
            with preserve_motion_failure():
                cleanup = self.gateway.end_motion('completed' if completed else 'failed')
                if cleanup.get('ok') is not True or (cleanup.get('disable_confirmed') is not True
                        and cleanup.get('hardware_command_sent') is not False):
                    raise TrajectoryExecutionError('base_motion_disable_unconfirmed', cleanup)

    def execute_trajectory(self, arm, positions_rad, dt, generation, *, execution_settings=None,
                           times_s=None, gripper_events=None, motion_id=None, arrival_tolerance_deg=None):
        positions = np.asarray(positions_rad, dtype=float)
        times = np.arange(len(positions)) * dt if times_s is None else np.asarray(times_s, dtype=float)
        if (positions.ndim != 2 or positions.shape[1] != 7 or not len(positions)
                or times.shape != (len(positions),) or not np.isfinite(positions).all()
                or not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0)):
            raise ValueError('invalid_base_trajectory')
        events = deepcopy(gripper_events or [])
        if events != sorted(events, key=lambda item: item['time_s']) or any(
                type(item.get('closed')) is not bool or not 0 <= item['time_s'] <= times[-1] for item in events):
            raise ValueError('invalid_base_gripper_events')
        indices = [int(np.argmin(abs(times - event['time_s']))) for event in events]
        if len(set(indices)) != len(indices) or any(abs(times[i] - event['time_s']) > 1e-8 for i, event in zip(indices, events)):
            raise ValueError('gripper_event_must_match_unique_trajectory_sample')
        def execute():
            start = time.monotonic()
            settings = execution_settings or {}
            receipts, steps = [], []
            previous = 0

            def move(end):
                # Each arm-only segment starts at the last verified event pose and keeps its planned timestamps.
                segment = slice(previous, end + 1)
                step = self.gateway.execute_trajectory_program({arm: positions[segment].tolist()}, .02, generation,
                    times_s=(times[segment] - times[previous]).tolist(),
                    tolerance_deg=(JOINT_FEEDBACK_TOLERANCE_DEG if arrival_tolerance_deg is None else arrival_tolerance_deg),
                    arrival_timeout_s=settings.get('motion_settle_timeout_s', 3.))
                steps.append(step)

            def record(event, samples):
                if len(samples) != 1:
                    raise BaseFeedbackError('base_gripper_event_feedback_missing')
                sample = samples[0]
                feedback = deepcopy(sample['feedback'])
                feedback['arms'] = self._tool_poses(feedback['arms'])
                receipts.append({**event, 'arm': arm, 'receipt': sample['completion'], 'feedback': feedback})

            try:
                for event, index in zip(events, indices):
                    if index > previous:
                        move(index)
                    previous = index
                    try:
                        step = self.gateway.set_gripper(arm, event['closed'], generation,
                            arrival_timeout_s=settings.get('gripper_timeout_s', 3.))
                    except (RuntimeError, TimeoutError) as error:
                        samples = getattr(error, 'measured_gripper_events', [])
                        if samples:
                            record(event, samples)
                        raise
                    steps.append(step)
                    record(event, step['gripper_feedback'])
                if previous < len(times) - 1 or not events:
                    move(len(times) - 1)
                self.gateway.refresh()
                feedback = self.robot_snapshot()
            except Exception as error:
                error.executed_gripper_events = receipts
                details = getattr(error, 'details', None)
                if steps and isinstance(details, dict):
                    if 'dispatched' in details:
                        details['segment_dispatched'] = details['dispatched']
                    details.update(dispatched=True, completed_steps=len(steps),
                                   completed_gripper_events=len(receipts))
                raise
            return {'generation': generation, 'duration_s': time.monotonic() - start,
                    'source': 'tianji_base', 'execution': steps[-1],
                    'execution_steps': [{key: step[key] for key in (
                        'execution_id', 'state', 'target_position_counts') if key in step} for step in steps],
                    'gripper_events': receipts, 'feedback': feedback}
        return self._motion([arm], generation, execute, motion_id=motion_id)

    def execute_dual_trajectory(self, paths, dt, generation, *, execution_settings=None, motion_id=None, arrival_tolerance_deg=None):
        settings = execution_settings or {}
        if arrival_tolerance_deg is None:
            arrival_tolerance_deg = JOINT_FEEDBACK_TOLERANCE_DEG
        return self._motion(['A', 'B'], generation, lambda: self.gateway.execute_trajectory_program(paths, dt, generation,
            tolerance_deg=arrival_tolerance_deg,
            arrival_timeout_s=settings.get('motion_settle_timeout_s', 3.)), motion_id=motion_id)

    def set_gripper(self, arm, closed, generation, *, execution_settings=None, motion_id=None):
        def execute():
            receipt = self.gateway.set_gripper(arm, closed, generation,
                arrival_timeout_s=(execution_settings or {}).get('gripper_timeout_s', 3.))
            self.gateway.refresh()
            return {**self.robot_snapshot()['arms'][arm], 'arm': arm, 'generation': generation,
                    'closed_command': closed, 'source': 'tianji_base', 'receipt': receipt}
        return self._motion([arm], generation, execute, motion_id=motion_id)

    def dwell(self, duration_s, generation):
        return self.gateway.dwell(duration_s, generation)

    def unpack_at_pose(self, work_area, task_id=None, *, generation, target_id=None, owner_id=None):
        from ..memory.contracts import valid_timed_unpack
        from ..workcell.unpack import vla_unpack_prompt

        cancelled = self._cancelled
        before = self.joint_feedback(generation, refresh=True)
        if (not before.get('session_id') or before['enable_state'] != {'A': 0, 'B': 0}
                or before['active_commands']):
            raise BaseStateError('vla_preparation_disable_unconfirmed')
        self._vla_generation = generation
        result = self.vla.run(vla_unpack_prompt(), cancelled)
        after = self.joint_feedback(generation, refresh=True)
        if after['session_id'] != before['session_id'] or after['time'] <= before['time'] or after['active_commands']:
            raise BaseStateError('unpack_stop_feedback_unconfirmed')
        result.update(ok=True, completed=True, expected_session_id=before['session_id'],
                      post_stop_sample_mono_us=round(after['time'] * 1_000_000))
        if not valid_timed_unpack(result):
            error = BaseStateError('unpack_stop_feedback_unconfirmed')
            error.vla_receipt = result
            raise error
        return {'kind': 'unpack', 'source': 'tianji_base_vla', 'provenance': result,
                'is_visual_evidence': False, 'target_id': target_id, 'owner_id': owner_id, 'task_id': task_id,
                'action_id': result.get('run_id'), 'generation': generation, 'completed': result.get('ok') is True,
                'completed_time': after['time'], 'completed_monotonic_ns': time.monotonic_ns(),
                'completed_perf_counter_ns': time.perf_counter_ns()}
