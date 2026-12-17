"""Manual simulation scene editing through the selected Base WebSocket."""
import math
import time

import httpx

from ..robot.gripper import position_state
from ..robot.base_client import BRIDGE_PATH
from ..robot.base_transport import base_client, base_origin
from ..robot.errors import joint_drift_within_limit


class SimulationSceneClient:
    def __init__(self, robot_state, *, base_url):
        self.robot_state = robot_state
        origin = base_origin(base_url)
        self.url = origin + BRIDGE_PATH + '/simulation-scene'
        self.client = base_client(origin, BRIDGE_PATH + "/")

    def close(self):
        self.client.close()

    @staticmethod
    def _require_simulation(state):
        if state.get('runtime_mode') != 'simulation' or state.get('error'):
            raise ValueError('手工仿真场景仅可用于身份有效的仿真设备')

    @staticmethod
    def _identity(state):
        return tuple(state.get(key) for key in ('runtime_mode', 'robot_ip', 'bridge_instance_id', 'session_id'))

    @staticmethod
    def _require_idle(state):
        preparation = state.get('preparation') or {}
        if (state.get('current_motion') or state.get('active_execution_id')
                or state.get('active_commands') or preparation.get('worker_pending')
                or preparation.get('state') == 'preparing'):
            raise ValueError('机器人作业尚未结束，不能修改仿真场景')
        if state.get('connected') and state.get('enable_state') != {'A': 0, 'B': 0}:
            raise ValueError('请先停止任务并禁用双臂，再修改场景')

    def _request(self, method, state, path='', **kwargs):
        self._require_simulation(state)
        identity = {key: state.get(key) for key in ('bridge_instance_id', 'robot_ip', 'session_id')}
        try:
            response = self.client.request(method, self.url + path, params=identity, **kwargs)
        except httpx.RequestError as error:
            raise ValueError('无法通过 Base 访问仿真场景') from error
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError
        except ValueError as error:
            raise ValueError(f'Base 场景接口返回无效响应（状态码 {response.status_code}）') from error
        if not response.is_success or body.get('ok') is not True:
            raise ValueError(body.get('message') or body.get('error') or f'Base 场景状态码 {response.status_code}')
        return body

    def _scene(self, state):
        scene = self._request('GET', state)
        if scene.get('provider') != 'tianji-simulation' or scene.get('runtime_mode') != 'simulation':
            raise ValueError('场景服务未提供有效的 Simulation 身份')
        return scene

    def snapshot(self):
        state = self.robot_state()
        if state.get('runtime_mode') != 'simulation' or state.get('error'):
            return dict(ok=True, editable=False, runtime_mode=state.get('runtime_mode') or 'unknown',
                        message='手工场景仅在连接仿真时可用；真机和身份未知时禁用')
        scene = self._scene(state)
        if self._identity(self.robot_state()) != self._identity(state):
            raise ValueError('设备身份已变化，请重新读取场景')
        try:
            self._require_idle(state)
        except ValueError as error:
            return {**scene, 'editable': False, 'message': str(error)}
        return {**scene, 'editable': True}

    def _write(self, path, payload, *, expected_identity=None):
        state = self.robot_state()
        if expected_identity is not None and self._identity(state) != expected_identity:
            raise ValueError('设备身份在复位前已变化')
        self._require_idle(state)
        return self._request('POST', state, '/' + path, json=payload)

    def reset(self, expected_revision=None, *, initial_state=None):
        from ..workcell.configuration import configured_observation_poses

        state = self.robot_state() if initial_state is None else initial_state
        identity = self._identity(state)
        initial_scene = self._scene(state)
        expected = initial_scene['config_revision'] if expected_revision is None else expected_revision
        goals = configured_observation_poses()
        result = self._write('reset', {'expected_revision': expected}, expected_identity=identity)
        revision = result['config_revision']
        deadline = time.monotonic() + 20.
        while time.monotonic() < deadline:
            current = self.robot_state()
            if self._identity(current) != identity:
                raise ValueError('设备身份在确认复位时已变化')
            scene = self._scene(current)
            if scene.get('instance_id') != initial_scene.get('instance_id') or scene['config_revision'] != revision:
                raise ValueError('等待复位时仿真实例或场景版本已变化')
            if scene.get('apply_error'):
                raise ValueError(str(scene['apply_error']))
            # The simulated camera publishes instance:generation:scene revision:calibration.
            # During a reload Base briefly reports None:None:calibration.
            frame = (current.get('world_revision') or '').rsplit(':', 3)
            rendered = (len(frame) == 4 and frame[0] not in ('', 'None')
                        and frame[1].isdecimal() and frame[2] == str(revision) and bool(frame[3]))
            if (scene.get('ready') and scene.get('applied_revision') == revision and rendered
                    and current['world_revision'] != state.get('world_revision')
                    and current.get('ready') and current.get('enable_state') == {'A': 0, 'B': 0}):
                errors = {}
                for arm in ('A', 'B'):
                    feedback = current.get('arms', {}).get(arm, {})
                    actual = feedback.get('joints_rad', [])
                    opening = position_state(feedback.get('gripper_position_counts'))
                    if (len(actual) == len(goals[arm]) and all(math.isfinite(v) for v in actual)
                            and opening == 'fully_open'):
                        errors[arm] = max(abs(q - ref) for q, ref in zip(actual, goals[arm], strict=True))
                if len(errors) == 2 and joint_drift_within_limit(math.degrees(max(errors.values()))):
                    self._require_idle(current)
                    return {**scene, 'robot_reset': True, 'joint_error_rad': errors,
                            'reset_world_revision': current['world_revision']}
            time.sleep(.15)
        raise ValueError('未在时限内确认场景、双臂观测位与夹爪复位')


    def register_mesh(self, resource):
        return self._write('meshes', resource)['asset_id']

    def replace(self, configuration, expected_revision):
        return self._write('config', {'configuration': configuration, 'expected_revision': expected_revision})
