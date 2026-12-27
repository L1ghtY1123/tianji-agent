"""Tianji task console with a single tianji_base robot boundary."""
from .paths import PROJECT_ROOT
import argparse
import asyncio
import copy
import json
import os
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .memory.manager import MemoryManager
from .planning.tcp_orientation import ANGLE_TOLERANCE_DEG, ARM_INWARD_Y, tcp_pose_limits
from .robot.frames import front_tcp_offset
from .console_api.camera_routes import camera_router
from .lab.routes import experiment_router
from .lab.store import ExperimentOptions, ExperimentStore
from .robot.gripper import CLOSED_TARGET, OPEN_TARGET
from .planning.settings import PlanningSettings, load_settings, save_settings
from .runtime.runner import public_summary
from .robot.errors import failure_source

ROOT = PROJECT_ROOT


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instruction: str = Field(min_length=1, max_length=4000)
    generation: int | None = Field(default=None, ge=1)
    settings_revision: str | None = None
    experiment: ExperimentOptions = Field(default_factory=ExperimentOptions)


class GripperRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    arm: Literal['A', 'B']
    position_counts: int
    generation: int = Field(ge=1)


class SettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    settings: PlanningSettings
    expected_revision: str


def create_app(simulation=None, algorithms=None, *, data_dir=None,
               experiment_dir=None, environment_assumptions=None):
    server_instance_id = str(uuid4())
    from .algorithm_clients import websocket as algorithm_rpc
    load_dotenv(ROOT / ".env", override=False)
    endpoint_path = (Path(data_dir) if data_dir else ROOT / 'data/settings') / 'algorithms.json'
    algorithm_rpc.configure(endpoint_path)
    base_url = os.getenv('LUNA_BASE_URL', 'ws://127.0.0.1:8000')
    if simulation is None:
        from tianji_agent.algorithm_clients.curobov2fast.robot_geometry import RobotGeometryClient
        from .robot.base_client import BaseClient
        from .robot.gateway import RobotRuntime
        from .robot.vla import VlaClient
        gateway = BaseClient(base_url, public_url=os.getenv('LUNA_BASE_PUBLIC_URL', base_url))
        simulation = RobotRuntime(gateway, RobotGeometryClient(), VlaClient(gateway.endpoint))
    if algorithms is None:
        from .planning.manipulation import ManipulationPlanner
        from .perception.workspace import WorkspacePerception
        algorithms = ManipulationPlanner(geometry=simulation.geometry, perception=WorkspacePerception.from_environment())
    run_directory = Path(data_dir) if data_dir is not None else ROOT / "data" / "state"
    settings_path = (run_directory.parent / "planning-settings.json" if data_dir is not None
                     else ROOT / "data/settings/planning.json")
    settings = load_settings(settings_path)
    from .planning.observation_motion import observation_poses
    settings = PlanningSettings.model_validate(
        {**settings.model_dump(), "observation": observation_poses()})
    experiment_root = experiment_dir or os.environ.get("LUNA_EXPERIMENT_DIR") or (
        Path(data_dir) / "experiments" if data_dir is not None else
        ROOT / "data" / "experiments")
    experiments = ExperimentStore(experiment_root)
    from .runtime.controller import PolicyController
    if environment_assumptions is None:
        conditions_path = ROOT / 'config/workcell/assumptions.json'
        environment_assumptions = json.loads(conditions_path.read_text(encoding='utf-8')) if conditions_path.is_file() else {}
    resolver = getattr(getattr(algorithms, 'perception', None), 'cad_resolver', None)
    known_assets = {code: {'label': row['display_name'], 'asset_id': row['asset_id'],
                           'kinds': resolver.allowed_kinds.get(row['asset_id'], []),
                           'visible_signature': resolver.visible_signatures.get(row['asset_id'])}
                    for row in (resolver.catalog.records.values() if resolver else ())
                    for code in {row['asset_id'], row.get('source_asset_id')} if code}
    runner = PolicyController(simulation, algorithms, data_dir=run_directory, known_assets=known_assets,
                    planning_settings=settings, experiments=experiments,
                    environment_assumptions=environment_assumptions)
    operations = asyncio.Lock()
    from .console_api.simulation_scene_client import SimulationSceneClient
    from .console_api.scene_editor import SimulationSceneEditor
    from .console_api.scene_routes import scene_editor_router
    scene_gateway = SimulationSceneClient(simulation.snapshot, base_url=getattr(simulation, 'url', base_url))
    scene_editor = SimulationSceneEditor(scene_gateway)
    health_cache = {"at": 0., "value": {}}
    from .planning.workspace import WorkspaceAtlas
    workspace_atlas = WorkspaceAtlas()

    @asynccontextmanager
    async def lifespan(app):
        from .orchestration.visual_api import VisualAPI

        with ExitStack() as resources:
            clients = [api for api in (runner.compiler, runner.judgments)
                       if isinstance(api, VisualAPI) and api.client is None]
            if clients:
                # Each call still carries its own credentials, timeout, audit and observation.
                transport = resources.enter_context(httpx.Client(limits=httpx.Limits(keepalive_expiry=120.)))
                for api in clients:
                    api.client = transport
                    resources.callback(setattr, api, 'client', None)
            simulation.start()
            try:
                yield
            finally:
                await runner.cancel()
                scene_gateway.close()
                if runner.planning_workers:
                    await asyncio.gather(*(asyncio.shield(job) for job in runner.planning_workers), return_exceptions=True)
                if runner.algorithm_cleanup_worker is not None:
                    await asyncio.shield(runner.algorithm_cleanup_worker)
                await asyncio.to_thread(algorithm_rpc.close_connections)
                if callable(getattr(algorithms, 'close', None)):
                    await asyncio.to_thread(algorithms.close)
                # Offline video rendering reads only frozen files. It may outlive the controller by minutes.
                try:
                    await asyncio.to_thread(experiments.stop_recording_devices)
                finally:
                    try:
                        await asyncio.to_thread(simulation.close)
                    finally:
                        await asyncio.to_thread(experiments.close)

    app = FastAPI(title="Tianji Agent", lifespan=lifespan)
    app.state.runner = runner
    app.state.experiments = experiments

    def forget_finished_experiment(identifier):
        if runner.run_id == identifier and not runner.active:
            runner.experiment = None
            runner.state.pop("experiment", None)
            runner.memory = MemoryManager()

    app.include_router(experiment_router(experiments, runner.instance_directory, on_deleted=forget_finished_experiment))
    app.include_router(scene_editor_router(scene_editor, operations=operations, runner=runner))

    def read_current_objects(run_id, session, function, *args, **kwargs):
        if session is not None and session.id == run_id:
            with experiments.read_archive(run_id):
                return function(*args, **kwargs)
        return function(*args, **kwargs)

    @app.get('/api/objects')
    async def object_memory():
        world_key = simulation.world_id
        run_id, memory = runner.run_id, runner.memory
        objects = []
        if run_id and memory.opened and world_key is not None:
            try:
                objects = await asyncio.to_thread(read_current_objects, run_id, runner.experiment,
                                                  memory.history.instances, world_key=world_key)
            except FileNotFoundError:
                pass
            except ValueError as error:
                if str(error) != "experiment_deletion_in_progress":
                    raise
        return {'run_id': run_id, 'objects': objects}

    @app.get('/api/objects/{identifier}/history')
    async def object_history(identifier: str, run_id: str | None = None):
        current_run, memory = runner.run_id, runner.memory
        if run_id is not None and run_id != current_run:
            raise HTTPException(409, 'instance_belongs_to_a_different_experiment')
        if not current_run or not memory.opened:
            raise HTTPException(404, 'no_active_experiment_instance')
        try:
            result = await asyncio.to_thread(read_current_objects, current_run, runner.experiment,
                                             memory.history.instance, identifier)
            return {**result, 'run_id': current_run}
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error

    def state(event_start=0, event_stop=None):
        run = {**copy.deepcopy(runner.state), "algorithm_pending": runner.algorithm_pending,
               "algorithm_cleanup_error": runner.algorithm_cleanup_error}
        if runner.active:
            run.update(runner.memory_state())
        # Failure archives keep complete solver inputs; live JSON uses the same
        # bounded sensor/array summaries as events. Preserve the structured
        # failure_report and policy graph without truncating their checks/nodes.
        for key in ('error_details', 'policy_failure'):
            if key in run:
                run[key] = public_summary(run[key])
        if runner.experiment is not None:
            run["experiment"] = runner.experiment.summary()
        holding = runner.holding_state
        run["holding"] = None if holding is None else public_summary({
            key: holding[key] for key in ("state", "arm", "verified", "attached", "reason", "observation_id",
                "verification", "last_visual_evidence", "attachment_evidence", "attachment_detach_pending")
            if key in holding})
        return {"simulation": simulation.snapshot(), "run": run,
                "events": copy.deepcopy(runner.events[event_start:event_stop]), "server_time": time.time(),
                "server_instance_id": server_instance_id,
                "planning_settings": settings_state()}

    def settings_state():
        return {"settings": runner.planning_settings.model_dump(),
                "revision": runner.planning_settings.revision()}

    @app.get("/api/grasp-pose-view")
    async def grasp_pose_view():
        return {'reference_frame': 'Link_Base', 'axis_limits_active': runner.planning_settings.grasp_tcp_limits_enabled,
                'applies_to': ['grasp', 'place'],
                'limits_deg': tcp_pose_limits(runner.planning_settings),
                'tolerance_deg': ANGLE_TOLERANCE_DEG,
                'urdf_url': '/assets/marvin_urdf/marvin_with_grippers.urdf',
                'arms': {arm: {'inward_y': sign, 'front_offset_m': front_tcp_offset(arm).tolist()}
                         for arm, sign in ARM_INWARD_Y.items()}}

    def planning_settings_view():
        schema = PlanningSettings.model_json_schema()
        return {**settings_state(), 'schema': schema}

    @app.get("/api/planning-settings")
    async def get_planning_settings():
        return planning_settings_view()

    @app.post("/api/planning-settings")
    async def set_planning_settings(request: SettingsRequest):
        async with operations:
            if runner.active:
                raise HTTPException(409, "run_active_reset_first")
            if runner.algorithm_pending:
                raise HTTPException(409, "algorithm_request_pending")
            if request.expected_revision != runner.planning_settings.revision():
                raise HTTPException(409, "planning_settings_changed")
            try:
                await asyncio.to_thread(save_settings, settings_path, request.settings)
            except OSError as error:
                raise HTTPException(503, "planning_settings_save_failed") from error
            runner.planning_settings = request.settings
            return planning_settings_view()

    @app.get("/api/state")
    async def get_state():
        return state()

    @app.get("/api/run-progress")
    async def get_run_progress():
        # Polling a timer must not serialize all historical clouds/plans again.
        return {"run": copy.deepcopy({key: runner.state.get(key) for key in
            ("run_id", "status", "current_step", "target_id", "error", "metrics")}),
            "server_time": time.time()}

    @app.get("/api/manifest")
    async def manifest():
        return await asyncio.to_thread(simulation.manifest)

    app.include_router(camera_router(simulation, lambda: runner.state.get("object_labels")))

    @app.get("/api/collision-spheres")
    async def collision_spheres():
        return await asyncio.to_thread(simulation.collision_snapshot)

    @app.get("/api/workspaces")
    async def workspaces():
        try:
            return JSONResponse(await asyncio.to_thread(workspace_atlas.preview))
        except (ValueError, OSError) as error:
            raise HTTPException(503, f"工作空间不可用：{error}") from error

    @app.get("/api/workspace-scene")
    async def workspace_scene():
        return {'simulation': await asyncio.to_thread(simulation.recording_snapshot), 'server_instance_id': server_instance_id}

    @app.post("/api/algorithms/{name}")
    async def configure_algorithm(name: str, body: dict[str, str]):
        async with operations:
            if runner.active or runner.algorithm_pending:
                raise HTTPException(409, "任务执行期间不能更换算法地址")
            try:
                await asyncio.to_thread(algorithm_rpc.configure, endpoint_path, name, body.get('url', ''))
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            health_cache['at'] = 0.
            return {"url": algorithm_rpc.addresses()[name]}

    @app.get("/api/health")
    async def health():
        if time.monotonic() - health_cache["at"] > 5:
            try:
                status = await asyncio.to_thread(algorithms.health)
            except Exception as error:  # noqa: BLE001 — service boundary reports unavailable, never success
                status = {"algorithms": {"ready": False, "error": type(error).__name__}}
            for name, url in algorithm_rpc.addresses().items():
                if name in status:
                    status[name]['websocket_url'] = url
            status["controller"] = {"ready": True, "name": "responses_program"}
            status["luna"] = {"ready": bool(runner.judgments.api_key and runner.compiler.api_key),
                              "model": "gpt-6-luna", "decisions_model": "gpt-6-luna",
                              "responses_model": runner.compiler.model,
                              "responses_planning_model": runner.compiler.planning_model,
                              "responses_reasoning_effort": runner.compiler.reasoning_effort,
                              "api_verified": any(
                                  e["kind"] == "vision_model_call" and not e["data"].get("error")
                                  for e in runner.events)}
            status["tianji_base"] = {"ready": simulation.snapshot().get("available", False), "url": simulation.url}
            health_cache.update(at=time.monotonic(), value=status)
        return health_cache["value"]

    @app.post('/api/gripper')
    async def manual_gripper(request: GripperRequest):
        if request.position_counts not in (CLOSED_TARGET, OPEN_TARGET):
            raise HTTPException(422, '夹爪目标只允许 0 或 10050')
        if operations.locked():
            raise HTTPException(409, 'device_operation_in_progress')
        async with operations:
            if runner.active or runner.algorithm_pending:
                raise HTTPException(409, 'run_active')
            state = await asyncio.to_thread(simulation.robot_snapshot, include_tcp=False)
            if request.generation != state['generation'] or not state.get('confirmed') or state.get('active_commands'):
                raise HTTPException(409, '设备尚未就绪或会话已更改')
            try:
                result = await asyncio.to_thread(simulation.run_motor, simulation.motion_epoch(),
                    simulation.set_gripper, request.arm, request.position_counts == CLOSED_TARGET,
                    request.generation, manual_button=True)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as error:
                raise HTTPException(503, str(error), headers={'X-Failure-Source': failure_source(error)}) from error
            return {'source': 'tianji_base', 'arm': request.arm, 'generation': request.generation,
                    'target_position_counts': request.position_counts, 'position_counts': result['gripper_position_counts'],
                    'execution_id': result['receipt']['execution_id']}

    @app.post('/api/prepare')
    async def prepare():
        async with operations:
            if runner.active:
                raise HTTPException(409, 'run_active')
            try:
                return await asyncio.to_thread(simulation.prepare)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as error:
                raise HTTPException(503, str(error), headers={'X-Failure-Source': failure_source(error)}) from error

    @app.post("/api/start")
    async def start(request: StartRequest):
        async with operations:
            if (request.settings_revision is not None
                    and request.settings_revision != runner.planning_settings.revision()):
                raise HTTPException(409, "planning_settings_changed", headers={'X-Failure-Source': 'task'})
            try:
                if request.generation is not None and request.generation != simulation.snapshot()["generation"]:
                    raise ValueError("stale_start_after_reset")
                return await runner.start(request.instruction, experiment=request.experiment)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as error:
                source = failure_source(error)
                raise HTTPException(503 if source == 'tianji_base' else 409, str(error),
                                    headers={'X-Failure-Source': source}) from error

    @app.post('/api/stop')
    async def stop():
        async with operations:
            result = await asyncio.to_thread(simulation.stop_motion)
            await runner.cancel()
            return {**result, 'status': runner.state['status']}

    @app.post("/api/reset")
    async def reset():
        async with operations:
            try:
                before = await asyncio.to_thread(simulation.snapshot)
                result = await asyncio.to_thread(simulation.reset)
                await runner.cancel()
                if result.get('ok') is not True:
                    raise ValueError('task_stop_not_confirmed')
                runner.clear()
                try:
                    if before.get('runtime_mode') == 'simulation':
                        scene = await asyncio.to_thread(scene_gateway.reset, initial_state=before)
                        result.update(scope='simulation_and_task', simulation_reset=scene,
                                      robot=await asyncio.to_thread(simulation.snapshot))
                    return result
                finally:
                    runner.clear_algorithm_state()
            except (ValueError, RuntimeError) as error:
                raise HTTPException(409, str(error)) from error

    @app.websocket("/ws")
    async def updates(socket: WebSocket):
        await socket.accept()
        last_event = 0
        last_run = None
        previous_task = None
        task_view = socket.query_params.get('view') == 'task'
        if (task_view and runner.run_id and socket.query_params.get('server') == server_instance_id
                and socket.query_params.get('run') == runner.run_id):
            cursor = socket.query_params.get('after', '')
            if cursor.isascii() and cursor.isdecimal() and len(cursor) <= 9 and int(cursor) <= len(runner.events):
                last_run, last_event = runner.run_id, int(cursor)
        try:
            while True:
                if last_run != runner.run_id:
                    last_event = 0
                    last_run = runner.run_id
                    previous_task = None
                packet = state(last_event, last_event + 24 if task_view else None)
                packet["events_mode"] = "append" if last_event else "replace"
                last_event += len(packet["events"])
                if task_view:
                    packet['events_pending'] = last_event < len(runner.events)
                    if previous_task is not None and packet['run'] == previous_task:
                        del packet['run']
                        packet['run_unchanged'] = True
                    else:
                        previous_task = packet['run']
                await socket.send_json(packet)
                interval = 1 if task_view and not packet['events_pending'] else 1 / 15
                await asyncio.sleep(interval)
        except (WebSocketDisconnect, RuntimeError):
            return

    app.mount("/assets/marvin_urdf", StaticFiles(directory=ROOT / "assets/marvin_urdf"), name="assets")
    web = ROOT / "web" / "dist"
    if web.exists():
        app.mount("/web-assets", StaticFiles(directory=web / "web-assets"), name="web-assets")

    @app.get("/")
    async def index():
        path = web / "index.html"
        if not path.exists():
            raise HTTPException(503, "frontend_not_built: cd web && npm install && npm run build")
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8340)
    args = parser.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
