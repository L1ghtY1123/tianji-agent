"""Reload the Agent after its robot task and experiment writers finish."""
import asyncio
import logging
import os
import sys

import uvicorn
from starlette.responses import JSONResponse
from watchfiles import awatch

from .app import ROOT
from .demo_app import create_app
from . import console_target


async def serve_until_change(app, paths, host="127.0.0.1", port=8351):
    restarting = False
    mutations = 0

    async def serve_request(scope, receive, send):
        nonlocal mutations
        if scope["type"] != "http" or scope["method"] in {"GET", "HEAD", "OPTIONS"}:
            return await app(scope, receive, send)
        if restarting:
            return await JSONResponse({"detail": "agent_reloading"}, status_code=503)(scope, receive, send)
        mutations += 1
        try:
            await app(scope, receive, send)
        finally:
            mutations -= 1

    server = uvicorn.Server(uvicorn.Config(serve_request, host=host, port=port, timeout_graceful_shutdown=10))

    async def reload_when_idle():
        nonlocal restarting
        async for _ in awatch(*paths, watch_filter=lambda _, path: path.endswith((".py", ".md", ".json"))):
            logging.getLogger("uvicorn.error").info("Source changed; waiting for the Agent and experiment writers.")
            runner = app.state.runner
            while (not server.started or mutations or runner.active or runner.algorithm_pending
                   or any(session.busy for session in tuple(app.state.experiments.sessions.values()))):
                await asyncio.sleep(0.5)
            if not server.should_exit:
                restarting = True
                server.should_exit = True
            return

    watcher = asyncio.create_task(reload_when_idle())
    serving = asyncio.create_task(server.serve())
    try:
        finished, _ = await asyncio.wait((watcher, serving), return_when=asyncio.FIRST_COMPLETED)
        if watcher in finished:
            await watcher
        await serving
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    if not server.started:
        raise RuntimeError("Agent backend startup failed")
    return restarting


if __name__ == "__main__":
    target = ROOT / "data/web-target/active.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    startup_environment = dict(os.environ)
    console_target.apply(target)
    watched = (ROOT / "src", ROOT / "skill_catalog", ROOT / "resources/policy", target.parent)
    if asyncio.run(serve_until_change(create_app(), watched)):
        os.execve(sys.executable, [sys.executable, "-m", "luna_mujoco.dev_server"], startup_environment)
