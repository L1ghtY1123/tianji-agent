"""Read-only camera endpoints and their generation-scoped display frame caches."""
import asyncio
from copy import deepcopy
from io import BytesIO
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response


def camera_router(simulation, get_object_labels):
    router = APIRouter()
    camera_lock = asyncio.Lock()
    camera_frames = {}
    preview_frames = {}

    @router.get("/api/camera-preview")
    async def camera_preview():
        capture = await asyncio.to_thread(simulation.preview_rgb)
        if capture is None or capture["generation"] != simulation.robot_snapshot(include_tcp=False)["generation"]:
            feedback = simulation.robot_snapshot(include_tcp=False)
            return {'preview_frame_id': None, 'generation': feedback['generation'],
                    'time': feedback['time'], 'cameras': [], 'source': 'awaiting_graph_observation'}
        identifier = capture["preview_frame_id"]
        encoded_identifier = quote(identifier, safe="~!*'()")
        preview_frames[identifier] = capture
        while len(preview_frames) > 2:
            preview_frames.pop(next(iter(preview_frames)))
        labels = {"2": "左腕", "3": "头部", "1": "右腕"}
        return {"preview_frame_id": identifier, "generation": capture["generation"], "time": capture["time"],
                "source": capture.get('source'), "gateway": "tianji_base", "is_task_observation": False, "errors": capture.get('errors', {}),
                "cameras": [{"id": c, "label": labels[c], "frame_id": identifier,
                             "rgb_url": f"/api/camera-preview/{c}/rgb?frame_id={encoded_identifier}"}
                            for c in ("2", "3", "1") if c in capture['views']]}

    @router.get("/api/camera-preview/{camera_id}/rgb")
    async def preview_image(camera_id: str, frame_id: str):
        capture = preview_frames.get(frame_id)
        if capture is None or capture["generation"] != simulation.robot_snapshot(include_tcp=False)["generation"]:
            raise HTTPException(409, "camera_frame_changed")
        if camera_id not in capture["views"]:
            raise HTTPException(404, "unknown_camera")
        def encode():
            from PIL import Image
            buffer = BytesIO()
            Image.fromarray(capture["views"][camera_id]["rgb"]).save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()
        return Response(await asyncio.to_thread(encode), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @router.get("/api/cameras")
    async def cameras():
        async with camera_lock:
            capture = simulation.latest_rgbd()
            if capture is None or capture["generation"] != simulation.robot_snapshot(include_tcp=False)["generation"]:
                raise HTTPException(503, "camera_observation_unavailable")
            identifier = capture["observation_id"]
            encoded_identifier = quote(identifier, safe="~!*'()")
            camera_frames[identifier] = capture
            while len(camera_frames) > 2:
                camera_frames.pop(next(iter(camera_frames)))
            annotations = get_object_labels() or {}
            labels = {"1": "右腕 RGBD", "2": "左腕 RGBD", "3": "头部 RGBD"}
            return {"observation_id": identifier, "generation": capture["generation"], "time": capture["time"],
                    'readiness': capture.get('readiness'), 'synchronization': capture.get('synchronization'),
                    "object_labels": deepcopy(annotations)
                    if annotations.get('observation_id') == identifier else None,
                    "cameras": [{"id": camera_id, "label": labels[camera_id], "frame_id": identifier,
                                 "rgb_url": f"/api/cameras/{camera_id}/rgb?frame_id={encoded_identifier}",
                                 "depth_url": f"/api/cameras/{camera_id}/depth?frame_id={encoded_identifier}"}
                                for camera_id in ("1", "2", "3")]}

    @router.get("/api/cameras/{camera_id}/{channel}")
    async def camera_image(camera_id: str, channel: str, frame_id: str):
        capture = camera_frames.get(frame_id)
        if capture is None or capture["generation"] != simulation.robot_snapshot(include_tcp=False)["generation"]:
            raise HTTPException(409, "camera_frame_changed")
        if camera_id not in capture["views"] or channel not in ("rgb", "depth"):
            raise HTTPException(404, "unknown_camera_channel")

        def encode():
            import numpy as np
            from PIL import Image

            view = capture["views"][camera_id]
            if channel == "rgb":
                pixels = view["rgb"]
            else:
                # A display-only 0..2 m grayscale. Control consumes original float depth.
                pixels = np.clip(view["depth_m"] / 2. * 255., 0, 255).astype(np.uint8)
                pixels[~view["valid_depth"]] = 0
            buffer = BytesIO()
            Image.fromarray(pixels).save(buffer, format="PNG")
            return buffer.getvalue()

        return Response(await asyncio.to_thread(encode), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    return router
