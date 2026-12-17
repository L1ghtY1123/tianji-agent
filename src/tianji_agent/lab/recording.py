"""Record a single experiment and materialize its event and image artifacts."""
import base64
import copy
import hashlib
import json
import math
import pickle
import queue
import re
import threading
import time
from dataclasses import fields, is_dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
from pydantic import BaseModel

from .layout import directory_fields


def write_json(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, **options), encoding="utf-8")
    temporary.replace(path)


def archive_value(directory, name, value):
    """JSON records reference immutable arrays shared throughout one experiment."""
    directory = Path(directory)
    packed_fields = {'positions_rad', 'velocities_rad_s', 'accelerations_rad_s',
                     'points_world_m', 'points_local_m', 'goal_matrices_world',
                     'completed_geometry_points_world_m'}

    arrays = {}

    def array_reference(item):
        original = item
        cached = arrays.get(id(original))
        if cached is not None and cached[0] is original:
            return cached[1]
        item = np.asarray(item, order='C')
        digest = hashlib.sha256(json.dumps([item.dtype.descr, item.shape]).encode())
        if item.size and item.dtype.itemsize:
            digest.update(item.reshape(-1).view(np.uint8))
        relative = 'arrays/' + digest.hexdigest() + '.npz'
        destination = directory / relative
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix('.' + uuid4().hex + '.tmp')
            try:
                with (
                    ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive,
                    archive.open('data.npy', 'w', force_zip64=True) as stream,
                ):
                    np.lib.format.write_array(stream, item, allow_pickle=False)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        ref = {'type': 'ndarray', 'path': relative, 'key': 'data',
               'dtype': str(item.dtype), 'shape': list(item.shape)}
        arrays[id(original)] = (original, ref)
        return ref

    def convert(item):
        if type(item) in (str, int, bool) or item is None:
            return item
        if type(item) is float:
            return item if math.isfinite(item) else {"type": "nonfinite", "value": str(item)}
        if is_dataclass(item) and not isinstance(item, type):
            return convert({field.name: getattr(item, field.name) for field in fields(item)})
        if isinstance(item, BaseModel):
            return convert(item.model_dump(mode='json'))
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                return convert(item.tolist())
            return array_reference(item)
        if isinstance(item, np.generic):
            return convert(item.item())
        if isinstance(item, dict):
            if 'mesh_assets' in item and 'mesh_layers' in item:
                from .collision_archive import archive_collision_assets

                item = archive_collision_assets(directory, item)
            result = {}
            for key, child in item.items():
                if key in packed_fields and isinstance(child, list) and child:
                    try:
                        array = np.asarray(child)
                    except ValueError:
                        array = np.asarray([], dtype=object)
                    if (array.dtype.kind in 'buif' and array.ndim >= 2 and array.size >= 256
                            and array.tolist() == child):
                        child = array
                result[str(key)] = convert(child)
            return result
        if isinstance(item, (tuple, list)):
            return [convert(child) for child in item]
        if isinstance(item, float) and not np.isfinite(item):
            return {"type": "nonfinite", "value": str(item)}
        if isinstance(item, Path):
            return str(item)
        return item

    converted = convert(value)
    path = directory / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, converted, compact=True)
    return name + ".json"


def decode_visual_archive_image(value):
    """Validate the declared image format while preserving exact transmitted bytes."""
    formats = {'data:image/jpeg;base64': ('JPEG', 'image/jpeg', '.jpg'),
               'data:image/png;base64': ('PNG', 'image/png', '.png'),
               'data:image/webp;base64': ('WEBP', 'image/webp', '.webp')}
    if not isinstance(value, str) or ',' not in value:
        raise ValueError('unsupported_visual_archive_image')
    prefix, data = value.split(',', 1)
    if prefix not in formats:
        raise ValueError('unsupported_visual_archive_image')
    format, media_type, extension = formats[prefix]
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.format != format:
                raise ValueError('visual_archive_image_format_mismatch')
            image.verify()
        # verify checks the container; load also rejects truncated pixel data.
        with Image.open(BytesIO(raw)) as image:
            image.load()
    except (OSError, ValueError) as error:
        raise ValueError('invalid_visual_archive_image') from error
    return raw, media_type, extension


class ExperimentSession:
    def __init__(self, directory, manifest, simulation=None, video_factory=None):
        self.directory = directory
        self.id = manifest["id"]
        self.manifest = manifest
        self._visual_calls = []
        self.started_at = time.monotonic()
        self.generation = simulation.robot_snapshot()['generation'] if simulation is not None else None
        self.video = None
        self.error = None
        # A bounded policy can emit several records per node, even without a
        # motor wait. Reserve room for those bursts while the disk writer runs.
        self._queue = queue.Queue(maxsize=512)
        self._finished = threading.Event()
        self._finish_lock = threading.Lock()
        self._writer = threading.Thread(target=self._write, name="experiment-writer", daemon=True)
        self._finish_thread = None
        self._writer.start()
        if manifest["record_video"] and simulation is not None:
            try:
                if video_factory is None:
                    from .video import VideoRecorder
                    video_factory = partial(VideoRecorder, recording_id=self.id)
                self.video = video_factory(directory, simulation, self.started_at, self.generation)
                self.video.start()
            except Exception as error:  # noqa: BLE001 — recording errors never change robot decisions
                self._error("video_start", error)
                self.manifest["video_status"] = "failed"
        elif manifest["record_video"]:
            self.manifest["video_status"] = "unavailable"

    @property
    def busy(self):
        return not self._finished.is_set()

    def summary(self):
        return {key: self.manifest.get(key) for key in
                ("id", "name", "retention", "video_status", "status")} | directory_fields(self.directory, self.manifest) | {
                    "error": self.error or "; ".join(self.manifest["errors"]) or None}

    def _error(self, stage, error):
        message = stage + ":" + type(error).__name__
        self.error = message
        self.manifest["errors"].append(message)

    def _submit(self, kind, payload):
        if self._finished.is_set():
            return
        # Freeze mutable inputs before returning to the controller. The writer
        # decodes only bytes produced here, on this private in-process queue.
        try:
            frozen = (kind, True, pickle.dumps(payload, protocol=5))
        except (pickle.PicklingError, TypeError, AttributeError):
            # Locally defined dataclasses can be archived but have no pickle name.
            frozen = (kind, False, copy.deepcopy(payload))
        try:
            self._queue.put_nowait(frozen)
        except queue.Full as error:
            if self.error != "record_queue_full:Full":
                self._error("record_queue_full", error)

    def event(self, event, data):
        # These records index data already archived at their actual source.
        index_only = {'ik_batch_start', 'planning_batch_start',
                      'vision_model_call', 'observation_recorded',
                      'observation_annotated', 'collision_scene_archived', 'run_start', 'run_end'}
        if event['kind'] in index_only:
            self._submit('event', (event, None))
        else:
            event['artifact'] = f"artifacts/event-{event['id']:05d}.json"
            self._submit('event', (event, data))

    def artifact(self, name, data):
        self._submit("artifact", (name, data))
        return name + ".json"

    def observation_images(self, name, capture, labels):
        views = {key: value['rgb'] for key, value in capture.get('views', {}).items() if 'rgb' in value}
        self._submit('observation_images', (name, views, labels))
        return {camera: f'{name}-camera-{camera}.svg' for camera in views}

    def collision_scene(self, name, snapshot):
        self._submit('collision_scene', (name, snapshot))
        return name + '.json'

    def model_call(self, evidence):
        """Archive actual network calls; reconstruct images without inline base64 in JSON."""
        key = evidence['request_hash']
        if not re.fullmatch(r'[a-f0-9]{64}', key):
            raise ValueError('invalid_visual_request_hash')
        name = 'model_calls/' + key
        call_id = evidence.get('call_id')
        if call_id is not None:
            if not re.fullmatch(r'[a-f0-9]{32}', call_id):
                raise ValueError('invalid_visual_call_id')
            # Keep Windows archive/image paths short while retaining request_hash
            # inside the record. Repeated identical requests remain independent.
            name = 'model_calls/call-' + call_id
        self._submit('model_call', (name, evidence))
        return name + '.json'

    def retain_visual_call(self):
        """Let an in-flight image request finish archiving after cancellation."""
        done = threading.Event()
        self._visual_calls.append(done)
        return done

    def _write(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, encoded, payload = item
                if encoded:
                    payload = pickle.loads(payload)
                if kind == "event":
                    event, data = payload
                    if data is not None:
                        archive_value(self.directory, event["artifact"][:-5], data)
                    with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                elif kind == "artifact":
                    archive_value(self.directory, *payload)
                elif kind == 'collision_scene':
                    from .collision_archive import archive_collision_snapshot

                    archive_collision_snapshot(self.directory, *payload)
                elif kind == 'observation_images':
                    from ..perception.instances.observation_labels import annotated_rgb_svg
                    name, views, labels = payload
                    write_json(self.directory / (name + '.json'), labels)
                    for camera, rgb in views.items():
                        path = self.directory / f'{name}-camera-{camera}.svg'
                        path.write_text(annotated_rgb_svg(rgb, labels, camera), encoding='utf-8')
                elif kind == 'model_call':
                    name, evidence = payload
                    contents = [message['content'] for message in evidence['request']['input']]
                    contents.extend(question['instructions'] for question in evidence['request'].get('questions', [])
                                    if isinstance(question.get('instructions'), list))
                    for content in contents:
                        for part in content:
                            if part['type'] != 'input_image':
                                continue
                            image, media_type, extension = decode_visual_archive_image(part['image_url'])
                            digest = hashlib.sha256(image).hexdigest()
                            path = f'model_calls/images/{digest}{extension}'
                            target = self.directory / path
                            target.parent.mkdir(parents=True, exist_ok=True)
                            if not target.exists():
                                target.write_bytes(image)
                            part['image_url'] = {'path': path, 'sha256': digest,
                                                 'media_type': media_type}
                    write_json(self.directory / (name + '.json'), evidence)
                    summary = {key: evidence.get(key) for key in
                               ('observation_id', 'request_hash', 'endpoint', 'purpose', 'elapsed_s', 'http_status', 'error')}
                    if evidence.get('model_call'):
                        summary['model_call'] = evidence['model_call']
                    with (self.directory / 'model_calls/calls.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(summary | {'artifact': name + '.json'}, ensure_ascii=False) + '\n')
            except Exception as error:  # noqa: BLE001 — keep draining the queue after a disk failure
                self._error("archive_write", error)
            finally:
                self._queue.task_done()

    def stop(self, state):
        """Finalize in the background. A new task does not wait for video encoding."""
        if self._finish_thread is None:
            self.manifest.update(status=state["status"], duration_s=time.monotonic() - self.started_at)
            if self.video is not None:
                self.video.stop()
                self.manifest["video_status"] = "encoding"
            self._finish_thread = threading.Thread(target=self.finish, args=(copy.deepcopy(state),),
                                                   name="experiment-finalize", daemon=True)
            self._finish_thread.start()

    def finish(self, state):
        with self._finish_lock:
            if self._finished.is_set():
                return
            if self.video is not None:
                self.video.stop()
            self.manifest.update(status=state["status"], duration_s=self.manifest.get(
                "duration_s", time.monotonic() - self.started_at))
            for done in self._visual_calls:
                done.wait()
            self._queue.put(None)
            self._writer.join()
            try:
                archive_value(self.directory, "result", state)
            except Exception as error:  # noqa: BLE001 — video resources must close even after disk errors
                self._error("archive_result", error)
            if self.video is not None:
                self.manifest["video_status"] = "encoding"
                try:
                    write_json(self.directory / "manifest.json", self.manifest)
                except OSError as error:
                    self._error("archive_manifest", error)
                try:
                    result = self.video.finish()
                    self.manifest["video_status"] = result["video_status"]
                    self.manifest["errors"].extend(result.get("errors", []))
                    write_json(self.directory / "video-metadata.json", result)
                except Exception as error:  # noqa: BLE001 — preserve data if encoding fails
                    self._error("video_finish", error)
                    self.manifest["video_status"] = "failed"
            try:
                self.manifest["recording_complete"] = not self.manifest["errors"]
                self.manifest["finalized"] = True
                self.manifest["files"] = [{"path": path.relative_to(self.directory).as_posix(),
                                           "size_bytes": path.stat().st_size}
                                          for path in sorted(self.directory.rglob("*"))
                                          if path.is_file() and path.name != "manifest.json"]
                write_json(self.directory / "manifest.json", self.manifest)
            except Exception as error:  # noqa: BLE001 — finalizer always publishes completion/failure
                self._error("archive_finalize", error)
                self.manifest["recording_complete"] = False
                try:
                    write_json(self.directory / "manifest.json", self.manifest)
                except OSError:
                    pass
            finally:
                self._finished.set()
