"""Record synchronized views from Base and encode experiment videos."""
from ..paths import SOURCE_ROOT

import base64
from functools import partial
import gzip
from io import BytesIO
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .layout import archive_root
from .scheduling import offline_encoder

SCENE_FPS = 15
CAMERA_FPS = 2  # Archived three-camera composites.
RECORDING_VIEWS = ("overview", "head", "left_wrist", "right_wrist")


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_packets(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def resample_frames(packets, duration_s, fps):
    """Stream two source frames at a time onto a wall-clock video timeline.

    Before the first capture the frame is absent (black). After the last capture
    the last frame is held. Only measured snapshots are shown.
    """
    if not math.isfinite(duration_s) or duration_s < 0 or fps <= 0:
        raise ValueError("duration must be finite and nonnegative, and fps positive")
    packets = iter(packets)
    previous = None
    following = next(packets, None)
    for index in range(max(1, math.ceil(duration_s * fps))):
        timestamp = index / fps
        while following is not None and following["t_s"] <= timestamp:
            previous = following
            following = next(packets, None)
            if following is not None and following["t_s"] < previous["t_s"]:
                raise ValueError("capture timestamps must be ordered")
        yield timestamp, previous


def _elapsed_overlay(image, timestamp):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, image.height - 40, 280, image.height), fill="black")
    draw.text((16, image.height - 32), f"Task {timestamp:08.2f} s", font=ImageFont.load_default(size=22),
              fill="white")
    return image


class VideoRecorder:
    """Capture a native state journal and materialize its four RGB views off the execution path."""

    def __init__(self, directory: Path, simulation, started_at: float, generation: int, *, recording_id: str):
        self.recording_id = recording_id
        self.directory = Path(directory)
        self.simulation = simulation
        self.started_at = started_at
        self.generation = generation
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._finish_lock = threading.Lock()
        self._errors = []
        self._ended_at = None
        self._result = None
        self._sealed = None
        self._recording = None
        self._started = False
        self._stats = {view: {"sample_count": 0, "first_t_s": None, "last_t_s": None, "max_gap_s": 0.}
                       for view in RECORDING_VIEWS}

    def _error(self, stage, error):
        with self._lock:
            self._errors.append(f"{stage}: {type(error).__name__}: {error}")

    def start(self):
        if self._started:
            raise RuntimeError("video recorder has already started")
        self._started = True
        try:
            self._recording = {"schema_version": 6, "source": "simulation_recording_views",
                               "capture_mode": "deferred_native_views",
                               "generation": self.generation, "sizes": {}, "fps": SCENE_FPS,
                               "clock": "monotonic_seconds_since_run_start"}
            self._thread = threading.Thread(target=self._sample_views, name="experiment-recording-views", daemon=True)
            self._thread.start()
        except Exception as error:
            self._error("start recording", error)
            self.stop()

    def _observe_time(self, kind, timestamp):
        stats = self._stats[kind]
        if stats["last_t_s"] is not None:
            gap = timestamp - stats["last_t_s"]
            if gap > stats["max_gap_s"]:
                stats.update(max_gap_s=gap, max_gap_start_s=stats["last_t_s"], max_gap_end_s=timestamp)
            if gap > 1.:
                stats["gaps_over_one_second"] = stats.get("gaps_over_one_second", 0) + 1
        else:
            stats["first_t_s"] = timestamp
        stats["last_t_s"] = timestamp
        stats["sample_count"] += 1

    def _save_views(self, group, index):
        sizes = self._recording["sizes"]
        for view in RECORDING_VIEWS:
            raw = base64.b64decode(group["views"][view], validate=True)
            with Image.open(BytesIO(raw)) as image:
                if image.format != "JPEG" or not raw.endswith(b"\xff\xd9"):
                    raise ValueError("Invalid JPEG recording frame for " + view)
                size = list(image.size)
            if view in sizes and sizes[view] != size:
                raise ValueError("Recording resolution changed for " + view)
            sizes[view] = size
            path = self.directory / "videos" / "recording_frames" / f"{index}-{view}.jpg"
            path.write_bytes(raw)

    def _recording_request(self, operation, *, index=None):
        for attempt in range(3):
            try:
                return self.simulation.recording_job(self.recording_id, operation, index=index)
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code not in (502, 503, 504):
                    raise
                if attempt == 2:
                    raise
                time.sleep(.2 * (attempt + 1))

    def _sample_views(self):
        try:
            (self.directory / "videos" / "recording_frames").mkdir(parents=True, exist_ok=True)
            _write_json(self.directory / "videos" / "recording.json", self._recording)
            start = time.monotonic()
            opened = self._recording_request('begin')
            self._device_id = opened['simulation_instance_id']
            self._clock_offset = (start + time.monotonic()) / 2 - opened['clock_us'] / 1e6
            while not self._stop.wait(2.):
                reply = self._recording_request('heartbeat')
                if reply['simulation_instance_id'] != self._device_id:
                    raise ValueError('Recording device changed during capture')
            while True:
                reply = self._recording_request('seal')
                if reply['simulation_instance_id'] != self._device_id:
                    raise ValueError('Recording device changed before sealing')
                if reply['ready']:
                    self._sealed = reply
                    break
                time.sleep(.05)
        except Exception as error:
            self._error('capture recording states', error)

    def _render_views(self):
        if self._sealed is None:
            return
        if self._sealed.get('dropped'):
            self._error('capture overrun', ValueError(str(self._sealed['dropped']) + ' state samples dropped'))
        root = archive_root(self.directory)
        filename = self.directory / 'videos' / 'recording_frames.jsonl'
        with offline_encoder(root) as wait_for_idle, filename.open('x', encoding='utf-8') as timeline:
            for index in range(self._sealed['count']):
                wait_for_idle()
                deadline = time.monotonic() + 150.
                while True:
                    group = self._recording_request('frame', index=index)
                    if group['simulation_instance_id'] != self._device_id:
                        raise ValueError('Recording device changed during replay')
                    if group['ready']:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Native recorded frame unavailable')
                    time.sleep(.04)
                stamp = group['capture_us']
                timestamp = stamp / 1e6 + self._clock_offset - self.started_at
                if timestamp < 0:
                    continue
                if timestamp > self._ended_at - self.started_at:
                    break
                self._save_views(group, index)
                timeline.write(json.dumps({'t_s': timestamp, 'sequence': index, 'capture_us': stamp}) + '\n')
                for view in RECORDING_VIEWS:
                    self._observe_time(view, timestamp)

    def wait_for_capture_end(self):
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join()

    def stop(self):
        """Freeze the run end time and signal sampling without waiting for GL or disk."""
        with self._lock:
            if self._ended_at is None:
                self._ended_at = time.monotonic()
            self._stop.set()

    def finish(self):
        """Join sampling and encode; call in a background thread after stop()."""
        with self._finish_lock:
            if self._result is not None:
                return self._result
            self.stop()
            self.wait_for_capture_end()
            try:
                self._render_views()
            except Exception as error:
                self._error('render recorded states', error)
            finally:
                try:
                    self._recording_request('discard')
                except Exception as error:
                    self._error('discard recording states', error)
            duration = max(0., self._ended_at - self.started_at)
            stats = self._stats["overview"]
            if stats["sample_count"]:
                gap = max(stats["max_gap_s"], stats["first_t_s"], duration - stats["last_t_s"])
                for stream in self._stats.values():
                    stream["max_unobserved_s"] = gap
                if gap > 1.:
                    self._errors.append(f"recording capture gap of {gap:.2f}s exceeded 1.0s")
            encoded = {"video_status": "failed", "errors": []}
            try:
                if self._recording is None:
                    raise RuntimeError("recording did not initialize")
                self._recording.update(duration_s=duration, streams=self._stats, errors=list(self._errors))
                _write_json(self.directory / "videos" / "recording.json", self._recording)
                encoded = encode_videos(self.directory)
            except Exception as error:  # noqa: BLE001 - the experiment keeps data after encoding failures.
                self._error("finish recording", error)
            errors = [*self._errors, *encoded.get("errors", [])]
            status = encoded["video_status"]
            if status == "ready" and errors:
                status = "partial"
            self._result = {**encoded, "video_status": status, "errors": errors,
                            "duration_s": duration, "streams": self._stats}
            if (self.directory / "videos" / "recording_frames.jsonl").is_file():
                self._result["capture_timeline"] = "videos/recording_frames.jsonl"
            if set(encoded.get('videos', {})) == set(RECORDING_VIEWS):
                try:
                    self._discard_encoding_inputs()
                except OSError as error:
                    self._result['errors'].append('encoding_input_cleanup:' + type(error).__name__)
            return self._result

    def _discard_encoding_inputs(self):
        """Remove temporary inputs after successful encoding."""
        root = self.directory.resolve()
        frames = root / 'videos' / 'recording_frames'
        if not frames.is_symlink() and frames.is_dir() and frames.resolve().is_relative_to(root):
            for path in frames.glob('*.jpg'):
                path.unlink()
            if not any(frames.iterdir()):
                frames.rmdir()
        names = ["videos/recording.json", "videos/result.json", "videos/encoding.log"]
        names.extend(f"videos/{view}.ffmpeg.log" for view in RECORDING_VIEWS)
        for name in names:
            path = root / name
            if path.resolve().is_relative_to(root) and not path.is_symlink():
                path.unlink(missing_ok=True)


def encode_videos(directory):
    """Use a fresh process to own all offline GL work; never hide a missing encoder."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return {"video_status": "failed", "errors": ["ffmpeg executable is unavailable"]}
    directory = Path(directory).resolve()
    environment = os.environ.copy()
    if sys.platform.startswith("linux"):
        environment["LP_NUM_THREADS"] = "1"
    # -m must also work when the app was started with an in-process sys.path entry.
    environment["PYTHONPATH"] = os.pathsep.join([str(SOURCE_ROOT),
                                               environment.get("PYTHONPATH", "")])
    log_path = directory / "videos" / "encoding.log"
    with log_path.open("wb") as log:
        process = subprocess.run([sys.executable, "-m", "tianji_agent.lab.video", "--encode",
                                  str(directory), ffmpeg], env=environment, stdout=log, stderr=log, check=False)
    if process.returncode:
        return {"video_status": "failed", "errors": [f"video worker exited {process.returncode}; see videos/encoding.log"]}
    return json.loads((directory / "videos" / "result.json").read_text(encoding="utf-8"))


def _encode_rgb(frames, destination, fps, size, ffmpeg, *, wait_for_idle=None):
    temporary = destination.with_suffix(".mp4.tmp")
    log_path = destination.with_suffix(".ffmpeg.log")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(temporary)]
    count = 0
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                if wait_for_idle is not None:
                    wait_for_idle()
                for rgb in frames:
                    pixels = np.asarray(rgb, dtype=np.uint8)
                    if pixels.shape != (size[1], size[0], 3):
                        raise ValueError("RGB frame dimensions do not match encoder dimensions")
                    process.stdin.write(pixels.tobytes())
                    count += 1
                    if wait_for_idle is not None:
                        wait_for_idle()
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f"ffmpeg failed; see {log_path.name}")
            except BaseException:
                process.kill()
                process.wait()
                process.stdin.close()
                raise
        if not count or not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("ffmpeg produced no video frames")
        temporary.replace(destination)
        return count
    finally:
        temporary.unlink(missing_ok=True)


def _scene_images(directory, recording):
    if recording.get("source") == "mujoco_overview":
        image = Image.new("RGB", tuple(recording["scene_size"]))
        previous = None
        packets = _read_packets(directory / "videos/scene_frames/frames.jsonl")
        for timestamp, packet in resample_frames(packets, recording["duration_s"], SCENE_FPS):
            if packet is not None and packet is not previous:
                with Image.open(directory / packet["path"]) as frame:
                    image = frame.convert("RGB")
                previous = packet
            yield _elapsed_overlay(image, timestamp)
        return
    from .base_recording import render_recorded_scenes

    if recording.get('source') != 'tianji_base':
        raise ValueError('legacy_recording_requires_its_existing_video')
    frames = resample_frames(_read_packets(directory / 'frames.jsonl.gz'),
                             recording['duration_s'], SCENE_FPS)
    for timestamp, image in render_recorded_scenes(directory, recording, frames):
        yield _elapsed_overlay(image, timestamp)


def _camera_images(directory, recording):
    packets = _read_packets(directory / "videos" / "camera_frames.jsonl")
    last_path = None
    image = Image.new("RGB", (1920, 480))
    for timestamp, packet in resample_frames(packets, recording["duration_s"], CAMERA_FPS):
        if packet is not None and packet["path"] != last_path:
            with Image.open(directory / packet["path"]) as source:
                image = source.convert("RGB")
            last_path = packet["path"]
        yield _elapsed_overlay(image, timestamp)


def _recorded_view_images(directory, recording, *, view):
    packets = _read_packets(directory / "videos" / "recording_frames.jsonl")
    width, height = recording["sizes"][view]
    size = (width + width % 2, height + height % 2)
    image = Image.new("RGB", size)
    last_sequence = None
    for timestamp, packet in resample_frames(packets, recording["duration_s"], recording["fps"]):
        if packet is not None and packet["sequence"] != last_sequence:
            last_sequence = packet["sequence"]
            path = directory / "videos" / "recording_frames" / f"{last_sequence}-{view}.jpg"
            with Image.open(path) as frame:
                image.paste(frame.convert("RGB"), (0, 0))
        yield _elapsed_overlay(image, timestamp)


def _encode_recording(directory, ffmpeg, wait_for_idle=None):
    recording = json.loads((directory / "videos" / "recording.json").read_text(encoding="utf-8"))
    errors = []
    videos = {}
    tracks = [("scene", tuple(recording.get("scene_size", (1280, 720))), SCENE_FPS, _scene_images)]
    if recording.get("source") == "simulation_recording_views":
        tracks = []
        for view in RECORDING_VIEWS:
            width, height = recording["sizes"].get(view, (0, 0))
            size = (width + width % 2, height + height % 2)
            tracks.append((view, size, recording["fps"], partial(_recorded_view_images, view=view)))
    elif "cameras" in recording["streams"]:
        tracks.append(("cameras", (1920, 480), CAMERA_FPS, _camera_images))
    for kind, size, fps, factory in tracks:
        try:
            stats = recording["streams"][kind]
            if not stats["sample_count"]:
                raise RuntimeError(f"no {kind} samples were captured")
            last_frame_time = (max(1, math.ceil(recording["duration_s"] * fps)) - 1) / fps
            if stats["first_t_s"] > last_frame_time:
                raise RuntimeError(f"no captured {kind} sample reaches the video timeline")
            frames = factory(directory, recording)
            try:
                count = _encode_rgb(frames, directory / "videos" / f"{kind}.mp4", fps, size, ffmpeg, wait_for_idle=wait_for_idle)
            finally:
                frames.close()
            videos[kind] = {"source": "camera_frames" if kind == "cameras" else recording.get("source"),
                            "path": f"videos/{kind}.mp4", "fps": fps, "width": size[0], "height": size[1],
                            "frame_count": count, "duration_s": count / fps,
                            "initial_blank_s": math.ceil(stats["first_t_s"] * fps) / fps,
                            "last_frame_hold_s": max(0., recording["duration_s"] - stats["last_t_s"]),
                            "end_padding_s": max(0., count / fps - recording["duration_s"])}
        except Exception as error:  # noqa: BLE001 - preserve the other independently encoded video.
            errors.append(f"{kind} encoding: {type(error).__name__}: {error}")
    status = "ready" if len(videos) == len(tracks) else "partial" if videos else "failed"
    return {"video_status": status, "errors": errors, "videos": videos}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--encode":
        raise SystemExit("usage: python -m tianji_agent.lab.video --encode DIRECTORY FFMPEG")
    if sys.platform.startswith("linux"):
        # Offline replay must yield CPU to a new live task in this container.
        os.nice(19)
        # Software-rendered Chromium uses many threads and shares Luna's CPU quota.
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    destination = Path(sys.argv[2])
    root = archive_root(destination)
    with offline_encoder(root) as wait_for_idle:
        _write_json(destination / "videos" / "result.json", _encode_recording(destination, sys.argv[3], wait_for_idle))
