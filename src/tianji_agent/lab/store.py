"""Manage the experiment library by permanent run ID."""
from ..paths import PROJECT_ROOT
import copy
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .layout import (DELETE_MARKER, FOLDERS, RUN_ID, Folder, allocate_directory, archive_directories,
                     archive_root, default_folder, directory_fields, folder_directory)
from .recording import ExperimentSession, archive_value, write_json
from .scheduling import exclusive_archive


FINAL_DELETE_PREFIX = ".deleting-"


class ExperimentOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="", max_length=120)
    folder: Folder | None = None
    record_video: bool = True
    save_mode: Literal["auto"] = "auto"

    @field_validator("save_mode", mode="before")
    @classmethod
    def normalize_legacy_save_mode(cls, value):
        # Older consoles can still submit their previous retention preference.
        return "auto" if value in ("ask", "none") else value


class ExperimentStore:
    def __init__(self, root, *, video_factory=None):
        self.root = Path(root).resolve()
        self.instance_directory = self.root.parent / "state" / "instances"
        self.video_factory = video_factory
        self.sessions = {}
        self._lock = threading.RLock()
        self._readers = {}
        self._paths = {}
        for folder in FOLDERS:
            folder_directory(self.root, folder)
        self._recover_interrupted()

    def _recover_interrupted(self):
        for directory, item in self._archives():
            if item.get("finalized"):
                continue
            if item["status"] == "running":
                item["status"] = "interrupted"
            if item["video_status"] in {"recording", "encoding"}:
                item["video_status"] = "interrupted"
            item["errors"].append("server_interrupted_recording")
            item.update(finalized=True, recording_complete=False)
            write_json(directory / "manifest.json", item)

    def _archives(self):
        seen = set()
        for path in archive_directories(self.root):
            file = path / 'manifest.json'
            if file.is_symlink():
                continue
            try:
                item = json.loads(file.read_bytes())
                run_id = item['id']
                self._validate_id(run_id)
            except (OSError, TypeError, KeyError, ValueError):
                continue
            if RUN_ID.fullmatch(path.name) and path.name != run_id:
                continue
            if run_id in seen:
                raise ValueError("duplicate_experiment_id")
            seen.add(run_id)
            self._paths[run_id] = path
            yield path, item

    def start(self, run_id, instruction, options, config, simulation=None):
        # Publish the directory and its active session together to archive readers.
        with self._lock:
            return self._start(run_id, instruction, options, config, simulation)

    def _start(self, run_id, instruction, options, config, simulation=None):
        self._validate_id(run_id)
        if os.path.lexists(self.root / (FINAL_DELETE_PREFIX + run_id)):
            raise ValueError("experiment_deletion_in_progress")
        try:
            self._directory(run_id)
        except FileNotFoundError:
            pass
        else:
            raise ValueError("duplicate_experiment_id")
        created = datetime.now(UTC).isoformat()
        runtime_mode = (config.get('initial_robot_feedback') or {}).get('runtime_mode')
        from .video import RECORDING_VIEWS
        record_scene = options.record_video and runtime_mode == 'simulation'
        folder = options.folder or default_folder(runtime_mode)
        directory = allocate_directory(folder_directory(self.root, folder), created)
        manifest = {"schema_version": 2, "id": run_id, "folder": folder, "name": options.name.strip() or instruction,
                    "instruction": instruction, "created_at": created, "status": "running",
                    "retention": "saved", "record_video": record_scene,
                    "video_tracks": list(RECORDING_VIEWS) if record_scene else [], "runtime_mode": runtime_mode,
                    "video_status": "recording" if record_scene else "disabled", "errors": [],
                    "time_basis": "monotonic_seconds_since_task_start", "recording_complete": False}
        try:
            write_json(directory / "manifest.json", manifest)
        except OSError:
            (directory / 'manifest.json.tmp').unlink(missing_ok=True)
            directory.rmdir()
            raise
        self._paths[run_id] = directory
        try:
            (directory / "events.jsonl").touch()
            source_root = PROJECT_ROOT
            model_paths = ('config/robot/collision.yml',
                           'assets/marvin_urdf/marvin_with_grippers.urdf')
            config = {**config, 'robot_model_sha256': {name:
                hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in model_paths}}
            config['camera_calibration_source'] = 'per_view_frozen_tianji_base_capture'
            archive_value(directory, "config", config)
            session = ExperimentSession(directory, manifest, simulation, self.video_factory)
        except Exception as error:
            manifest.update(status="failed", finalized=True, video_status="failed" if record_scene else "disabled")
            manifest["errors"].append("experiment_start_failed:" + type(error).__name__)
            write_json(directory / "manifest.json", manifest)
            raise
        self.sessions[run_id] = session
        return session

    @staticmethod
    def _validate_id(identifier):
        if not isinstance(identifier, str) or not RUN_ID.fullmatch(identifier):
            raise ValueError("invalid_experiment_id")

    def _directory(self, identifier):
        self._validate_id(identifier)
        path = self._paths.get(identifier)
        if path is not None and path.resolve() == path and path.is_dir():
            return path
        self._paths.pop(identifier, None)
        for directory, item in self._archives():
            if item['id'] == identifier:
                return directory
        raise FileNotFoundError("experiment_not_found")

    def file(self, identifier, relative):
        with self._lock:
            if "\\" in relative or ":" in relative or relative.startswith("/") or ".." in Path(relative).parts:
                raise ValueError("invalid_experiment_path")
            directory = self._directory(identifier)
            path = directory / relative
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("invalid_experiment_path")
            if not path.is_file():
                raise FileNotFoundError("experiment_file_not_found")
            return path

    def get(self, identifier):
        with self._lock:
            directory = self._directory(identifier)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            session = self.sessions.get(identifier)
            if session is not None:
                manifest = copy.deepcopy(session.manifest)
            if (directory / DELETE_MARKER).exists():
                manifest["deletion_pending"] = True
            files = []
            for path in sorted(directory.rglob("*")):
                if (path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory.resolve())
                        and not path.name.endswith(".tmp")):
                    files.append({"path": path.relative_to(directory).as_posix(), "size_bytes": path.stat().st_size})
            return {**manifest, **directory_fields(directory, manifest), "files": files, "size_bytes": sum(item["size_bytes"] for item in files),
                    "busy": bool(session and session.busy)}

    def list(self, measure_unindexed=True):
        with self._lock:
            result = []
            for path, item in self._archives():
                files = item.pop("files", None)
                session = self.sessions.get(item['id'])
                item.update(directory_fields(path, item))
                if (path / DELETE_MARKER).exists():
                    item["deletion_pending"] = True
                item["busy"] = bool(session and session.busy)
                if item.get("finalized") and isinstance(files, list) and not item["busy"] and not item.get("deletion_pending"):
                    item["size_bytes"] = (path / "manifest.json").stat().st_size + sum(
                        row["size_bytes"] for row in files if row["path"] != "manifest.json")
                elif measure_unindexed:
                    item = self.get(item['id'])
                    item.pop("files")
                else:
                    item["size_bytes"] = None
                result.append(item)
            return sorted(result, key=lambda item: item["created_at"], reverse=True)

    def activity(self, identifier):
        """Cheap poll token for a growing event log and the independent video finalizer."""
        with self.read_archive(identifier):
            directory = self._directory(identifier)
            session = self.sessions.get(identifier)
            manifest = session.manifest if session else json.loads((directory / 'manifest.json').read_bytes())
            path = directory / 'events.jsonl'
            return {key: manifest.get(key) for key in ('status', 'finalized', 'video_status', 'name')} | directory_fields(directory, manifest) | {
                'busy': bool(session and session.busy), 'events_bytes': path.stat().st_size if path.is_file() else 0}

    def event_snapshot(self, identifier):
        with self.read_archive(identifier):
            try:
                with self.file(identifier, "events.jsonl").open('rb') as stream:
                    content = stream.read()
            except FileNotFoundError:
                manifest = self.activity(identifier)
                if manifest["status"] in ("running", "failed") or not manifest.get("finalized"):
                    return [], 0
                raise
        # Parse outside the store lock. A partial line gets retried when it grows.
        events = []
        for line in content.splitlines():
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    continue
                if event.get('kind') == 'visual_decisions_call':
                    event['kind'] = 'vision_model_call'
                events.append(event)
            except (ValueError, UnicodeDecodeError):
                continue
        return events, len(content)

    def events(self, identifier):
        return self.event_snapshot(identifier)[0]

    def _require_finished(self, identifier):
        if (session := self.sessions.get(identifier)) is not None and session.busy:
            raise ValueError("experiment_busy")
        directory = self._directory(identifier)
        path = directory / "manifest.json"
        if path.is_symlink():
            raise ValueError("invalid_experiment_directory")
        manifest = json.loads(path.read_bytes())
        if manifest.get("id") != identifier:
            raise ValueError("invalid_experiment_directory")
        if (not manifest.get("finalized") or manifest["status"] == "running"
                or manifest.get("video_status") in {"recording", "encoding", "pending", "queued"}):
            raise ValueError("experiment_busy")

    def _require_unused(self, identifier):
        if self._readers.get(identifier, 0):
            raise ValueError("experiment_in_use")

    @contextmanager
    def read_archive(self, identifier):
        """Keep a record in place for the full lifetime of an archive reader."""
        with self._lock:
            if (self._directory(identifier) / DELETE_MARKER).exists():
                raise ValueError("experiment_deletion_in_progress")
            self._readers[identifier] = self._readers.get(identifier, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                remaining = self._readers[identifier] - 1
                if remaining:
                    self._readers[identifier] = remaining
                else:
                    self._readers.pop(identifier)

    @contextmanager
    def read_file(self, identifier, relative):
        """Pin the archive until a file response finishes, including disconnects."""
        with self.read_archive(identifier):
            yield self.file(identifier, relative)

    def save(self, identifier, name=None, folder=None):
        with self._lock:
            self._require_finished(identifier)
            self._require_unused(identifier)
            source = self._directory(identifier)
            if (source / DELETE_MARKER).exists():
                raise ValueError('experiment_deletion_in_progress')
            manifest = json.loads((source / 'manifest.json').read_bytes())
            current = directory_fields(source, manifest)
            selected = current['folder'] if folder is None else folder
            parent = folder_directory(self.root, selected)
            directory = source
            if parent != source.parent:
                # Only replace the empty slot claimed here, even on simultaneous timestamp collisions.
                directory = allocate_directory(parent, manifest['created_at'])
                try:
                    source.replace(directory)
                except OSError:
                    directory.rmdir()
                    raise
            if name is not None:
                manifest['name'] = name.strip() or manifest['instruction']
            manifest.update(folder=selected, retention='saved')
            try:
                write_json(directory / 'manifest.json', manifest)
            except OSError:
                if directory != source:
                    directory.rename(source)
                raise
            self._paths[identifier] = directory
            if (session := self.sessions.get(identifier)) is not None:
                session.directory = directory
                session.manifest = manifest
            return self.get(identifier)

    def discard(self, identifier):
        with self._lock:
            directory = self._directory(identifier)
            if directory.relative_to(self.root).parts[0] != '.pending':
                raise ValueError("saved_experiment_cannot_be_discarded")
            return self.delete(identifier)

    def resume_deletions(self, instance_directory):
        """Use the replay database location and finish interrupted confirmed deletions."""
        with self._lock:
            self.instance_directory = Path(instance_directory).absolute()
            pending = {path.name[len(FINAL_DELETE_PREFIX):] for path in self.root.glob(FINAL_DELETE_PREFIX + "*")
                       if RUN_ID.fullmatch(path.name[len(FINAL_DELETE_PREFIX):])}
            pending.update(item["id"] for path, item in self._archives() if (path / DELETE_MARKER).is_file())
            for identifier in sorted(pending):
                try:
                    self.delete(identifier)
                except (OSError, ValueError):
                    logging.getLogger(__name__).exception("Pending deletion for experiment %s", identifier)

    def delete(self, identifier):
        """Return only after the archive and this run's private state have been removed."""
        from ..orchestration.compilation_memory import CompilationMemory

        self._validate_id(identifier)
        with self._lock:
            final = self.root / (FINAL_DELETE_PREFIX + identifier)
            if os.path.lexists(final):
                # Only the manifest and the intent marker can reach this last step.
                if final.resolve() != final or not final.is_dir() or any(
                        p.name not in {"manifest.json", DELETE_MARKER} for p in final.iterdir()):
                    raise ValueError("invalid_experiment_directory")
                shutil.rmtree(final)
            else:
                directory = self._directory(identifier)
                if directory.resolve() != directory or archive_root(directory) != self.root:
                    raise ValueError("invalid_experiment_directory")
                self._require_unused(identifier)
                with exclusive_archive(directory):
                    self._require_finished(identifier)
                    state = self.instance_directory.parent
                    instances = self.instance_directory / identifier
                    events = state / "event-logs" / (identifier + ".jsonl")
                    compiler = state / "compilation-memory.sqlite3"
                    if any(path.resolve() != path for path in (instances, events, compiler)):
                        raise ValueError("invalid_experiment_storage_path")
                    marker = directory / DELETE_MARKER
                    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
                        raise ValueError("invalid_experiment_directory")
                    marker.touch()
                    CompilationMemory.forget_run(compiler, identifier)
                    if instances.exists():
                        shutil.rmtree(instances)
                    events.unlink(missing_ok=True)
                    # Keep the manifest visible for retries until every payload is gone.
                    for path in directory.iterdir():
                        if path.name in {"manifest.json", DELETE_MARKER}:
                            continue
                        if path.is_symlink() or not path.is_dir():
                            path.unlink()
                        else:
                            shutil.rmtree(path)
                    directory.rename(final)
                    shutil.rmtree(final)
            self.sessions.pop(identifier, None)
            self._paths.pop(identifier, None)
            return {"deleted": True, "recoverable": False}

    def export(self, identifier, mode):
        with self.read_archive(identifier):
            return self._export(identifier, mode)

    def _export(self, identifier, mode):
        self._require_finished(identifier)
        if mode not in {"review", "full"}:
            raise ValueError("invalid_export_mode")
        manifest = self.get(identifier)
        included, omitted = [], []
        for item in manifest["files"]:
            name = item["path"]
            if mode == "review" and (name.endswith((".npz", ".gz")) or name == "robot.jsonl"
                                     or name.startswith(("camera-frames/", "videos/camera_frames/"))):
                omitted.append(name)
            else:
                included.append(item)
        manifest.update(export_mode=mode, omitted_files=omitted, files=included)
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temporary:
            path = Path(temporary.name)
        try:
            with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as package:
                for item in included:
                    name = item["path"]
                    if name != "manifest.json":
                        package.write(self.file(identifier, name), name,
                                      compress_type=ZIP_STORED if name.endswith((".mp4", ".npz")) else ZIP_DEFLATED)
                package.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            return path
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def stop_recording_devices(self):
        for session in list(self.sessions.values()):
            if session.video is not None and session.busy:
                session.video.stop()
                wait = getattr(session.video, 'wait_for_capture_end', None)
                if wait is not None:
                    wait()

    def close(self):
        for session in list(self.sessions.values()):
            if session._finish_thread is not None:
                session._finish_thread.join()
            elif session.busy:
                session.finish({"status": "cancelled"})
