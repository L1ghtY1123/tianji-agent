"""Move persistent Agent state into the current layout at service startup."""
import argparse
import fcntl
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

RUN_ID = re.compile(r"[0-9a-f]{32}")


def move_plan(root):
    old_runs = root / "runs"
    state = root / "state"
    settings = root / "settings"
    compiler_db = old_runs / "compilation-memory.sqlite3"
    moves = [
        (compiler_db, state / compiler_db.name),
        (root / "planning-settings.json", settings / "planning.json"),
    ]
    old_base = root / "web-target/active.json"
    new_base = settings / "base.json"
    if old_base.is_file():
        # The launcher may have already published an explicitly selected Base.
        if new_base.is_file():
            moves.append((old_base, settings / "base-before-upgrade.json"))
        else:
            moves.append((old_base, new_base))

    instances = old_runs / "instances"
    if instances.is_dir():
        for directory in sorted(instances.iterdir()):
            if RUN_ID.fullmatch(directory.name):
                moves.append((directory, state / "instances" / directory.name))
    if old_runs.is_dir():
        for log in sorted(old_runs.glob("*.jsonl")):
            if RUN_ID.fullmatch(log.stem):
                moves.append((log, state / "event-logs" / log.name))
    return [(src, dst) for src, dst in moves if os.path.lexists(src)]


def checkpoint_database(path):
    # A SQLite WAL belongs to the database. Flush it before moving the main file.
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as db:
        db.execute("BEGIN IMMEDIATE")
        db.rollback()
        if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise RuntimeError(f"SQLite database is in use: {path}")
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.is_file() and sidecar.stat().st_size:
            raise RuntimeError(f"SQLite journal still contains state: {sidecar}")


def upgrade(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # All upgrades sharing this volume serialize without creating a persistent lock file.
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        moves = move_plan(root)
        for src, dst in moves:
            if (src.is_symlink() or src.resolve() != src or dst.parent.resolve() != dst.parent
                    or os.path.lexists(dst)):
                raise RuntimeError(f"Conflicting state paths: {src} -> {dst}")
            if src.name == "compilation-memory.sqlite3":
                if any(os.path.lexists(dst.with_name(dst.name + suffix)) for suffix in ("-wal", "-shm", "-journal")):
                    raise RuntimeError(f"Destination has a SQLite journal: {dst}")
            if src.suffix == ".json":
                json.loads(src.read_bytes())
        for src, dst in moves:
            if src.name == "compilation-memory.sqlite3":
                checkpoint_database(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
        # Each instance moves with its SQLite sidecars. Unrecognized files stay with their owner.
        for directory in (root / "runs/instances", root / "runs", root / "web-target"):
            if directory.is_dir() and directory.resolve() == directory and not any(directory.iterdir()):
                directory.rmdir()
        return len(moves)
    finally:
        os.close(descriptor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path)
    count = upgrade(parser.parse_args().data_directory)
    if count:
        print(f"Migrated {count} persistent Agent state entries.")

