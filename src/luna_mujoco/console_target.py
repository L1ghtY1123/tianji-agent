"""Publish the console's selected Base endpoint without interrupting other archive workers."""
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


KEYS = ("LUNA_BASE_URL", "LUNA_BASE_PUBLIC_URL")


def publish(path, environment):
    target = {key: environment[key] for key in KEYS}
    if path.exists() and json.loads(path.read_text()) == target:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as pending:
        json.dump(target, pending)
    os.replace(pending.name, path)


def apply(path):
    if path.is_file():
        values = json.loads(path.read_text())
        if isinstance(values, dict):
            values.pop("LUNA_SIMULATION_SCENE_URL", None)
        if set(values) != set(KEYS) or not all(isinstance(values[k], str) for k in KEYS):
            raise ValueError("invalid console Base endpoint settings")
        os.environ.update(values)


if __name__ == "__main__":
    publish(Path(sys.argv[1]), json.load(sys.stdin)["services"]["web"]["environment"])

