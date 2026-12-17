"""Reproducible versions for model evidence, independent of task identities."""
from ..paths import PACKAGE_ROOT, PROJECT_ROOT
import hashlib
import json
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

DECISION_INPUT_VERSION = 'responses-scene-assignment-v1'


def evidence_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def implementation_manifest():
    """Freeze the running process's source/configuration version, never its secrets."""
    package = PACKAGE_ROOT
    root = PROJECT_ROOT
    paths = [*package.rglob('*.py'), *root.joinpath('config/task-graphs').rglob('*.json')]
    paths.extend(root.joinpath('skills').rglob('SKILL.md'))
    paths.extend(root / path for path in (
        'config/workcell/cad-bindings.json', 'config/workcell/assumptions.json',
        'config/robot/collision.yml'))
    files = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(paths) if path.is_file()}
    for name in ('tianji_agent.algorithm_clients.curobov2fast', 'graspgen_service', 'sam3_service', 'foundationpose_service'):
        spec = find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            files['algorithm-services/' + name] = 'unavailable'
            continue
        service = Path(next(iter(spec.submodule_search_locations)))
        files.update({'algorithm-services/' + name + '/' + path.relative_to(service).as_posix():
                      hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(service.rglob('*.py'))})
    return {'implementation_sha256': evidence_digest(files), 'files': files,
            'decision_input_version': DECISION_INPUT_VERSION}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
        default=lambda item: item.tolist()).encode()).hexdigest()
