"""Check package dependency directions without importing the robot application."""
import ast
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'src' / 'tianji_agent'


def imports(node, package):
    if isinstance(node, ast.Import):
        yield from (item.name for item in node.names)
    elif isinstance(node, ast.ImportFrom):
        module = resolve_name('.' * node.level + (node.module or ''), package)
        if node.module is None or module == 'tianji_agent':
            yield from (module + '.' + item.name for item in node.names)
        else:
            yield module


def check_layers(root=ROOT):
    errors = []
    graph = TopologicalSorter()
    files = sorted(root.rglob('*.py'))
    for path in files:
        relative = path.relative_to(root)
        name = '.'.join(relative.with_suffix('').parts)
        module = name.removesuffix('.__init__')
        package = '.'.join(('tianji_agent', *relative.parts[:-1]))
        layer = module.split('.')[0]
        motion = layer in {'scene', 'planning'} or module in {'runtime.scene_publication', 'robot_skills.return_pose'}
        ledger = module == 'runtime.task_ledger' or module.startswith('runtime.task_ledger.')
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            for target in imports(node, package):
                if not target.startswith('tianji_agent.'):
                    continue
                target = target.removeprefix('tianji_agent.')
                other = target.split('.')[0]
                if other != layer:
                    graph.add(layer, other)
                if ledger:
                    allowed = (target.startswith('runtime.task_ledger.')
                               or target in {'robot.transfer_receipts', 'task_graph.placement',
                                             'workcell.unpack', 'workcell.named_positions'})
                elif layer == 'memory':
                    allowed = other in {'memory', 'geometry'} or target in {
                        'robot.contracts', 'robot.transfer_receipts', 'algorithm_clients.errors'}
                elif module == 'runtime.return_geometry':
                    allowed = target in {'perception.geometry.cameras', 'robot.contracts', 'robot.errors', 'runtime.release'}
                elif module in {'runtime.placement_review', 'runtime.unpack_review', 'runtime.motion_measurement'}:
                    allowed = other != 'scene' and target not in {'runtime.scene_publication', 'runtime.return_geometry'}
                elif layer == 'geometry':
                    allowed = other == 'geometry' or target == 'robot.frames'
                elif layer == 'perception' and other == 'memory':
                    allowed = target == 'memory.contracts'
                elif layer in {'scene', 'planning', 'algorithm_clients'}:
                    allowed = other not in {'memory', 'runtime'}
                else:
                    allowed = True
                if motion and (other == 'orchestration' or target.startswith('perception.instances')):
                    allowed = False
                if not allowed:
                    errors.append(f'{relative}:{node.lineno} forbidden import {target}')
            if motion and isinstance(node, ast.Constant) and node.value == 'visual_identity':
                errors.append(f'{relative}:{node.lineno} motion must consume committed measurements')
            if layer == 'memory' and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in {'NO_BIND', 'visual_identity', 'responses_scene_assignment', 'assignments'}:
                    errors.append(f'{relative}:{node.lineno} model protocol in physical memory: {node.value}')
            if (layer != 'memory' and isinstance(node, ast.Attribute) and node.attr in {'geometry', '_geometry'}
                    and isinstance(node.value, ast.Attribute) and node.value.attr == 'memory'):
                errors.append(f'{relative}:{node.lineno} query geometry through MemoryManager')
            if (layer == 'memory' or module == 'runtime.scene_publication') and isinstance(node, ast.Attribute):
                if node.attr == 'task_progress':
                    errors.append(f'{relative}:{node.lineno} task ledger accessed by physical state')
    try:
        graph.prepare()
    except CycleError as error:
        errors.append('package cycle: ' + ' -> '.join(error.args[1]))
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Layer checks passed for {len(files)} modules.')


if __name__ == '__main__':
    check_layers()
