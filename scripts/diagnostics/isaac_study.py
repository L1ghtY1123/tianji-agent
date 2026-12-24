"""Prepare the M6 Isaac study through the Agent scene editor. Never starts a robot task."""
import argparse
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
BOOK = json.loads(Path(__file__).with_suffix('.json').read_bytes())
CASES = BOOK['cases']
SCENE = 'http://127.0.0.1:8350/api/simulation-scene'


def layout(case, number):
    """Positions are in Link_Base. Only the scene editor sees the physical configuration."""
    variant = BOOK['variants'][number]
    dx, dy = variant['offset_mm']
    pattern = CASES[case]['layout']
    objects = list(BOOK['fixtures'])

    def add(color, xy, angle, *, role='block', size=None, fixed=False):
        item = dict(BOOK['blocks'][color])
        if size:
            item.update(size_m=size, id=item['id'].replace('block', role),
                        label=item['label'][:2] + ('挡条' if fixed else '长条积木'))
        x, y = xy
        half = math.radians(angle) / 2
        z = .553 + item['size_m'][2] / 2 + (0 if fixed else .002)
        item.update(fixed=fixed, gravity_enabled=not fixed,
                    pose_wxyz=[(x + dx) / 1000, (y + dy) / 1000, round(z, 6),
                               math.cos(half), 0, 0, math.sin(half)])
        objects.append(item)

    if pattern in ('wide', 'narrow'):
        add('r', (495, -225), variant['bar_deg'], role='bar', size=[.116, .040, .060])
        half_gap = 80 if pattern == 'wide' else 46
        for color, sign in [('g', 1), ('y', -1)]:
            add(color, (540, 60 + sign * (half_gap + 16)), 0, role='rail',
                size=[.32, .032, .026], fixed=True)
    else:
        colors = {'single': 'r', 'pair': variant['pair'], 'trio': variant['trio'],
                  'source_a': 'r-y', 'source_b': '-ry', 'three_sites': 'r-yg'}[pattern]
        for color, xy in zip(colors, BOOK['sites_mm']):
            if color != '-':
                add(color, xy, variant['yaw_deg'])
    return {'schema_version': 1, 'objects': objects}


def request(payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    http = build_opener(ProxyHandler({}))
    try:
        with http.open(Request(SCENE, body, {'Content-Type': 'application/json'}), timeout=45) as response:
            return json.load(response)
    except HTTPError as error:
        raise SystemExit(error.read().decode()) from error


def change(args):
    image = subprocess.check_output(['docker', 'inspect', 'tianji-simulation-guangyu',
                                     '--format', '{{.Config.Image}}'], text=True)
    if 'tianji-isaac-headless' not in image:
        raise SystemExit('当前容器不是本工作站的 Isaac。')
    state = request()
    if not (state.get('runtime_mode') == 'simulation' and state.get('provider') == 'tianji-simulation'
            and state.get('editable') and state.get('ready') and not state.get('apply_error')
            and state['config_revision'] == state['applied_revision']):
        raise SystemExit('请确认仿真空闲、双臂下使能，场景已经生效。')
    current = state['configuration']
    if args.restore:
        record = json.loads(args.restore.read_bytes())
        if (record['instance_id'] != state['instance_id']
                or layout(record['case'], record['number']) != current):
            raise SystemExit('仿真实例或当前实验布局已改变，保留现场。')
        target = record['before']
    else:
        by_id = {item['id']: item for item in current['objects']}
        if any(by_id.get(item['id']) != item for item in BOOK['fixtures']):
            raise SystemExit('桌面或双盒与方案不一致，保留现场。')
        target = layout(args.case, args.number)
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        path = ROOT / 'data' / 'isaac-study' / f'{stamp}-{args.case}-{args.number:02d}.json'
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(dict(instance_id=state['instance_id'], before=current, case=args.case,
                           number=args.number), stream, ensure_ascii=False, indent=2)
        print('恢复原布局命令', flush=True)
        print('python3 scripts/diagnostics/isaac_study.py --restore', path.relative_to(ROOT), flush=True)
    revision = request({'configuration': target, 'expected_revision': state['config_revision']})['config_revision']
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        updated = request()
        if updated['instance_id'] != state['instance_id'] or updated['config_revision'] != revision:
            raise SystemExit('仿真实例或场景版本已变化。')
        if updated.get('apply_error'):
            raise SystemExit(updated['apply_error'])
        if updated['ready'] and updated['applied_revision'] == revision:
            if updated['configuration'] != target:
                raise SystemExit('配置回读不一致。')
            print('已核对场景版本', revision)
            return
        time.sleep(.5)
    raise SystemExit('未确认场景生效，请在工作台查看现场。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='?', choices=CASES)
    parser.add_argument('number', type=int, nargs='?', default=0, choices=range(len(BOOK['variants'])))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true', help='在空闲 Isaac 中备份并加载布局')
    mode.add_argument('--restore', type=Path, help='恢复本次布局对应的备份')
    args = parser.parse_args()
    if args.restore:
        if args.case:
            parser.error('恢复时只指定备份。')
        change(args)
    elif args.case:
        if args.apply:
            change(args)
            print(CASES[args.case]['instruction'])
        else:
            print(json.dumps(layout(args.case, args.number), ensure_ascii=False, indent=2))
    elif args.apply:
        parser.error('请指定实验编号。')
    else:
        for key, case in CASES.items():
            print(key, case['label'], case['instruction'])


if __name__ == '__main__':
    main()
