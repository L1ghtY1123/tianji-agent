"""Named table placement and measured support relations."""
import re
import unicodedata

import numpy as np

TABLE_POSITION = 'table-position-A'
TABLE_NAME = '桌面放置位置A'
IN_BOX = '盒内'
ON_OBJECT = '物体上'


def task1_phases(task, selectors):
    """A prior placement identifies the subject. Only the current leg declares the pickup source."""
    phases = {1} if requires_task1(task, selectors) else set()
    subjects = {1: task['target_refs']}
    for phase, step in enumerate(task.get('then_transfers', ()), 2):
        target = step['target']
        prior = target.get('phase') if isinstance(target, dict) else None
        subjects[phase] = subjects.get(prior, ()) if prior else [target]
        leg = {**step, 'supported': task['supported'], 'target_refs': subjects[phase]}
        if requires_task1(leg, selectors):
            phases.add(phase)
    return phases


def requires_task1(task, selectors):
    """Use the operator's requested roles, never an item's observed colour or a whole-sentence match."""
    destination = task.get('work_area_ref') if task.get('processing') else task.get('destination_ref')
    if not task.get('supported') or destination != TABLE_POSITION:
        return False
    if not _pink_from_left_bin(task, selectors):
        raise ValueError('station_a_requires_task1')
    return True


def _pink_from_left_bin(task, selectors):
    by_ref = {s['ref']: s for s in selectors}
    targets = [by_ref.get(ref) for ref in task['target_refs']]
    if not targets or not all(item and item['kind'] == 'object' and item.get('color') == 'pink' for item in targets):
        return False
    source = by_ref.get(task.get('source_ref'))
    if not source or source['kind'] != 'bin':
        return False
    rule = source['selection']
    predicate = rule['predicate']
    if rule['quantifier'] == 'ordinal':
        return (predicate['op'] in {'true', 'robot_left'} and rule.get('axis', 'x') == 'x'
                and rule.get('order', 'ascending') == 'ascending' and rule.get('quantity') == 1)
    if predicate['op'] == 'left_of':
        return by_ref.get(predicate['ref'], {}).get('kind') == 'bin'
    if predicate['op'] == 'and':
        directions = {term['op'] for term in predicate['terms']}
        return 'robot_left' in directions and 'robot_right' not in directions
    return predicate['op'] == 'robot_left'


def position_settings(settings, name):
    if name == TABLE_NAME:
        return {'name': name, 'frame': 'Link_Base',
                'center_world_xy_m': [settings['table_position_a_x_m'], settings['table_position_a_y_m']],
                'size_m': settings['table_position_a_size_m']}
    raise ValueError('unknown_named_position')


PLACEMENT_VERB = re.compile(r'放置?|置于|移[至到入]|送[至到入]|搬[到至]|拿[到至]|搁[到在]|摆[到在放]|装[入进]|投[入进]|丢[入进]|扔[入进]|PUT|PLACE|MOVE|DROP')


def _normalized_positions(clause):
    compact = re.sub(r'\s+', '', unicodedata.normalize('NFKC', clause)).upper()
    compact = re.sub(r'工作台面?|桌(?=上)', '桌面', compact)
    compact = re.sub(r'桌[面子](?:上)?的?(?:放置)?位置(?=[A-Z])', '桌面放置位置', compact)
    compact = re.sub(r'桌(?:[面子]上?|上)的?(?:工位|点位)?A(?=点|中心|区|范围|处|[。.!！]*$)', '桌面放置位置A', compact)
    compact = re.sub(r'(?:TABLE(?:TOP)?(?:POINT|STATION)A|(?:POINT|STATION)AON(?:THE)?TABLE(?:TOP)?)', '桌面放置位置A点', compact)
    compact = re.sub(r'(?:盒子(?:里面|里|内部|内|中)?|盒内)的?(?:放置)?位置(?=[A-Z])', '盒子放置位置', compact)
    return compact


def destination_words(clause):
    compact = _normalized_positions(clause)
    verbs = re.sub(r'(?:桌[面子]|盒子)放置位置[A-Z]|放置点', lambda m: '_' * len(m.group()), compact)
    matches = list(PLACEMENT_VERB.finditer(verbs))
    if not matches:
        return ''
    verb = matches[-1]
    if re.search(r'(?:不要|禁止|勿|不得|别|不能)[^，。；;]*$', compact[:verb.start()]):
        return ''
    tail = compact[verb.end():]
    return re.sub(r'(?:盒子(?:里面|里|内部|内|中)?的)?盒子放置位置A(?:区域内|区域|里面|内|里|处)?(?=[。.!！]*$)', '盒子里', tail)


def bare_box_destination(clause):
    tail = destination_words(clause).rstrip('。.!！')
    return bool(re.fullmatch(r'(?:到|置|在|入|进|至|回|于|TO|AT|IN|INTO)*[盒箱]子?(?:里面|内部|里|内|中)?', tail))


# “放进右盒后再取” ends a placement. “右盒后方” is still part of a location.
# A space in "桌面 A 点" cannot terminate an ordinary table quote.
def named_position_polygon(config):
    """Return the configured acceptance square in the base frame, independent of the table outline."""
    if config['frame'] != 'Link_Base':
        raise ValueError('named_position_requires_registered_frame')
    center = np.asarray(config['center_world_xy_m'], float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('invalid_named_position_center')
    size = float(config['size_m'])
    if not np.isfinite(size) or size <= 0:
        raise ValueError('invalid_named_position_geometry')
    offsets = size / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    return (center + offsets).tolist()
