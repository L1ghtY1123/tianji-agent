"""Named table placement and measured support relations."""
import re
import unicodedata

import numpy as np

from ..task_graph.task_instruction import task_text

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
DESTINATION_END = (r'(?!\s+(?:的\s*)?(?:(?:放置)?位置|工位|点位)?\s*[AaＡａ](?![a-zA-Z]))'
                   r'(?=$|[。.!！？，,；;\s]|然后|之后|以后|并|再'
                   r'|后(?:[。.!！？，,；;\s]|再|才|就|继续|接着|开始|回到|返回))')


def _placement_rank(clause):
    """Cross-check an explicit event ordinal, leaving unrecognized phrasing undecided."""
    ranks = set()
    for term in re.findall(r'(?:第\s*(?:[1-9]\d*|[一二三四五六七八九十])|最后一|首)(?=\s*[件个次只块])', clause):
        term = term.replace(' ', '')
        if term == '最后一':
            ranks.add(-1)
        elif term == '首':
            ranks.add(1)
        else:
            n = term[1:].strip()
            ranks.add(int(n) if n.isdecimal() else '一二三四五六七八九十'.index(n) + 1)
    return ranks.pop() if len(ranks) == 1 else None


def validate_placement_language(plan):
    action = task_text(plan.task.instruction)
    kinds = {s.ref: s.kind for s in plan.task_selectors}
    box_count = sum(d.declared_count or 1 for d in plan.declared_objects if d.kind == 'bin')
    later = [plan.task.transfer_task(step, step.target if isinstance(step.target, str) else '$item')
             for step in plan.task.then_transfers]
    if later:
        offset = 0
        for index, stage in enumerate([plan.task, *later]):
            quote = stage.placement_quote or ''
            start = action.find(quote, offset)
            if start < 0 or not quote:
                raise ValueError('transfer_clause_order_conflict')
            end = start + len(quote)
            if index:
                target = plan.task.then_transfers[index - 1].target
                if not isinstance(target, str):
                    rank = _placement_rank(action[offset:end])
                    if rank is not None and rank != target.ordinal:
                        raise ValueError('transfer_event_order_conflict')
            offset = end
    for task in (plan.task, *later, *(node.task for node in plan.graph.subgraphs if node.task)):
        if task.supported:
            from .pose_language import validate_pose_requests
            validate_pose_requests(task, action)
            # Only the input leg can end at A. Processing has a separate product destination.
            other = task.destination_ref if task.processing else task.work_area_ref
            if (TABLE_POSITION in (task.source_ref, other, *task.allowed_intermediate_refs)
                    or any(c.reference_ref == TABLE_POSITION for c in task.placement_conditions)):
                raise ValueError('station_a_requires_task1')
            if ('vla_unpack' in task.processing and TABLE_POSITION in {task.work_area_ref, *task.allowed_intermediate_refs}
                    and TABLE_NAME not in _normalized_positions(action)):
                raise ValueError('unrequested_unpack_staging:use_observed_input_without_station_a')
        if not task.supported or not task.destination_ref:
            continue
        dst = task.destination_ref
        clause = task.placement_quote
        tail = destination_words(clause).rstrip('。.!！')
        end_of_destination = re.search(re.escape(clause.rstrip('。.!！')) + DESTINATION_END, action)
        in_action = bool(clause and clause in action and tail and end_of_destination and
                         not re.search(r'(?:不要|禁止|勿|不得|别|不能)\s*$', action.split(clause, 1)[0]))
        if TABLE_NAME in tail and dst != TABLE_POSITION:
            raise ValueError('station_a_requires_task1')
        if task.placement_position == '普通桌面':
            if not in_action or kinds.get(dst) != 'table' or not re.search(r'桌(?:面|子(?:的)?(?:上|中心|中央))', tail) or re.search(r'位置[A-Z]', tail):
                raise ValueError('ordinary_table_requires_explicit_measured_table')
            continue
        if task.placement_position == '空间关系':
            if not in_action or not task.placement_conditions:
                raise ValueError('relative_placement_requires_quoted_destination')
            continue
        if task.placement_position in (IN_BOX, ON_OBJECT):
            if not in_action or re.search(r'[，。；;！？]|放置位置[A-Z]', tail):
                raise ValueError('放置关系需要动作中的明确目的地')
            if task.placement_position == IN_BOX:
                if kinds.get(dst) != 'bin' or not re.search(r'[盒箱]子?(?:里面|内部|底面?|里|内|中)?(?:的?(?:正中间|正中|中心点?|中央))?$', tail):
                    raise ValueError('盒内任务需要指明目标盒子')
                if box_count > 1 and bare_box_destination(clause):
                    raise ValueError('多个盒子可用，请指明目标盒子，例如右侧盒子')
            elif kinds.get(dst) not in {'object', 'cube', 'sphere', 'cylinder'} or not re.search(r'(?:上面|顶面|顶部|上)(?:的?(?:正中间|正中|中心点?|中央))?$', tail):
                raise ValueError('叠放任务需要指明承托物体')
            continue
        if dst == TABLE_POSITION or kinds.get(dst) == 'table':
            name = TABLE_NAME
        elif task.processing and dst == task.work_area_ref and not task.placement_position:
            continue
        else:
            raise ValueError('最终放置动作需要命名目的位置')
        if (task.placement_position != name or not in_action
                or not re.search(re.escape(name) + r'(?:的?(?:中心点?|中央)|点|区域内|区域|范围内|里面|内|里|处)?$', tail)
                or re.search(r'[，。；;！？]', tail.split(name)[0]) or re.search(r'位置[B-Z]', tail)
                or (name == TABLE_NAME and dst != TABLE_POSITION)):
            raise ValueError('请在放置动作中指明目的地，例如桌面位置A或右侧盒子')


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
