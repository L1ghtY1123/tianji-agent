"""Named table placement and measured support relations."""
import re
import unicodedata

import numpy as np
from scipy.spatial import ConvexHull

from .core.scene_scope import scene_sections

TABLE_POSITION = 'table-position-A'
TABLE_NAME = '桌面放置位置A'
IN_BOX = '盒内'
ON_OBJECT = '物体上'


def position_settings(settings, name):
    if name == TABLE_NAME:
        return {'name': name, 'frame': 'Link_Base',
                'center_world_xy_m': [settings['table_position_a_x_m'], settings['table_position_a_y_m']],
                'size_m': settings['table_position_a_size_m']}
    raise ValueError('unknown_named_position')


PLACEMENT_VERB = re.compile(r'放置?|置于|移[至到入]|送[至到入]|摆[到在放]|装[入进]|投[入进]|丢[入进]|扔[入进]|PUT|PLACE|MOVE|DROP')


def destination_words(clause):
    compact = re.sub(r'\s+', '', unicodedata.normalize('NFKC', clause)).upper()
    compact = re.sub(r'桌[面子](?:上)?的?(?:放置)?位置(?=[A-Z])', '桌面放置位置', compact)
    compact = re.sub(r'(?:盒子(?:里面|里|内部|内|中)?|盒内)的?(?:放置)?位置(?=[A-Z])', '盒子放置位置', compact)
    verbs = re.sub(r'(桌[面子]|盒子)放置位置[A-Z]', lambda m: '_' * len(m.group()), compact)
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
    return bool(re.fullmatch(r'(?:到|置|在|入|进|至|回|于|TO|AT|IN|INTO)*盒子?(?:里面|内部|里|内|中)?', tail))


def validate_placement_language(plan):
    _, action = scene_sections(plan.task.instruction)
    kinds = {s.ref: s.kind for s in plan.task_selectors}
    box_count = sum(d.declared_count or 1 for d in plan.declared_objects if d.kind == 'bin')
    for task in (plan.task, *(node.task for node in plan.graph.subgraphs if node.task)):
        if not task.supported or not task.destination_ref:
            continue
        dst = task.destination_ref
        clause = task.placement_quote
        tail = destination_words(clause).rstrip('。.!！')
        end_of_destination = re.search(re.escape(clause.rstrip('。.!！')) +
                                       r'(?=$|[。.!！？，,；;\s]|然后|之后|以后|并|再)', action)
        in_action = bool(clause and clause in action and tail and end_of_destination and
                         not re.search(r'(?:不要|禁止|勿|不得|别|不能)\s*$', action.split(clause, 1)[0]))
        if task.placement_position == '空间关系':
            if not in_action or not task.placement_conditions:
                raise ValueError('relative_placement_requires_quoted_destination')
            continue
        if task.placement_position in (IN_BOX, ON_OBJECT):
            if not in_action or re.search(r'[，。；;！？]|放置位置[A-Z]', tail):
                raise ValueError('放置关系需要动作中的明确目的地')
            if task.placement_position == IN_BOX:
                if kinds.get(dst) != 'bin' or not re.search(r'盒子?(?:里面|内部|里|内|中)?$', tail):
                    raise ValueError('盒内任务需要指明目标盒子')
                if box_count > 1 and bare_box_destination(clause):
                    raise ValueError('多个盒子可用，请指明目标盒子，例如右侧盒子')
            elif kinds.get(dst) not in {'object', 'cube', 'sphere', 'cylinder'} or not re.search(r'(?:上面|顶面|顶部|上)$', tail):
                raise ValueError('叠放任务需要指明承托物体')
            continue
        if dst == TABLE_POSITION or kinds.get(dst) == 'table':
            name = TABLE_NAME
        elif task.processing and dst == task.work_area_ref and not task.placement_position:
            continue
        else:
            raise ValueError('最终放置动作需要命名目的位置')
        if (task.placement_position != name or not in_action
                or not re.search(re.escape(name) + r'(?:区域内|区域|里面|内|里|处)?$', tail)
                or re.search(r'[，。；;！？]', tail.split(name)[0]) or re.search(r'位置[B-Z]', tail)
                or (name == TABLE_NAME and dst != TABLE_POSITION)):
            raise ValueError('请在放置动作中指明目的地，例如桌面位置A或右侧盒子')


def square_on_support(config, support_polygon):
    """Return this exposure's projected square. Input config retains the original frame."""
    size = float(config['size_m'])
    polygon = np.asarray(support_polygon, float)
    if not np.isfinite(size) or size <= 0 or polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3:
        raise ValueError('invalid_named_position_geometry')
    offsets = size / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    if config['frame'] == 'Link_Base':
        center = np.asarray(config['center_world_xy_m'], float)
        corners = center + offsets
    else:
        raise ValueError('named_position_requires_registered_frame')
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('invalid_named_position_center')
    hull = ConvexHull(polygon)
    if np.any(corners @ hull.equations[:, :2].T + hull.equations[:, 2] > 1e-8):
        raise ValueError('named_position_exceeds_measured_support:' + config['name'])
    return {**config, 'center_world_xy_m': center.tolist(), 'region_polygon_world_xy_m': corners.tolist()}
