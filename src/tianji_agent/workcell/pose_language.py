"""Validate the placement directives compiled by Responses against the operator's own words."""
import re
import unicodedata

from .named_positions import TABLE_NAME, TABLE_POSITION, destination_words

MOVE = re.compile(r'放(?:到|置到|在|入|进|至|回)|置于|送(?:到|至|入)|移(?:到|入|至)|\b(?:put|place|move)\b', re.I)
NEXT = re.compile(r'然后|随后|接着|再(?:把|将)|\bthen\b', re.I)
PRESERVE = re.compile(
    r'(?:位姿|姿态|朝向|方向|角度|取向|旋转)[^，。；;,!！?？\n]{0,12}(?:不变|保持|相同|一致|不动|不改)'
    r'|(?:保持|保留|维持|沿用|维系|不要改变|不改变|不更改)[^，。；;,!！?？\n]{0,12}(?:位姿|姿态|朝向|方向|角度|取向)'
    r'|(?:不(?:要|得|用)?|禁止|勿)(?:再)?(?:旋转|转动|翻转)|原(?:姿|朝向|方向)(?:放置|摆放)?'
    r'|(?:keep|maintain|preserve|same|unchanged|without changing).{0,32}(?:orientation|attitude|rotation)'
    r'|(?:orientation|attitude|rotation).{0,20}(?:unchanged|the same)|(?:do not|without) rotat', re.I)
NO_REQUIREMENT = re.compile(r'(?:不用|不必|无需|无须|不需(?:要)?|没有要求|不要求|无需强制|不强制|尽量|尽可能|最好|优先|有条件时|可以考虑|if possible|preferably|不要保持|不必保持|no need to|need not|do not (?:keep|preserve)).{0,15}$', re.I)
AREA = re.compile(r'(?:位置|点位)?\s*A\s*(?:的)?(?:区域|区内|范围|附近|周围|任意)|\barea\s+A\b', re.I)
CENTER = re.compile(r'中心(?:点|位置)?|中央|正中|正中间|中点|\bcent(?:er|re)\b', re.I)
NUM = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+))'
UNIT = r'(毫米|厘米|米|mm|cm|m)(?![A-Za-z])'

def quoted_base_xy(quote):
    text = unicodedata.normalize('NFKC', quote).lower()
    if not re.search(r'基座(?:坐标系)?|link[_ ]base|\bbase frame\b', text):
        raise ValueError('placement_xy_requires_base_frame')
    scales = {'m': 1., '米': 1., 'cm': .01, '厘米': .01, 'mm': .001, '毫米': .001}
    pair = re.search(r'[\(（]\s*' + NUM + r'\s*[,，]\s*' + NUM + r'\s*[\)）]\s*' + UNIT, text)
    if pair:
        return [float(pair[i]) * scales[pair[3]] for i in (1, 2)]
    coords = []
    for axis in 'xy':
        matches = re.findall(r'\b' + axis + r'\s*[=:：]?\s*' + NUM + r'\s*' + UNIT, text)
        if len(matches) != 1:
            raise ValueError('placement_xy_requires_two_coordinates_with_units')
        value, unit = matches[0]
        coords.append(float(value) * scales[unit])
    return coords


def same_transfer_quote(action, clause, evidence, *, orientation=False):
    """A nearby qualifier may precede or follow the placement, without crossing another transfer."""
    if not clause or not evidence:
        return False
    # A model may quote a whole sentence. Bind the actual orientation words even
    # when the quotation happens to span both the first and the second transfer.
    spans = [m.span() for m in PRESERVE.finditer(evidence)] if orientation else [(0, len(evidence))]
    for move in re.finditer(re.escape(clause), action):
        for match in re.finditer(re.escape(evidence), action):
            for left, right in spans:
                lo, hi = match.start() + left, match.start() + right
                between = (action[hi:move.start()] if hi <= move.start() else
                           action[move.end():lo] if move.end() <= lo else '')
                if MOVE.search(between) or NEXT.search(between):
                    continue
                if orientation:
                    prefix = re.split(r'[，,。；;！!\\n]', action[max(0, lo - 22):lo])[-1]
                    if NO_REQUIREMENT.search(prefix) or re.search(
                            r'不要保持|不需要保持|无需保持|不必保持|不要求保持', action[lo:hi]):
                        continue
                return True
    return False


def validate_pose_requests(task, action):
    seen = set()
    for request in task.placement_pose_requests:
        key = (request.destination_ref, request.visit)
        if key in seen or request.destination_ref not in {task.destination_ref, task.work_area_ref, *task.allowed_intermediate_refs}:
            raise ValueError('placement_pose_request_requires_unique_authorized_transfer')
        seen.add(key)
        clause = request.placement_quote
        if clause not in action or not destination_words(clause):
            raise ValueError('placement_pose_request_requires_exact_transfer_clause')
        point, phrase = request.point_kind, request.point_quote
        if bool(point) != bool(phrase) or (phrase and not same_transfer_quote(action, clause, phrase)):
            raise ValueError('placement_point_requires_its_own_operator_quote')
        orientation = request.keep_orientation_quote
        if point == 'registered_point' and (request.destination_ref != TABLE_POSITION or TABLE_NAME not in destination_words(clause)
                                            or not re.search(r'(?:位置|点位|工位|桌面|station|point)\s*A|A\s*(?:点|中心)', phrase, re.I)
                                            or (not orientation and not re.search(r'点|中心|中央|point|cent(?:er|re)', phrase, re.I))
                                            or AREA.search(clause) or AREA.search(phrase)):
            raise ValueError('registered_point_must_name_bound_station_point')
        if point == 'support_center' and not CENTER.search(phrase):
            raise ValueError('support_center_requires_explicit_center')
        if point == 'base_xy':
            quoted_base_xy(phrase)
        if orientation and not same_transfer_quote(action, clause, orientation, orientation=True):
            raise ValueError('placement_orientation_requires_affirmative_quote_for_this_transfer')
        if not point and not orientation:
            raise ValueError('empty_placement_pose_request')

    # Responses owns the interpretation. A supported, affirmative operator constraint
    # cannot silently disappear from a direct transfer during graph compilation.
    clause = task.placement_quote
    if not task.destination_ref or not clause or not destination_words(clause) or action.count(clause) != 1:
        return
    requests = [r for r in task.placement_pose_requests if r.destination_ref == task.destination_ref]
    for match in PRESERVE.finditer(action):
        if same_transfer_quote(action, clause, match.group(), orientation=True):
            if not any(r.keep_orientation_quote for r in requests):
                raise ValueError('copy_explicit_keep_orientation_into_placement_pose_requests')
    tail = destination_words(clause)
    if re.search(r'原位|原处|原来(?:的)?位置|最初(?:的)?位置|original (?:place|position)', tail, re.I):
        if not any(c.relation == 'same_position' for c in task.placement_conditions) and not re.search(
                r'左|右|前|后|上方|下方|旁|left|right|beside|front|behind', tail, re.I):
            raise ValueError('original_position_requires_measured_history')
    point_in_clause = (bool(re.search(TABLE_NAME + r'(?:点|中心)', tail)) or bool(CENTER.search(tail)))
    if point_in_clause and not any(r.point_kind for r in requests):
        raise ValueError('copy_explicit_point_into_placement_pose_requests')
