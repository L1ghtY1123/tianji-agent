"""Tianji Base RAG encoder counts. Commands and observations are separate."""

CLOSED_TARGET = 0
OPEN_TARGET = 10050
ENDPOINT_TOLERANCE_COUNTS = 50
CLOSED_BELOW = 300
# An open command accepts the inclusive ±50 endpoint tolerance. Post-lift
# verification has its own historical threshold (10000 still means held).
OPEN_ENDPOINT_ABOVE = OPEN_TARGET - ENDPOINT_TOLERANCE_COUNTS - 1
OPEN_ABOVE = 10000
HOLDING_POSITION_RULE = 'Base 实测 position_counts 越大，夹爪越开。0 是闭合目标，10050 是张开目标。抬升后超过 10000 视为异常全开并停止，300 至 10000（含边界）判持物，小于 300 用执行臂腕图判断。'


def measured_counts(sample):
    counts = sample.get('position_counts')
    if type(counts) is int and 0 <= counts <= OPEN_TARGET:
        return counts
    return None


def position_state(counts, *, open_above=OPEN_ENDPOINT_ABOVE):
    if type(counts) is not int or not 0 <= counts <= OPEN_TARGET:
        return None
    if counts < CLOSED_BELOW:
        return 'fully_closed'
    if counts > open_above:
        return 'fully_open'
    return 'partially_closed'


def gripper_feedback_state(capture, arm, *, opening=False):
    """Present same-capture joint feedback without deriving a holding verdict."""
    feedback = capture.get('arms', {}).get(arm, {})
    counts = feedback.get('gripper_position_counts')
    open_above = OPEN_ENDPOINT_ABOVE if opening else OPEN_ABOVE
    state = position_state(counts, open_above=open_above)
    result = {'observation_id': capture['observation_id'], 'generation': capture.get('generation'),
              'measured_time_s': feedback.get('gripper_measured_time_s'),
              'time_s': capture.get('time'), 'arm': arm, 'interpretation': HOLDING_POSITION_RULE}
    if state is None:
        result['measured'] = {'status': 'unavailable'}
    else:
        result['measured'] = {'source': 'tianji_base', 'position_counts': counts,
            'raw_position_counts': feedback.get('gripper_raw_position_counts'), 'position_state': state,
            'fully_open_above_counts': open_above, 'fully_closed_below_counts': CLOSED_BELOW}
    commanded = feedback.get('gripper_closed_command')
    if type(commanded) is bool:
        result['command'] = {'full_close_requested': commanded,
            'meaning': '是否下发到机械全闭端的目标。命令只说明动作意图，持物判断使用实测位置。'}
    return result
