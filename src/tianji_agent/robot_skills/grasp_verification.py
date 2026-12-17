"""Separate post-Lift gripper presence from the identity of the held subject."""

import math

from ..task_graph.decisions import ChoiceRequest
from ..robot.gripper import CLOSED_BELOW, OPEN_ABOVE, OPEN_ENDPOINT_ABOVE, position_state

WRIST_CAMERAS = {'A': '2', 'B': '1'}

HOLDING_POSITION_RULE = 'Base 实测 position_counts 越大，夹爪越开。0 是闭合目标，10050 是张开目标。抬升后超过 10000 视为异常全开并停止，300 至 10000（含边界）判持物，小于 300 用执行臂腕图判断。'


def inherit_grasp_identity(holding, execution, capture, *, target_id, arm, owner_id, motion_epoch, action_epoch):
    """Validate execution continuity; this is not a post-grasp visual identity verdict."""
    expected = {'arm': arm, 'owner_id': owner_id, 'generation': capture['generation']}
    if (not target_id or not owner_id or arm not in {'A', 'B'}
            or not capture.get('observation_id') or capture.get('observation_id') == holding.get('observation_id')
            or type(motion_epoch) is not int or motion_epoch < 0
            or type(action_epoch) is not int or action_epoch < 0
            or holding.get('instance_id') != target_id
            or execution.get('target_id') != target_id
            or any(holding.get(key) != value or execution.get(key) != value
                   for key, value in expected.items())
            or execution.get('completed') is not True
            or execution.get('motion_epoch') != motion_epoch
            or execution.get('action_epoch') != action_epoch
            or any(not holding.get(key) or execution.get(key) != holding[key]
                   for key in ('observation_id', 'scene_token'))):
        raise ValueError('grasp_identity_execution_chain_broken')
    completed = execution.get('completed_feedback_time_s')
    current = capture.get('time')
    if (type(completed) not in (int, float) or not math.isfinite(completed)
            or type(current) not in (int, float) or not math.isfinite(current) or current < completed):
        raise ValueError('grasp_identity_capture_precedes_execution')
    return {'source': 'continuous_grasp_execution', 'outcome': 'execution_assumed', 'target_id': target_id, **expected,
            'source_observation_id': holding['observation_id'],
            'reference_observation_id': holding['observation_id'],
            'holding_observation_id': capture['observation_id'],
            'scene_token': holding['scene_token'], 'motion_epoch': motion_epoch, 'action_epoch': action_epoch,
            'completed_feedback_time_s': completed, 'visual_identity_verified': False,
            'assumption': 'The confirmed pregrasp target was acquired by its bound uninterrupted grasp sequence.'}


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


def object_held_question(arm):
    return ChoiceRequest(name='object_held', choices=('held', 'empty'),
        instructions=(f'用执行臂 {arm} 的同一张腕图全景和指尖局部，判断指腹之间是否实际夹着物体。'
                      '沿夹指辨认指垫边界，注意薄边、露出指尖的部分和被压缩的材料。'
                      '夹持区以外的背景物体不算持物。开度不能单独决定结果。选择最符合画面的一个答案。'),
        descriptions={'held': '指腹之间夹有物体或其部分材料。', 'empty': '夹爪没有夹持物体。'})
