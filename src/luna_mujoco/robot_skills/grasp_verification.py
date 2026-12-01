"""Separate post-Lift gripper presence from the identity of the held subject."""

import math

from ..core.decisions import ChoiceRequest
from ..gripper import CLOSED_BELOW, OPEN_ABOVE, position_state
from ..raw_visual_input import CAMERA_ROLES

WRIST_CAMERAS = {'A': '2', 'B': '1'}

HOLDING_POSITION_RULE = 'Base 实测 position_counts 越大，夹爪越开。0 是闭合目标，10050 是张开目标。抬升后超过 10000 判空，300 至 10000（含边界）判持物，小于 300 用执行臂腕图判断。'

HOLDING_VISUAL_CRITERIA = {
    'jaw_state': HOLDING_POSITION_RULE,
    'held': '当前两指之间可见被夹持的物体材料。',
    'empty': '当前指腹之间清晰可见且没有夹住物体。',
    'deformation': '全闭不等于空爪。柔软物体可被压薄、压扁或折叠，不要求保持抓取前厚度或轮廓。',
    'visibility': '结合指腹附近的轮廓和遮挡关系观察夹持处。远处桌面或盒内的物体属于背景。'
                  '深色或黑色物体也属于有效视觉证据。夹持处不可见时保留不确定性。',
    'annotations': '当前夹持局部 RGB 不带实例标签。直接观察两指夹持处的材料，持物判断不依赖 SAM3 检出。',
    'comparison': '使用执行腕同一时刻的全景、指尖局部和开度反馈。全景用于辨认夹指，局部用于检查指间材料。',
}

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


def gripper_feedback_state(capture, arm):
    """Present same-capture joint feedback without deriving a holding verdict."""
    feedback = capture.get('arms', {}).get(arm, {})
    counts = feedback.get('gripper_position_counts')
    state = position_state(counts)
    result = {'observation_id': capture['observation_id'], 'generation': capture.get('generation'),
              'measured_time_s': feedback.get('gripper_measured_time_s'),
              'time_s': capture.get('time'), 'arm': arm, 'interpretation': HOLDING_POSITION_RULE}
    if state is None:
        result['measured'] = {'status': 'unavailable'}
    else:
        result['measured'] = {'source': 'tianji_base', 'position_counts': counts,
            'raw_position_counts': feedback.get('gripper_raw_position_counts'), 'position_state': state,
            'fully_open_above_counts': OPEN_ABOVE, 'fully_closed_below_counts': CLOSED_BELOW}
    commanded = feedback.get('gripper_closed_command')
    if type(commanded) is bool:
        result['command'] = {'full_close_requested': commanded,
            'meaning': '是否下发到机械全闭端的目标。命令只说明动作意图，持物判断使用实测位置。'}
    return result


def gripper_evidence_context(capture, evidence):
    """Bind annotations to the frozen capture used by the visual question."""
    if any(evidence.get(key) != capture.get(key) for key in ('observation_id', 'generation')):
        raise ValueError('gripper_evidence_capture_mismatch')
    return {'visual_masks': evidence['visual_masks'], 'holding_segmentation': evidence['attempts']}


def grasp_visual_context(capture, holding):
    return {'verification_scope': 'grasp_result', 'target_id': holding['instance_id'],
            'selected_arm': holding['arm'], 'primary_wrist_camera_id': WRIST_CAMERAS[holding['arm']],
            'camera_roles': CAMERA_ROLES, 'visual_modalities': ['rgb']}


def object_held_question(arm):
    return ChoiceRequest(name='object_held', choices=('held', 'not_confirmed'),
        instructions=(f'对照执行臂 {arm} 的同一张腕图全景和指尖局部。沿夹指辨认指垫的边界。若指腹夹着另一件物体的材料，选 held。'
                      '露出指尖的物体、薄边或被挤压的材料也可以是证据。'
                      '若看到的是指垫彼此接触、夹爪连杆或远处背景，选 not_confirmed。'),
        descriptions={'held': '确认指腹夹持物体材料。',
                      'not_confirmed': '未能确认夹持，当前抓取验收不通过。'})
