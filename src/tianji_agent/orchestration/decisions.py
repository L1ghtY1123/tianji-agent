"""Single-question visual evidence for a lifted grasp below 300 counts."""

from ..task_graph.decisions import ChoiceRequest, choice_value
from ..perception.instances.visual_input import capture_content, gripper_detail_content
from ..robot.contracts import WRIST_CAMERAS
from ..robot.gripper import gripper_feedback_state
from .visual_api import VisualAPI, VisualDecisionError


def object_held_question(arm):
    return ChoiceRequest(name='object_held', choices=('held', 'empty'),
        instructions=(f'用执行臂 {arm} 的同一张腕图全景和指尖局部，判断指腹之间是否实际夹着物体。'
                      '沿夹指辨认指垫边界，注意薄边、露出指尖的部分和被压缩的材料。'
                      '夹持区以外的背景物体不算持物。开度不能单独决定结果。选择最符合画面的一个答案。'),
        descriptions={'held': '指腹之间夹有物体或其部分材料。', 'empty': '夹爪没有夹持物体。'})


class DecisionsJudgments(VisualAPI):
    endpoint = '/v1/decisions'
    source = 'openai_decisions'
    error_prefix = 'decisions_judgment'

    def judge_grasp(self, capture, *, arm, needs):
        camera = WRIST_CAMERAS[arm]
        feedback = gripper_feedback_state(capture, arm)['measured']
        if (capture.get('source') != 'gripper_wrist_rgbd' or capture.get('arm') != arm
                or set(capture.get('views', {})) != {camera} or feedback.get('position_state') != 'fully_closed'):
            raise VisualDecisionError('invalid_wrist_judgment_scope')
        request = object_held_question(arm)
        content = [{'type': 'input_text', 'text': f'执行臂 {arm}，抬升后实测开度 {feedback["position_counts"]}。以下是同一腕图和该图的指尖局部。'}]
        content.extend(capture_content(capture, modalities=('rgb',)))
        content.extend(gripper_detail_content(capture, arm))
        question = {'type': 'choice', 'name': request.name, 'instructions': request.instructions,
                    'choices': [{'value': value, 'description': request.descriptions[value]} for value in request.choices]}
        payload = {'model': 'gpt-6-luna', 'input': [{'role': 'user', 'content': content}], 'questions': [question]}

        def parse(body, evidence):
            answers = body.get('answers')
            if not isinstance(answers, list) or len(answers) != 1 or not isinstance(answers[0], dict) or answers[0].get('name') != request.name:
                raise VisualDecisionError('decisions_invalid_answer')
            try:
                value = choice_value(answers[0], request.choices)
            except ValueError as error:
                raise VisualDecisionError(str(error), evidence=evidence) from None
            return {'judgments': {request.name: {'status': 'known', 'value': value, 'confidence': answers[0].get('confidence')}},
                    'evidence': {**evidence, 'answers': answers}}
        return self.request(payload, capture, 'verify_grasp_held', parse, model_call={
            'skill': 'verify_grasp', 'trigger': '抬升后开度无法判定持物，核对执行臂腕图', 'needs': needs})
