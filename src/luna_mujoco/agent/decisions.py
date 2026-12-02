"""Inspect the executing wrist only when the lifted gripper measures below 300 counts."""
from ..core.decisions import choice_value
from ..raw_visual_input import capture_content, gripper_detail_content
from ..robot_skills.grasp_verification import WRIST_CAMERAS, gripper_feedback_state, object_held_question
from ..visual_api import VisualAPI, VisualDecisionError


class DecisionsJudgments(VisualAPI):
    endpoint = '/v1/decisions'
    source = 'openai_decisions'
    error_prefix = 'decisions_judgment'

    def judge_grasp(self, capture, *, arm):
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
        return self.request(payload, capture, 'verify_grasp_held', parse)
