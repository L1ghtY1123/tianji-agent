"""Single-question visual evidence for grasping and placement."""
import json

from ..task_graph.decisions import choice_value
from ..perception.instances.visual_input import capture_content, gripper_detail_content, reference_content
from ..robot_skills.grasp_verification import WRIST_CAMERAS, gripper_feedback_state, object_held_question
from .visual_api import VisualAPI, VisualDecisionError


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

    def judge_predicate(self, capture, *, question, subject, reference, trigger):
        content = [{'type': 'input_text', 'text': json.dumps(subject, ensure_ascii=False)}]
        content.extend(capture_content(capture, modalities=('rgb',)))
        content.extend(reference_content(reference, current_capture=capture, labelled_only=True))
        yes, no = 'supported', 'contradicted'
        options = {yes: 'The current views establish the requested condition.',
                   no: 'The current views clearly contradict the requested condition.',
                   'insufficient_evidence': 'Identity, visibility or the relevant relation is inconclusive.'}
        instructions = ('Judge on CURRENT views only. Dated references identify the subjects. The task and '
                        'prior actions do not prove the result. Select insufficient_evidence if unclear. '
                        + question.instructions)
        prompt = {'type': 'choice', 'name': question.name, 'instructions': instructions,
                  'choices': [{'value': key, 'description': meaning} for key, meaning in options.items()]}
        payload = {'model': 'gpt-6-luna', 'input': [{'role': 'user', 'content': content}], 'questions': [prompt]}

        def parse(body, evidence):
            answers = body.get('answers')
            if not isinstance(answers, list) or len(answers) != 1 or answers[0].get('name') != question.name:
                raise VisualDecisionError('decisions_invalid_answer', evidence=evidence)
            try:
                selected = choice_value(answers[0], options)
            except ValueError as error:
                raise VisualDecisionError(str(error), evidence=evidence) from error
            status = {yes: 'yes', no: 'no', 'insufficient_evidence': 'unknown'}[selected]
            return {'judgments': {question.name: {'status': status}}, 'evidence': {**evidence, 'answers': answers}}

        return self.request(payload, capture, 'judge_predicate', parse, model_call=trigger)
