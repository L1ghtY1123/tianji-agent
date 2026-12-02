"""Evaluate additional user-specified visual conditions on one frozen exposure."""
import json

from jsonschema import Draft202012Validator

from ..core.decisions import ChoiceRequest
from ..raw_visual_input import capture_content, reference_content
from ..visual_api import VisualDecisionError
from .scene_grounding import _choice, _record, _text


def evaluate_visual_conditions(client, capture, *, requests, context, reference=None, masks=None, before=None):
    purpose = {'task_completion': 'verify_task_visual_conditions',
               'policy_condition': 'evaluate_graph_condition', 'unpack_result': 'verify_unpacking'}[context['verification_scope']]
    fields, questions = {}, []
    for request in requests:
        if request.name in fields:
            raise ValueError('duplicate_visual_condition')
        options = list(dict.fromkeys([*request.choices, 'unknown'])) if isinstance(request, ChoiceRequest) else ['yes', 'no', 'unknown']
        fields[request.name] = _choice(options)
        questions.append(request.model_dump(mode='json'))
    if not fields:
        raise ValueError('missing_visual_conditions')
    schema = _record(fields)
    content = [_text({'observation_id': capture['observation_id'], 'context': context, 'questions': questions})]
    if before is not None:
        content.extend(capture_content(before, modalities=('rgb',), role='before_unpacking'))
    content.extend(capture_content(capture, modalities=('rgb',), masks=masks))
    content.extend(reference_content(reference, modalities=('rgb',), current_capture=capture))
    rules = ('Evaluate each declared question on the CURRENT views. Dated reference images identify subjects only. '
             'Use the bound IDs and the question-specific subject. The task text and past actions are not evidence of '
             'a present visual condition. Use unknown if the available views cannot establish the answer. '
             'For branch choices select one of the declared alternatives whose condition is met. '
             'For changes over time compare the marked BEFORE and CURRENT views. '
             'Spatial left/right/up/down uses head view 3; front is closer to the head lens.')
    payload = {'model': client.model, 'reasoning': {'effort': client.reasoning_effort},
               'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': schema}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_visual_conditions_incomplete', evidence=evidence)
        answer = json.loads(''.join(part['text'] for message in body.get('output', ())
                                    for part in message.get('content', ()) if part.get('type') == 'output_text'))
        Draft202012Validator(schema).validate(answer)
        judgments = {}
        for request in requests:
            value = answer[request.name]
            if isinstance(request, ChoiceRequest):
                judgments[request.name] = {'status': 'unknown' if value == 'unknown' else 'proposed',
                                           'value': value, 'selection_mode': 'proposal'}
            else:
                judgments[request.name] = {'status': value}
        return {'judgments': judgments, 'evidence': {**evidence, 'component': 'responses', 'questions': questions, 'answers': answer}}

    return client.request(payload, capture, purpose, parse)
