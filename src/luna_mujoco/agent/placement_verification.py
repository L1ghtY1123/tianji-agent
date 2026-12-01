"""Binary overlap judgment on the same identified target and marked region."""
from ..core.decisions import ChoiceRequest


def placement_question(outcome):
    target, name = outcome['target_id'], outcome['position_name']
    return ChoiceRequest(name='placement_relation', choices=('inside', 'not_confirmed'),
        instructions=(f'Does the currently identified target ID{target} visibly occupy or touch marked region {name}? '
            'Inspect the head view and any wrists showing both. Cyan outlines the region. '
            'Edge contact counts. Choose not_confirmed when separated or the evidence is insufficient.'),
        descriptions={'inside': 'The identified target occupies or touches the marked patch.',
                      'not_confirmed': 'The marked-region acceptance condition is not established.'})
