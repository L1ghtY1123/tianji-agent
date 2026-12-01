"""Judge overlap with a named patch in the marked current views."""
from ..core.decisions import ChoiceRequest
from ..named_positions import TABLE_NAME


def placement_question(outcome):
    if outcome['position_name'] != TABLE_NAME:
        raise ValueError('visual_placement_requires_named_region')
    target, support = outcome['target_id'], outcome['support_entity_id']
    empty = outcome.get('geometry', {}).get('fully_observed_empty_square')
    evidence = ('The entire marked patch was surveyed. Check whether it is empty.'
                if empty else f'Current 3D measurements confirm target ID{target} on or inside support ID{support}.')
    return ChoiceRequest(name='placement_relation', choices=('inside', 'outside', 'unconfirmed'),
        instructions=(f'{evidence} In the CURRENT labelled RGB views and magnified patch, '
            f'does ID{target} occupy any part of A on ID{support}? Orange marks the target, cyan marks A. '
            'A target touching or straddling the line counts as inside. Use unconfirmed if occlusion '
            'or perspective prevents a judgment.'),
        descriptions={'inside': 'The target occupies or touches the marked patch.',
                      'outside': 'The target is clearly separate from A, or the fully surveyed patch is empty.',
                      'unconfirmed': 'The available views do not establish overlap or separation.'})
