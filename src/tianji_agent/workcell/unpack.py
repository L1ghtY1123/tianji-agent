"""Public VLA input constraints, independent of task order and simulation truth."""
import json
from ..paths import PROJECT_ROOT


def _unpack():
    return json.loads((PROJECT_ROOT / 'config/workcell/unpack.json').read_text())


def vla_processing_effect():
    return _unpack()['effect']


def vla_unpack_prompt():
    return _unpack()['prompt']


def vla_unpack_configuration():
    capability = _unpack()
    return {'required_arms': ['A', 'B'], 'effect': capability['effect'],
        'input_binding': ('Require the selected pink package visibly on the table before preparation. '
                          'For a requested transfer verify this again after retreat. No fixed XY or orientation.'),
        'preparation_joints_deg': capability['preparation_joints_deg'],
        'visibility_requirement': ('Both arms must reach the fixed preparation joints. Confirm the effect '
            'from the before and post-stop RGB triplets. A timed receipt alone cannot create a product.'),
        'post_effect_arm_configuration': 'read_measured_feedback_from_base; no assumed pose',
        'output_position': 'unknown_until_current_visual_measurement'}
