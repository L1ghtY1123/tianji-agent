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


UNPACK_DURATION_S = 60


def valid_timed_unpack(receipt, *, archived=False):
    """A stopped policy is evidence of execution. Only post-stop vision proves the effect."""
    if not isinstance(receipt, dict):
        return False
    duration = receipt.get('duration_s')
    start = receipt.get('policy_started_mono_us')
    if not (receipt.get('ok') is True and receipt.get('completed') is True and receipt.get('run_id')
            and receipt.get('completion_method') == 'timed_unpack' and type(start) is int and start > 0):
        return False
    if archived and 'disabled_sample_mono_us' in receipt:
        # Earlier recordings used the disabled sample as their time boundary.
        sample = receipt['disabled_sample_mono_us']
        if (receipt.get('disable_confirmed') is not True or type(sample) is not int
                or duration not in (50, 60) or sample - start < duration * 1_000_000):
            return False
        if 'stop_requested_mono_us' in receipt:
            stop = receipt['stop_requested_mono_us']
            return type(stop) is int and stop - start >= duration * 1_000_000 and sample > stop
    else:
        sample = receipt.get('post_stop_sample_mono_us')
        if receipt.get('policy_stopped') is not True or type(sample) is not int:
            return False
    elapsed = receipt.get('elapsed_s')
    return (duration == UNPACK_DURATION_S and sample > start
            and type(elapsed) in (int, float) and duration <= elapsed < float('inf')
            and type(receipt.get('accepted_frames')) is int and receipt['accepted_frames'] > 0
            and type(receipt.get('stop_epoch')) is int and receipt['stop_epoch'] >= 0)


def valid_unpack_input(binding, target, generation, frame, *, archived=False):
    proof = binding.get('observed_input')
    if (not isinstance(proof, dict) or not frame or proof.get('status') != 'yes'
            or proof.get('target_id') != target or proof.get('generation') != generation
            or proof.get('observation_id') != frame or not proof.get('request_hash')):
        return False
    if 'table_release_feedback_id' in binding:
        return ((proof.get('source') == 'verify_placement' or archived and proof.get('source') == 'verify_unpack_input')
                and bool(binding['table_release_feedback_id'])
                and proof.get('release_feedback_id') == binding['table_release_feedback_id'])
    return (proof.get('source') == 'responses_visual_support' and proof.get('relation') == 'on'
            and proof.get('source_kind') == 'table' and bool(proof.get('source_id')))
