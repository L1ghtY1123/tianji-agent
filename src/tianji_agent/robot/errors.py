"""Execution failures shared by the controller and Base transport boundary."""
from contextlib import contextmanager
from copy import deepcopy
from math import isclose

import numpy as np

# Base buffered playback period. It does not determine the cuRobo interpolation or point count.
BUFFER_PLAYBACK_PERIOD_S = .02
MAX_TRAJECTORY_TRACKING_ERROR_RAD = .03
JOINT_FEEDBACK_TOLERANCE_DEG = 1.


def joint_drift_within_limit(delta_deg, tolerance_deg=JOINT_FEEDBACK_TOLERANCE_DEG):
    return 0 <= delta_deg <= tolerance_deg or isclose(delta_deg, tolerance_deg, rel_tol=1e-12)


def joint_feedback_matches(actual_rad, expected_rad, *, tolerance_deg=JOINT_FEEDBACK_TOLERANCE_DEG):
    actual = np.asarray(actual_rad, dtype=float)
    expected = np.asarray(expected_rad, dtype=float)
    if actual.shape != (7,) or expected.shape != (7,):
        return False
    delta_deg = float(np.rad2deg(np.max(np.abs(actual - expected))))
    return joint_drift_within_limit(delta_deg, tolerance_deg)


def joint_endpoint_evidence(actual_rad, target_rad):
    """Compare the executing arm's seven measured encoders to its checked terminal command."""
    actual = np.asarray(actual_rad, dtype=float)
    target = np.asarray(target_rad, dtype=float)
    if (actual.shape != (7,) or target.shape != (7,)
            or not np.isfinite(actual).all() or not np.isfinite(target).all()):
        raise ValueError('joint_endpoint_requires_seven_finite_joints')
    maximum = float(np.rad2deg(np.max(np.abs(actual - target))))
    return {'measured_joints_rad': actual.tolist(), 'target_joints_rad': target.tolist(),
            'max_error_deg': maximum, 'tolerance_deg': JOINT_FEEDBACK_TOLERANCE_DEG,
            'reached': joint_drift_within_limit(maximum)}


class DiagnosticError(ValueError):
    def __init__(self, code, details):
        super().__init__(code)
        self.code = code
        self.details = deepcopy(details)


def exception_details(error):
    details = deepcopy(getattr(error, 'details', None) or getattr(error, 'evidence', None) or {})
    if not isinstance(details, dict):
        details = {'detail': str(details)[:1000]}
    if not details:
        details['message'] = str(error)[:1000]
    if notes := getattr(error, '__notes__', None):
        details['notes'] = [str(note)[:1000] for note in notes]
    return details


class BaseStateError(RuntimeError):
    failure_source = 'tianji_base'


class BaseFeedbackError(ValueError):
    failure_source = 'tianji_base'


class BaseTimeout(TimeoutError):
    failure_source = 'tianji_base'


@contextmanager
def base_response_errors():
    """Preserve HTTP and decoder exception types for idempotent Base receipt reconciliation."""
    try:
        yield
    except Exception as error:
        error.failure_source = 'tianji_base'
        raise


def failure_source(error):
    """Read the originating service even when a task checkpoint adds context."""
    while error is not None:
        source = getattr(error, 'failure_source', None)
        if source is None and isinstance(getattr(error, 'details', None), dict):
            source = error.details.get('failure_source')
        if source in {'task', 'tianji_base'}:
            return source
        error = error.__cause__
    return 'task'


class StaleCommandError(RuntimeError):
    """Robot session, world or command epoch changed."""


class TrajectoryExecutionError(BaseStateError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = deepcopy(details)


class CheckedStartChanged(TrajectoryExecutionError):
    # Valid measured joints can invalidate the Agent's previously checked trajectory.
    failure_source = 'task'
    code = 'trajectory_start_changed_after_collision_check'


class GripperLimitError(ValueError):
    code = 'gripper_position_outside_authored_limits'

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = deepcopy(details or {})


class GripperStabilityError(BaseTimeout):
    code = 'gripper_stability_timeout'

    def __init__(self, message, details):
        super().__init__(message)
        self.details = deepcopy(details)


def rejected_dispatch(details):
    """A timeout, an accepted prefix or contradictory receipt is never proof of non-dispatch."""
    return (isinstance(details, dict) and details.get('dispatched') is False
            and details.get('dispatch_uncertain') is not True and details.get('accepted') is not True
            and not details.get('submitted_points') and not details.get('segments_timing')
            and not details.get('motion_cleanup_error'))


def all_commands_rejected(step):
    receipts = step.get('motor_receipts', [])
    return bool(receipts and len(receipts) == len(step.get('motor_commands', []))
                and not step.get('effect_commands')
                and all(row.get('disposition') == 'not_dispatched' for row in receipts))
