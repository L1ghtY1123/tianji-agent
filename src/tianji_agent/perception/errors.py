"""Failures to produce the contracted perception evidence."""


def instance_measurement_gap(reason):
    """Only missing depth or shape evidence can leave one instance unmeasured."""
    code, _, cause = reason.partition(':')
    if code == 'cad_pose_estimation_failed':
        return cause.partition(':')[0].strip() == 'insufficient_depth'
    return code in {'instance_visible_depth_insufficient', 'instance_visible_depth_insufficient_above_support',
                    'associated_mask_depth_components_disagree', 'obb_footprint_unobservable'}


class PerceptionError(RuntimeError):
    """Sensor, detector, geometry, or association lacks required evidence."""

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details


class VisualDecisionError(ValueError):
    def __init__(self, reason, *, evidence=None):
        super().__init__(reason)
        self.evidence = evidence or {}
