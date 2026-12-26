"""Failures to produce the contracted perception evidence."""


class PerceptionError(RuntimeError):
    """Sensor, detector, geometry, or association lacks required evidence."""

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details


class VisualDecisionError(ValueError):
    def __init__(self, reason, *, evidence=None):
        super().__init__(reason)
        self.evidence = evidence or {}
