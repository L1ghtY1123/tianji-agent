"""Failures to produce the contracted perception evidence."""


class PerceptionError(RuntimeError):
    """Sensor, detector, geometry, or association lacks required evidence."""

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details
