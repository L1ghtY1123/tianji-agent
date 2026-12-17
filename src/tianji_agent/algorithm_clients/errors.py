"""Structured failures shared by algorithm clients and task planning."""


class AlgorithmError(RuntimeError):
    def __init__(self, message, *, code="algorithm_error", details=None):
        super().__init__(message)
        self.code = code
        self.details = details
