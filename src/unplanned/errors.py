from __future__ import annotations


class UnplannedError(Exception):
    """Everything this package raises on purpose."""


class APIError(UnplannedError):
    """The server refused a request. ``status`` is 0 if it could not be reached at all."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{message} ({code}, status {status})" if status else message)
        self.status = status
        self.code = code
        self.message = message


class EnvFailed(UnplannedError):
    """A training environment could not be prepared."""


class EnvClosed(UnplannedError):
    """The training environment has been closed, by you or after standing idle."""


class InfraError(UnplannedError):
    """The test system broke. It says nothing about the agent."""
