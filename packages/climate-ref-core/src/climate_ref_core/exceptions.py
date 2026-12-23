"""
Custom exceptions
"""

from typing import Any


class RefException(Exception):
    """Base class for exceptions related to REF operations"""

    pass


class InvalidExecutorException(RefException):
    """Exception raised when an invalid executor is used"""

    def __init__(self, executor: Any, message: str) -> None:
        message = f"Invalid executor: '{executor}'\n {message}"

        super().__init__(message)


class InvalidProviderException(RefException):
    """Exception raised when an invalid diagnostic is registered"""

    def __init__(self, provider: Any, message: str) -> None:
        message = f"Invalid provider: '{provider}'\n {message}"

        super().__init__(message)


class InvalidDiagnosticException(RefException):
    """Exception raised when an invalid diagnostic is registered"""

    def __init__(self, metric: Any, message: str) -> None:
        message = f"Invalid diagnostic: '{metric}'\n {message}"

        super().__init__(message)


class ConstraintNotSatisfied(RefException):
    """Exception raised when a constraint is violated"""

    # TODO: implement when we have agreed on using constraints


class ConstraintRuleError(RefException):
    """Exception raised when a constraint returns anything other than unchanged rows from its inputs"""


class ResultValidationError(RefException):
    """Exception raised when the executions from a diagnostic are invalid"""


class ExecutionError(RefException):
    """Exception raised when an execution fails"""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class CondaCommandError(ExecutionError):
    """Exception raised when a conda command fails"""

    def __init__(self, message: str, stdout: str = "", stderr: str = "", launch_failed: bool = False) -> None:
        self.short_message = message
        self.stdout = stdout
        self.stderr = stderr
        self.launch_failed = launch_failed
        """
        Whether micromamba itself failed before the wrapped command ran

        This is an environment problem (e.g. an unwritable cache directory)
        rather than a failure of the diagnostic.
        """
        complete_msg = f"{message}\nstdout: {stdout}\nstderr: {stderr}"

        super().__init__(complete_msg)


class DiagnosticError(RefException):
    """Error from diagnostic computing"""

    def __init__(self, message: str, result: Any):
        super().__init__(message)
        self.message = message
        self.result = result

    # need for serialization of parsl
    def __reduce__(self) -> tuple[type["DiagnosticError"], tuple[str, Any]]:
        # Return a tuple: (callable, args_tuple_for_reconstruction)
        return (self.__class__, (self.message, self.result))


class TestCaseError(RefException):
    """Raised when there is an error with a test case."""

    pass


class TestCaseNotFoundError(TestCaseError):
    """Raised when a test case is not found."""

    pass


class NoTestDataSpecError(TestCaseError):
    """Raised when a diagnostic has no test_data_spec."""

    pass


class DatasetResolutionError(TestCaseError):
    """Raised when datasets cannot be resolved for a test case."""

    pass
