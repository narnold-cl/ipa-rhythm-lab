"""Actionable exception types with position information where relevant."""


class IpaRhythmLabError(Exception):
    """Base class for all package errors."""


class IpaParseError(IpaRhythmLabError):
    """Raised when IPA input cannot be tokenized."""

    def __init__(self, message: str, position: int | None = None):
        self.position = position
        if position is not None:
            message = f"{message} (character position {position})"
        super().__init__(message)


class RhythmParseError(IpaRhythmLabError):
    """Raised when rhythm text cannot be parsed."""


class UnsupportedPhoneError(IpaRhythmLabError):
    """Raised when a requested operation needs a phone missing from the inventory."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        super().__init__(
            f"Unsupported IPA symbol {symbol!r}: no synthesis features are defined. "
            "The phone is preserved in the project but renders as silence unless an "
            "explicit fallback mapping is configured."
        )


class ProjectSchemaError(IpaRhythmLabError):
    """Raised when a project file does not match the expected schema version."""


class BackendError(IpaRhythmLabError):
    """Raised when a synthesis backend fails to produce audio."""
