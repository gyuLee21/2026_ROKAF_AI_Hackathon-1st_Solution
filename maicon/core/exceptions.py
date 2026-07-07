"""Project-specific exceptions."""


class MaiconError(Exception):
    """Base exception for recoverable pipeline errors."""


class ConfigError(MaiconError):
    """Raised when a configuration file is invalid."""


class HomographyError(MaiconError):
    """Raised when homography estimation fails."""


class ValidationError(MaiconError):
    """Raised when JSON schema validation fails."""

