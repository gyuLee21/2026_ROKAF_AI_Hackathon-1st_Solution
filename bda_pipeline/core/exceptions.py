"""Project-specific exceptions."""


class BDAPipelineError(Exception):
    """Base exception for recoverable pipeline errors."""


class ConfigError(BDAPipelineError):
    """Raised when a configuration file is invalid."""


class HomographyError(BDAPipelineError):
    """Raised when homography estimation fails."""


class ValidationError(BDAPipelineError):
    """Raised when JSON schema validation fails."""
