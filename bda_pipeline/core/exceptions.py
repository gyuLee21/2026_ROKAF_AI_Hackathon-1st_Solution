"""Project-specific exceptions."""


class BDAPipelineError(Exception):
    """Base exception for recoverable pipeline errors."""


class ConfigError(BDAPipelineError):
    """Raised when a configuration file is invalid."""


class HomographyError(BDAPipelineError):
    """Raised when homography estimation fails."""


class ValidationError(BDAPipelineError):
    """Raised when JSON schema validation fails."""


class ImageLoadError(BDAPipelineError):
    """Raised when a mission image cannot be decoded."""


class InitialOverviewRequiredError(BDAPipelineError):
    """Raised when a non-overview image arrives before the reference map."""
