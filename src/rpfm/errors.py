class RPFMError(Exception):
    """Base exception for expected 3D-RPFM failures."""


class SchemaError(RPFMError):
    """Input does not satisfy a versioned table contract."""


class SignalQCError(RPFMError):
    """A fine-mapping signal cannot be used safely."""


class LeakageError(RPFMError):
    """Training inputs violate out-of-fold leakage safeguards."""


class DependencyUnavailableError(RPFMError):
    """An optional scientific dependency is unavailable."""

