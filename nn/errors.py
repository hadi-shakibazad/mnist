class NotForwardedError(RuntimeError):
    """Raised when backward() is called before forward()."""


class NotBackwardedError(RuntimeError):
    """Raised when grad() is called before backward()."""
