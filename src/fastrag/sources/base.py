class SourceUnavailable(RuntimeError):
    """The source could not answer: timeout, HTTP error, or an open circuit."""
