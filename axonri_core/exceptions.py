"""
axonri_core exceptions.

All exceptions are specific and descriptive.
Catch these in the API layer and convert to HTTP errors with user-friendly messages.
"""


class AxonriError(Exception):
    """Base exception for all axonri_core errors."""
    pass


class LLMError(AxonriError):
    """
    LLM is unreachable, returned a bad status, or failed after all retries.

    Attributes:
        message: human-readable description
        attempt_count: how many retries were made before giving up
    """
    def __init__(self, message: str, attempt_count: int = 0):
        super().__init__(message)
        self.attempt_count = attempt_count


class RetrievalError(AxonriError):
    """
    Qdrant or BM25 retrieval failed.
    Usually indicates Qdrant is down or collection does not exist.
    """
    pass


class IngestionError(AxonriError):
    """
    Document ingestion failed.

    Attributes:
        file_path: path of the file that failed
        stage: which stage failed — 'parse' | 'chunk' | 'embed' | 'store'
    """
    def __init__(self, message: str, file_path: str = "", stage: str = ""):
        super().__init__(message)
        self.file_path = file_path
        self.stage = stage


class ConfigError(AxonriError):
    """DomainConfig validation failed. Check the field mentioned in the message."""
    pass


class CollectionError(AxonriError):
    """
    Qdrant collection does not exist or cannot be created.
    Run the ingestion script to initialise the collection.
    """
    pass
