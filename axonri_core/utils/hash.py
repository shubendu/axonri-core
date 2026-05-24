"""SHA-256 file hashing utility for change detection."""

import hashlib
from pathlib import Path


def sha256_file(file_path: str, buffer_size: int = 65536) -> str:
    """
    Compute SHA-256 hash of a file.

    Reads in chunks to handle large PDFs without loading into RAM.
    Returns hex string prefixed with 'sha256:' for clarity in logs.

    Args:
        file_path: path to file
        buffer_size: read buffer in bytes (default 64KB)

    Returns:
        'sha256:<hexdigest>' e.g. 'sha256:abc123...'
    """
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(buffer_size):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def sha256_text(text: str) -> str:
    """SHA-256 of a string. Used for chunk-level deduplication (future)."""
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"
