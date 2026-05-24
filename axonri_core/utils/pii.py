"""
PII redaction for Indian banking documents.

Redacts personal identifiers before storing chunks in Qdrant.
This means the LLM never sees raw PII — only redacted placeholders.

Redacted entities:
    - Aadhaar numbers (12 digits, various formats)
    - PAN numbers (ABCDE1234F format)
    - Bank account numbers (8-18 digits)
    - IFSC codes (bank routing codes)
    - Mobile numbers (10 digits starting with 6-9)

Phase 1: regex-based (fast, no external dependencies).
Phase 2: add Presidio with custom Indian recognisers for better recall.

Note: RBI regulatory documents (the Phase 1 corpus) do not contain real
PII — they are regulatory guidelines. This redaction protects against
future use cases where real loan files or customer documents are uploaded
(Phase 2). It runs for all documents as a safety measure.
"""

import re

# ── Regex patterns ────────────────────────────────────────────────────────────

_PATTERNS = [
    # Aadhaar: 12 digits, optionally space/hyphen separated in groups of 4
    (re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b"), "[AADHAAR_REDACTED]"),

    # PAN: 5 letters + 4 digits + 1 letter (e.g. ABCDE1234F)
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "[PAN_REDACTED]"),

    # IFSC: 4 letters + 0 + 6 alphanumeric (e.g. SBIN0001234)
    (re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), "[IFSC_REDACTED]"),

    # Bank account: 8-18 digit number (standalone, not part of larger number)
    # Only matches if surrounded by non-digits
    (re.compile(r"(?<!\d)\d{8,18}(?!\d)"), "[ACCOUNT_REDACTED]"),

    # Indian mobile: 10 digits starting with 6, 7, 8, or 9
    (re.compile(r"\b[6-9]\d{9}\b"), "[MOBILE_REDACTED]"),
]


def redact_pii(text: str) -> str:
    """
    Apply all PII redaction patterns to text.

    Args:
        text: raw chunk text from document

    Returns:
        text with PII replaced by redaction placeholders
    """
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def count_redactions(text: str) -> dict[str, int]:
    """
    Count how many redactions would be made per pattern type.
    Useful for logging during ingestion to flag unexpectedly PII-heavy docs.

    Returns:
        dict mapping redaction type to count
    """
    labels = ["AADHAAR", "PAN", "IFSC", "ACCOUNT", "MOBILE"]
    return {
        label: len(pattern.findall(text))
        for label, (pattern, _) in zip(labels, _PATTERNS)
    }
