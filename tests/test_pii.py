"""
Tests for axonri_core.utils.pii

Run: pytest tests/test_pii.py -v
"""

import pytest
from axonri_core.utils.pii import redact_pii, count_redactions


class TestRedactPII:

    # ── Aadhaar ───────────────────────────────────────────────────────────────

    def test_aadhaar_12_digits(self):
        text = "Customer Aadhaar: 123456789012"
        result = redact_pii(text)
        assert "123456789012" not in result
        assert "[AADHAAR_REDACTED]" in result

    def test_aadhaar_with_spaces(self):
        text = "Aadhaar number: 1234 5678 9012"
        result = redact_pii(text)
        assert "1234 5678 9012" not in result

    def test_aadhaar_with_hyphens(self):
        text = "ID: 1234-5678-9012"
        result = redact_pii(text)
        assert "1234-5678-9012" not in result

    # ── PAN ───────────────────────────────────────────────────────────────────

    def test_pan_standard_format(self):
        text = "PAN: ABCDE1234F"
        result = redact_pii(text)
        assert "ABCDE1234F" not in result
        assert "[PAN_REDACTED]" in result

    def test_pan_lowercase_not_matched(self):
        """PAN should only match uppercase."""
        text = "pan: abcde1234f"
        result = redact_pii(text)
        # lowercase pan should NOT be redacted (not a real PAN)
        assert "abcde1234f" in result

    def test_multiple_pans_in_text(self):
        text = "First: ABCDE1234F and second: XYZAB9876G"
        result = redact_pii(text)
        assert "ABCDE1234F" not in result
        assert "XYZAB9876G" not in result

    # ── Mobile ────────────────────────────────────────────────────────────────

    def test_mobile_number_9xxx(self):
        text = "Contact: 9876543210"
        result = redact_pii(text)
        assert "9876543210" not in result
        assert "[MOBILE_REDACTED]" in result

    def test_mobile_number_6xxx(self):
        text = "Phone: 6123456789"
        result = redact_pii(text)
        assert "6123456789" not in result

    def test_mobile_starting_with_5_not_matched(self):
        """Numbers starting with 5 or below are not Indian mobile numbers."""
        text = "Reference: 5123456789"
        result = redact_pii(text)
        assert "5123456789" in result   # should NOT be redacted

    # ── IFSC ─────────────────────────────────────────────────────────────────

    def test_ifsc_code(self):
        text = "IFSC: SBIN0001234"
        result = redact_pii(text)
        assert "SBIN0001234" not in result
        assert "[IFSC_REDACTED]" in result

    # ── Safe content preserved ────────────────────────────────────────────────

    def test_regulatory_text_unchanged(self):
        """RBI circular text should pass through unchanged."""
        text = (
            "As per Master Direction RBI/2025/UCB/001, all Urban Cooperative Banks "
            "shall maintain a Capital to Risk-weighted Assets Ratio (CRAR) of minimum "
            "9% as on March 31 each year."
        )
        result = redact_pii(text)
        assert "9%" in result
        assert "CRAR" in result
        assert "Master Direction" in result

    def test_clause_numbers_preserved(self):
        text = "Clause 7.3 states that penalty interest shall be 2% per month."
        result = redact_pii(text)
        assert "7.3" in result
        assert "2%" in result

    def test_page_numbers_preserved(self):
        text = "See Section 4 on Page 12 for details."
        result = redact_pii(text)
        assert "Page 12" in result
        assert "Section 4" in result

    def test_hindi_text_unchanged(self):
        text = "यह नियम सभी शहरी सहकारी बैंकों पर लागू होता है।"
        result = redact_pii(text)
        assert result == text   # no PII to redact

    # ── count_redactions ──────────────────────────────────────────────────────

    def test_count_redactions_empty(self):
        counts = count_redactions("No PII here at all.")
        assert all(v == 0 for v in counts.values())

    def test_count_redactions_multiple(self):
        text = "Aadhaar: 123456789012. PAN: ABCDE1234F. Mobile: 9876543210."
        counts = count_redactions(text)
        assert counts["AADHAAR"] >= 1
        assert counts["PAN"] >= 1
        assert counts["MOBILE"] >= 1
