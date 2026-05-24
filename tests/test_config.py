"""
Tests for axonri_core.config.DomainConfig

Run: pytest tests/test_config.py -v
"""

import pytest
from axonri_core.config import DomainConfig


VALID_PROMPT = (
    "You are a document assistant. Answer ONLY from the provided passages. "
    "Always cite [Source: {doc_name}, Page {page}]. "
    "If not found, say the refusal message."
)


def make_config(**overrides) -> DomainConfig:
    """Helper: create a valid config with optional field overrides."""
    defaults = dict(
        domain_id="test",
        domain_name="Test Domain",
        collection_name="test_collection_v1",
        system_prompt=VALID_PROMPT,
    )
    defaults.update(overrides)
    return DomainConfig(**defaults)


class TestDomainConfigValidation:

    def test_valid_config_passes(self):
        config = make_config()
        config.validate()   # should not raise

    def test_empty_domain_id_fails(self):
        config = make_config(domain_id="")
        with pytest.raises(ValueError, match="domain_id"):
            config.validate()

    def test_invalid_domain_id_fails(self):
        config = make_config(domain_id="my-domain")  # hyphens not allowed in identifiers
        with pytest.raises(ValueError, match="domain_id"):
            config.validate()

    def test_empty_collection_name_fails(self):
        config = make_config(collection_name="")
        with pytest.raises(ValueError, match="collection_name"):
            config.validate()

    def test_short_system_prompt_fails(self):
        config = make_config(system_prompt="Too short.")
        with pytest.raises(ValueError, match="system_prompt"):
            config.validate()

    def test_citation_format_missing_doc_name_fails(self):
        config = make_config(citation_format="[Page {page}]")
        with pytest.raises(ValueError, match="citation_format"):
            config.validate()

    def test_citation_format_missing_page_fails(self):
        config = make_config(citation_format="[Source: {doc_name}]")
        with pytest.raises(ValueError, match="citation_format"):
            config.validate()

    def test_invalid_temperature_fails(self):
        config = make_config(temperature=1.5)
        with pytest.raises(ValueError, match="temperature"):
            config.validate()

    def test_negative_temperature_fails(self):
        config = make_config(temperature=-0.1)
        with pytest.raises(ValueError, match="temperature"):
            config.validate()

    def test_top_k_rerank_exceeds_retrieve_fails(self):
        config = make_config(top_k_retrieve=5, top_k_rerank=10)
        with pytest.raises(ValueError, match="top_k_rerank"):
            config.validate()

    def test_valid_temperature_boundary(self):
        config = make_config(temperature=0.0)
        config.validate()
        config2 = make_config(temperature=1.0)
        config2.validate()


class TestDomainConfigDefaults:

    def test_default_refusal_message(self):
        config = make_config()
        assert "nahi hai" in config.refusal_message

    def test_default_citation_format(self):
        config = make_config()
        assert "{doc_name}" in config.citation_format
        assert "{page}" in config.citation_format

    def test_default_top_k_values(self):
        config = make_config()
        assert config.top_k_retrieve == 20
        assert config.top_k_rerank == 5

    def test_default_temperature(self):
        config = make_config()
        assert config.temperature == 0.1

    def test_document_categories_default_empty(self):
        config = make_config()
        assert config.document_categories == {}

    def test_custom_refusal_message(self):
        custom = "Information not found in corpus. Please consult your compliance officer."
        config = make_config(refusal_message=custom)
        assert config.refusal_message == custom


class TestDomainConfigBankingExample:
    """Smoke test with a realistic banking config."""

    def test_banking_config_validates(self):
        banking_prompt = (
            "You are Axonri, a document assistant for a cooperative bank in India. "
            "Answer ONLY using the passages provided. "
            "Always cite [Source: {doc_name}, Page {page}]. "
            "If not found: 'Yeh information mere paas available documents mein nahi hai.' "
            "Answer in Hindi, English, or Hinglish as appropriate."
        )
        config = DomainConfig(
            domain_id="banking",
            domain_name="UCB Banking Compliance",
            collection_name="axonri_banking_v1",
            system_prompt=banking_prompt,
            primary_language="hi-en",
            top_k_retrieve=20,
            top_k_rerank=5,
            temperature=0.1,
            document_categories={
                "credit": ["ucb_credit_facilities", "irac_npa"],
                "kyc":    ["kyc_direction"],
            },
        )
        config.validate()   # must not raise
        assert config.domain_id == "banking"
        assert config.collection_name == "axonri_banking_v1"
