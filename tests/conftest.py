"""
pytest configuration for axonri-core tests.

Registers pytest-asyncio mode so async tests work without
explicit @pytest.mark.asyncio on every test (though we keep
the marker for clarity).
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "asyncio: mark test as async (requires pytest-asyncio)"
    )
