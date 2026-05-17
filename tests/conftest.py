"""
tests/conftest.py
=================
Pytest configuration for AstroHealth AI test suite.
Sets up paths, shared fixtures, and pytest options.
"""

import os
import sys
import pytest
import warnings

# Add src to Python path for all tests
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))

warnings.filterwarnings("ignore")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests requiring GPU"
    )


@pytest.fixture(scope="session")
def small_df():
    """Session-scoped small dataset fixture (24 h) shared across all tests."""
    from sensors import generate_full_dataset
    return generate_full_dataset(
        mission_duration_hours=24,
        sample_rate_seconds=30,
        anomaly_probability=0.10,
        output_path=None,
        verbose=False,
    )


@pytest.fixture(scope="session")
def medium_df():
    """Session-scoped medium dataset (72 h) for model training tests."""
    from sensors import generate_full_dataset
    return generate_full_dataset(
        mission_duration_hours=72,
        sample_rate_seconds=30,
        anomaly_probability=0.08,
        output_path=None,
        verbose=False,
    )
