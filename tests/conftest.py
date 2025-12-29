"""
Pytest configuration and fixtures for lead-lag tests.

This module provides reusable fixtures for testing the LeadLag estimator
with various data sizes and scenarios.

NOTE: When using fixtures with irregular spacing (default), the generated data
may have sub-100us intervals. The LeadLag class requires min_precision >= 0.0001s
(100 microseconds). Pass min_precision=0.0001 to LeadLag to handle this data:

    ll = LeadLag(ts1, ts2, max_lag=0.1, min_precision=0.0001)

For uniform spacing fixtures, this is not needed as intervals are exactly 1ms.
"""

from typing import Tuple

import pandas as pd
import pytest

from tests.test_utils import (
    generate_test_pair,
    generate_test_series,
    generate_small_test_pair,
    generate_medium_test_pair,
    generate_large_test_pair,
    generate_zero_lag_pair,
    generate_negative_lag_pair,
    generate_uniform_spacing_pair,
    generate_high_noise_pair,
)


# =============================================================================
# Parameterized Size Fixtures
# =============================================================================


@pytest.fixture(params=[100, 1000, 10000])
def data_size(request) -> int:
    """
    Fixture providing different data sizes for parameterized tests.

    This fixture will cause the test to run 3 times with n=100, n=1000, and n=10000.
    Use this for tests that should verify behavior across different scales.
    """
    return request.param


@pytest.fixture
def test_series(data_size: int) -> pd.Series:
    """
    Fixture providing a single test series of variable size.

    The series is generated with seed=42 for reproducibility.
    Size is determined by the data_size fixture.
    """
    return generate_test_series(n=data_size, seed=42)


@pytest.fixture
def test_series_pair(data_size: int) -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a test series pair of variable size.

    Returns (leader, lagger) tuple with true_lag=50 and seed=42.
    Size is determined by the data_size fixture.
    """
    return generate_test_pair(n=data_size, seed=42, true_lag=50)


# =============================================================================
# Fixed Size Fixtures
# =============================================================================


@pytest.fixture
def small_series_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a small test pair (n=100).

    Good for fast unit tests where speed matters more than statistical accuracy.
    """
    return generate_small_test_pair(seed=42)


@pytest.fixture
def medium_series_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a medium test pair (n=10,000).

    Good for benchmark baseline and typical integration tests.
    """
    return generate_medium_test_pair(seed=42)


@pytest.fixture
def large_series_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a large test pair (n=100,000).

    Good for performance testing and scaling verification.
    Use sparingly as these tests will be slower.
    """
    return generate_large_test_pair(seed=42)


# =============================================================================
# Edge Case Fixtures
# =============================================================================


@pytest.fixture
def zero_lag_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a pair with zero lag (synchronized series).

    The expected detected lag should be approximately 0.
    """
    return generate_zero_lag_pair(n=1000, seed=42)


@pytest.fixture
def negative_lag_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a pair where the second series leads (negative lag).

    The expected detected lag should be negative (~-0.05 seconds).
    """
    return generate_negative_lag_pair(n=1000, seed=42, true_lag=-50)


@pytest.fixture
def uniform_spacing_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a pair with uniform (non-irregular) time spacing.

    Useful for testing behavior when timestamps are evenly spaced.
    """
    return generate_uniform_spacing_pair(n=1000, seed=42, true_lag=50)


@pytest.fixture
def high_noise_pair() -> Tuple[pd.Series, pd.Series]:
    """
    Fixture providing a pair with high noise (noise_level=0.5).

    Tests robustness of the estimator under noisy conditions.
    Expected lag detection may be less accurate.
    """
    return generate_high_noise_pair(n=1000, seed=42, true_lag=50)


# =============================================================================
# Reproducibility Verification Fixtures
# =============================================================================


@pytest.fixture
def reproducibility_pair() -> Tuple[Tuple[pd.Series, pd.Series], Tuple[pd.Series, pd.Series]]:
    """
    Fixture providing two identical pairs for reproducibility testing.

    Returns ((ts1a, ts2a), (ts1b, ts2b)) where both pairs should be identical.
    """
    pair_a = generate_test_pair(n=1000, seed=42, true_lag=50)
    pair_b = generate_test_pair(n=1000, seed=42, true_lag=50)
    return pair_a, pair_b


# =============================================================================
# Parameterized Edge Case Matrix
# =============================================================================


@pytest.fixture(
    params=[
        {"name": "zero_lag", "true_lag": 0},
        {"name": "positive_lag", "true_lag": 50},
        {"name": "negative_lag", "true_lag": -50},
        {"name": "large_lag", "true_lag": 200},
    ]
)
def lag_scenario(request) -> dict:
    """
    Fixture providing various lag scenarios for comprehensive testing.

    Each scenario includes:
    - name: Descriptive name for the scenario
    - true_lag: The lag value to use

    Usage:
        def test_various_lags(lag_scenario):
            ts1, ts2 = generate_test_pair(true_lag=lag_scenario["true_lag"])
            # ... test code ...
    """
    return request.param


@pytest.fixture(
    params=[
        {"name": "low_noise", "noise_level": 0.01},
        {"name": "medium_noise", "noise_level": 0.1},
        {"name": "high_noise", "noise_level": 0.5},
        {"name": "very_high_noise", "noise_level": 1.0},
    ]
)
def noise_scenario(request) -> dict:
    """
    Fixture providing various noise levels for robustness testing.

    Higher noise levels will make lag detection less accurate but should
    still be possible with sufficient data.
    """
    return request.param


@pytest.fixture(
    params=[
        {"name": "irregular", "irregular": True},
        {"name": "uniform", "irregular": False},
    ]
)
def spacing_scenario(request) -> dict:
    """
    Fixture providing different time spacing scenarios.

    - irregular: Exponential inter-arrival times (Poisson process)
    - uniform: Fixed time intervals
    """
    return request.param
