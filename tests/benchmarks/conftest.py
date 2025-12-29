"""
Pytest fixtures for benchmarks.

All fixtures use deterministic seeding for reproducible results.
"""

import numpy as np
import pytest

from tests.test_utils import generate_test_pair


@pytest.fixture
def small_arrays():
    """
    Small arrays for micro-benchmarks (n=500).

    Returns raw numpy arrays in the format expected by
    shifted_modified_hy_estimator.
    """
    np.random.seed(42)
    n = 500
    array_size = n * 10

    x = np.random.randn(array_size).astype(np.float64)
    y = np.random.randn(array_size).astype(np.float64)
    t_x = np.sort(np.random.choice(array_size, n, replace=False)).astype(np.int64)
    t_y = np.sort(np.random.choice(array_size, n, replace=False)).astype(np.int64)

    return x, y, t_x, t_y


@pytest.fixture
def medium_arrays():
    """
    Medium arrays for micro-benchmarks (n=5000).
    """
    np.random.seed(42)
    n = 5000
    array_size = n * 10

    x = np.random.randn(array_size).astype(np.float64)
    y = np.random.randn(array_size).astype(np.float64)
    t_x = np.sort(np.random.choice(array_size, n, replace=False)).astype(np.int64)
    t_y = np.sort(np.random.choice(array_size, n, replace=False)).astype(np.int64)

    return x, y, t_x, t_y


@pytest.fixture(params=[
    ("small", 500, 0.05),
    ("medium", 2000, 0.1),
])
def macro_scenario(request):
    """
    Parameterized fixture for macro-benchmarks.

    Returns (name, ts1, ts2, max_lag) for each scenario.
    """
    name, n, max_lag = request.param
    ts1, ts2 = generate_test_pair(n=n, seed=42, true_lag=50)
    return name, ts1, ts2, max_lag
