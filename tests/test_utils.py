"""
Test utilities for generating deterministic, reproducible time series data.

This module provides functions to generate test data for the LeadLag estimator,
ensuring reproducibility through explicit seeding of the random number generator.
"""

from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import pandas as pd


def generate_test_series(
    n: int,
    seed: int = 42,
    lag: int = 0,
    noise_level: float = 0.1,
    irregular: bool = True,
    base_spacing_ms: float = 1.0,
    start_time: datetime = None,
    min_interval_us: float = 1.0,
) -> pd.Series:
    """
    Generate a deterministic test time series.

    CRITICAL: Same parameters MUST produce identical output every time.
    Uses np.random.seed() at function start.

    The series is generated as a random walk (cumulative sum of random increments),
    which mimics realistic price movements in financial time series.

    Args:
        n: Number of data points to generate.
        seed: Random seed for reproducibility. Same seed = identical output.
        lag: Time offset to apply in units of base_spacing_ms. Positive values
             shift the series forward in time (making it a "lagger").
        noise_level: Standard deviation of additive Gaussian noise applied to values.
                     Set to 0 for a pure signal without noise.
        irregular: If True, use exponential inter-arrival times (Poisson process).
                   If False, use uniform spacing (exactly base_spacing_ms apart).
        base_spacing_ms: Base time spacing in milliseconds. For irregular=True,
                         this is the mean inter-arrival time.
        start_time: Starting timestamp for the series. Defaults to 2024-01-01 00:00:00.
        min_interval_us: Minimum interval between timestamps in microseconds.
                         Default is 1 microsecond (highest precision).
                         NOTE: LeadLag class requires min 100 microseconds (0.0001s).
                         If using sub-100us intervals, pass min_precision=0.0001 to LeadLag.

    Returns:
        pd.Series with DatetimeIndex (sorted, no duplicates, no NaN) and float64 values.

    Example:
        >>> ts = generate_test_series(n=100, seed=42)
        >>> len(ts)
        100
        >>> ts.index.is_monotonic_increasing
        True
    """
    # Set seed at the very start for full reproducibility
    np.random.seed(seed)

    if start_time is None:
        start_time = datetime(2024, 1, 1, 0, 0, 0)

    # Generate time intervals
    # Convert min_interval_us to milliseconds
    min_interval_ms = min_interval_us / 1000.0

    if irregular:
        # Exponential inter-arrival times (Poisson process model)
        # Mean interval = base_spacing_ms, so rate = 1/base_spacing_ms
        intervals_ms = np.random.exponential(scale=base_spacing_ms, size=n)
        # Ensure minimum interval to avoid duplicate timestamps
        intervals_ms = np.maximum(intervals_ms, min_interval_ms)
    else:
        # Uniform spacing
        intervals_ms = np.full(n, base_spacing_ms)

    # Cumulative time offsets (first point at time 0)
    cumulative_ms = np.cumsum(intervals_ms)
    cumulative_ms = np.insert(cumulative_ms[:-1], 0, 0)  # Shift so first point is at 0

    # Apply lag offset
    cumulative_ms = cumulative_ms + (lag * base_spacing_ms)

    # Convert to datetime index
    timestamps = [start_time + timedelta(milliseconds=float(ms)) for ms in cumulative_ms]
    index = pd.DatetimeIndex(timestamps)

    # Generate random walk values (cumulative sum of standard normal increments)
    increments = np.random.randn(n)
    values = np.cumsum(increments)

    # Add noise if requested
    if noise_level > 0:
        noise = np.random.randn(n) * noise_level
        values = values + noise

    # Ensure float64 dtype
    values = values.astype(np.float64)

    series = pd.Series(data=values, index=index, dtype=np.float64)

    # Ensure sorted (should already be sorted, but defensive)
    series = series.sort_index()

    # Remove any duplicate timestamps (shouldn't happen with our generation, but defensive)
    series = series[~series.index.duplicated(keep='first')]

    return series


def generate_test_pair(
    n: int = 10000,
    seed: int = 42,
    true_lag: int = 50,
    noise_level: float = 0.1,
    base_spacing_ms: float = 1.0,
    irregular: bool = True,
    min_interval_us: float = 1.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate a pair of time series with a known lead-lag relationship.

    The second series (lagger) is a time-shifted, noisy copy of the first series
    (leader). This allows verification that the LeadLag estimator correctly
    detects the known relationship.

    The expected detected lag (in seconds) is approximately:
        detected_lag ≈ true_lag * base_spacing_ms / 1000

    For example, with true_lag=50 and base_spacing_ms=1.0:
        detected_lag ≈ 50 * 1 / 1000 = 0.05 seconds (50ms)

    Args:
        n: Number of data points in each series.
        seed: Random seed for reproducibility. Same seed = identical output.
        true_lag: The lag offset in units of base_spacing_ms. Positive values mean
                  the second series lags behind (first series leads). Negative values
                  mean the second series leads.
        noise_level: Standard deviation of additive noise on the lagger series.
                     The leader has no added noise.
        base_spacing_ms: Base time spacing in milliseconds.
        irregular: If True, use exponential inter-arrival times for both series.
        min_interval_us: Minimum interval between timestamps in microseconds.
                         Default is 1 microsecond (highest precision).
                         NOTE: LeadLag class requires min 100 microseconds (0.0001s).
                         If using sub-100us intervals, pass min_precision=0.0001 to LeadLag.

    Returns:
        Tuple of (leader_series, lagger_series).
        - leader_series: The series that moves first (no lag, no noise).
        - lagger_series: The series that follows (lagged, with noise).

    Example:
        >>> ts1, ts2 = generate_test_pair(n=1000, seed=42, true_lag=50)
        >>> # ts2 should lag behind ts1 by approximately 50 * 1ms = 50ms = 0.05s
        >>> from lead_lag import LeadLag
        >>> ll = LeadLag(ts1, ts2, max_lag=0.1, min_precision=0.0001)
        >>> ll.run_inference()
        >>> abs(ll.lead_lag - 0.05) < 0.01  # Detected lag close to true lag
        True
    """
    # Use a fixed start time for reproducibility
    start_time = datetime(2024, 1, 1, 0, 0, 0)

    # Generate the leader series (no lag, no noise)
    # Use the main seed for the leader
    leader = generate_test_series(
        n=n,
        seed=seed,
        lag=0,
        noise_level=0.0,  # Leader has no noise
        irregular=irregular,
        base_spacing_ms=base_spacing_ms,
        start_time=start_time,
        min_interval_us=min_interval_us,
    )

    # For the lagger, we need to:
    # 1. Use the same underlying values as the leader
    # 2. Apply a time offset (the lag)
    # 3. Add noise
    # 4. Use different inter-arrival times (if irregular)

    # Reset seed for lagger's randomness (use seed+1 to get different noise/timing)
    np.random.seed(seed + 1)

    # Convert min_interval_us to milliseconds
    min_interval_ms = min_interval_us / 1000.0

    # Generate time intervals for lagger (independent of leader)
    if irregular:
        intervals_ms = np.random.exponential(scale=base_spacing_ms, size=n)
        intervals_ms = np.maximum(intervals_ms, min_interval_ms)
    else:
        intervals_ms = np.full(n, base_spacing_ms)

    cumulative_ms = np.cumsum(intervals_ms)
    cumulative_ms = np.insert(cumulative_ms[:-1], 0, 0)

    # Apply the true lag offset
    cumulative_ms = cumulative_ms + (true_lag * base_spacing_ms)

    timestamps = [start_time + timedelta(milliseconds=float(ms)) for ms in cumulative_ms]
    index = pd.DatetimeIndex(timestamps)

    # Use the same base values as leader (copy the underlying signal)
    # We need to regenerate with the same seed to get the same values
    np.random.seed(seed)
    # Skip the random calls that generate_test_series would make for intervals
    if irregular:
        _ = np.random.exponential(scale=base_spacing_ms, size=n)  # Skip interval generation
    increments = np.random.randn(n)  # Same increments as leader
    values = np.cumsum(increments)

    # Now add noise to the lagger
    np.random.seed(seed + 2)  # Different seed for noise
    if noise_level > 0:
        noise = np.random.randn(n) * noise_level
        values = values + noise

    values = values.astype(np.float64)

    lagger = pd.Series(data=values, index=index, dtype=np.float64)
    lagger = lagger.sort_index()
    lagger = lagger[~lagger.index.duplicated(keep='first')]

    return leader, lagger


# Convenience functions for specific test scenarios


def generate_small_test_pair(seed: int = 42) -> Tuple[pd.Series, pd.Series]:
    """Generate a small test pair (n=100) for fast unit tests."""
    return generate_test_pair(n=100, seed=seed, true_lag=10, noise_level=0.1)


def generate_medium_test_pair(seed: int = 42) -> Tuple[pd.Series, pd.Series]:
    """Generate a medium test pair (n=10,000) for benchmark baseline."""
    return generate_test_pair(n=10000, seed=seed, true_lag=50, noise_level=0.1)


def generate_large_test_pair(seed: int = 42) -> Tuple[pd.Series, pd.Series]:
    """Generate a large test pair (n=100,000) for scaling tests."""
    return generate_test_pair(n=100000, seed=seed, true_lag=100, noise_level=0.1)


def generate_zero_lag_pair(n: int = 1000, seed: int = 42) -> Tuple[pd.Series, pd.Series]:
    """Generate a pair with zero lag (series are synchronized)."""
    return generate_test_pair(n=n, seed=seed, true_lag=0, noise_level=0.1)


def generate_negative_lag_pair(
    n: int = 1000, seed: int = 42, true_lag: int = -50
) -> Tuple[pd.Series, pd.Series]:
    """
    Generate a pair where the second series leads.

    With negative true_lag, the second series (lagger) actually leads the first.
    The expected detected lag will be negative.
    """
    return generate_test_pair(n=n, seed=seed, true_lag=true_lag, noise_level=0.1)


def generate_uniform_spacing_pair(
    n: int = 1000, seed: int = 42, true_lag: int = 50
) -> Tuple[pd.Series, pd.Series]:
    """Generate a pair with uniform (non-irregular) time spacing."""
    return generate_test_pair(
        n=n, seed=seed, true_lag=true_lag, noise_level=0.1, irregular=False
    )


def generate_high_noise_pair(
    n: int = 1000, seed: int = 42, true_lag: int = 50
) -> Tuple[pd.Series, pd.Series]:
    """Generate a pair with high noise level (noise_level=0.5)."""
    return generate_test_pair(n=n, seed=seed, true_lag=true_lag, noise_level=0.5)
