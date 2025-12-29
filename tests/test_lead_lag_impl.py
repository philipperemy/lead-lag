"""
Unit tests for the core Cython implementation of the Hayashi-Yoshida estimator.

This module tests:
- shifted_modified_hy_estimator: The main cross-covariance estimator
- l2_norm_of_arr_diff: Helper function for L2 norm of consecutive differences

The Hayashi-Yoshida estimator computes cross-covariance for irregularly sampled
time series by summing products of overlapping increments.
"""

import numpy as np
import pytest

from lead_lag.lead_lag_impl import l2_norm_of_arr_diff, shifted_modified_hy_estimator
from lead_lag import LeadLag
from tests.test_utils import (
    generate_test_pair,
    generate_zero_lag_pair,
    generate_negative_lag_pair,
    generate_high_noise_pair,
)


# =============================================================================
# Helper functions for creating test data in the internal format
# =============================================================================


def create_simple_arrays(values_x, times_x, values_y, times_y, total_time=None):
    """
    Create arrays in the format expected by shifted_modified_hy_estimator.

    The estimator expects:
    - x, y: Dense value arrays where x[t_x[i]] gives the i-th observation
    - t_x, t_y: Sorted arrays of time indices (long)

    Args:
        values_x: List/array of observation values for series X
        times_x: List/array of observation time indices for series X (must be sorted)
        values_y: List/array of observation values for series Y
        times_y: List/array of observation time indices for series Y (must be sorted)
        total_time: Total array size (defaults to max time index + 1)

    Returns:
        Tuple of (x, y, t_x, t_y) ready for the estimator
    """
    times_x = np.array(times_x, dtype=np.int64)
    times_y = np.array(times_y, dtype=np.int64)
    values_x = np.array(values_x, dtype=np.float64)
    values_y = np.array(values_y, dtype=np.float64)

    if total_time is None:
        total_time = max(times_x.max(), times_y.max()) + 1

    x = np.zeros(total_time, dtype=np.float64)
    y = np.zeros(total_time, dtype=np.float64)

    for i, t in enumerate(times_x):
        x[t] = values_x[i]

    for i, t in enumerate(times_y):
        y[t] = values_y[i]

    return x, y, times_x, times_y


def create_random_arrays(n, seed=42, time_range=1000):
    """
    Create random test arrays with sparse observations.

    Args:
        n: Number of observations
        seed: Random seed for reproducibility
        time_range: Maximum time value

    Returns:
        Tuple of (x, y, t_x, t_y)
    """
    np.random.seed(seed)

    # Generate random walk values
    values_x = np.cumsum(np.random.randn(n)).astype(np.float64)
    values_y = np.cumsum(np.random.randn(n)).astype(np.float64)

    # Generate sparse time indices
    t_x = np.sort(np.random.choice(time_range, n, replace=False)).astype(np.int64)
    t_y = np.sort(np.random.choice(time_range, n, replace=False)).astype(np.int64)

    # Create dense arrays
    x = np.zeros(time_range, dtype=np.float64)
    y = np.zeros(time_range, dtype=np.float64)

    for i, t in enumerate(t_x):
        x[t] = values_x[i]
    for i, t in enumerate(t_y):
        y[t] = values_y[i]

    return x, y, t_x, t_y


def create_correlated_arrays(n, seed=42, lag=0, noise_level=0.1, time_range=1000):
    """
    Create two correlated arrays where Y is a lagged, noisy copy of X.

    For proper correlation, we use the same time indices for both series,
    but shift Y's times by the lag amount. This ensures the underlying
    values at corresponding indices are correlated.

    Args:
        n: Number of observations
        seed: Random seed
        lag: Time lag to apply to Y (positive means Y lags X)
        noise_level: Amount of noise to add to Y
        time_range: Maximum time value

    Returns:
        Tuple of (x, y, t_x, t_y)
    """
    np.random.seed(seed)

    # Generate base random walk
    values = np.cumsum(np.random.randn(n)).astype(np.float64)

    # X gets the original values
    values_x = values.copy()

    # Y gets a noisy copy
    np.random.seed(seed + 1)
    noise = np.random.randn(n) * noise_level
    values_y = (values + noise).astype(np.float64)

    # Use uniform time spacing to ensure proper correlation detection
    # This is more reliable for unit tests than random spacing
    spacing = (time_range - abs(lag) - 10) // n
    t_x = np.arange(0, n * spacing, spacing, dtype=np.int64)

    # Y has the same spacing pattern but shifted by lag
    t_y = (t_x + lag).astype(np.int64)

    # Create dense arrays
    total_time = max(t_x.max(), t_y.max()) + 1
    x = np.zeros(total_time, dtype=np.float64)
    y = np.zeros(total_time, dtype=np.float64)

    for i, t in enumerate(t_x):
        x[t] = values_x[i]
    for i, t in enumerate(t_y):
        y[t] = values_y[i]

    return x, y, t_x, t_y


# =============================================================================
# Test Class: L2 Norm of Array Differences
# =============================================================================


class TestL2NormOfArrDiff:
    """Tests for the l2_norm_of_arr_diff helper function."""

    def test_constant_series_returns_epsilon(self):
        """Constant series has zero differences, norm should be ~1e-8."""
        # All values the same: differences are 0
        x = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
        t_x = np.array([0, 1, 2, 3], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        # Result should be approximately 1e-8 (the stability epsilon)
        assert result == pytest.approx(1e-8, abs=1e-10)

    def test_known_norm_single_difference(self):
        """Test with a known mathematical norm (single difference)."""
        # x = [0, 3] at t = [0, 1]
        # diff = 3, norm = sqrt(9) + 1e-8 = 3.0 + 1e-8
        x = np.array([0.0, 3.0], dtype=np.float64)
        t_x = np.array([0, 1], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        expected = 3.0 + 1e-8
        assert result == pytest.approx(expected, rel=1e-10)

    def test_known_norm_multiple_differences(self):
        """Test with multiple differences summed (3-4-5 triangle)."""
        # x = [0, 3, 7] at t = [0, 1, 2]
        # diffs = [3, 4], squares = [9, 16], sum = 25
        # norm = sqrt(25) + 1e-8 = 5.0 + 1e-8
        x = np.array([0.0, 3.0, 7.0], dtype=np.float64)
        t_x = np.array([0, 1, 2], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        expected = 5.0 + 1e-8
        assert result == pytest.approx(expected, rel=1e-10)

    def test_sparse_time_indices(self):
        """Test with non-consecutive time indices (sparse observations)."""
        # Observations at times 0, 5, 10 with values 0, 4, 7
        # diffs = [4, 3], squares = [16, 9], sum = 25
        # norm = sqrt(25) + 1e-8 = 5.0 + 1e-8
        x = np.zeros(11, dtype=np.float64)
        x[0] = 0.0
        x[5] = 4.0
        x[10] = 7.0
        t_x = np.array([0, 5, 10], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        expected = 5.0 + 1e-8
        assert result == pytest.approx(expected, rel=1e-10)

    def test_negative_differences(self):
        """Negative differences should be squared correctly."""
        # x = [10, 6, 0] at t = [0, 1, 2]
        # diffs = [-4, -6], squares = [16, 36], sum = 52
        # norm = sqrt(52) + 1e-8
        x = np.array([10.0, 6.0, 0.0], dtype=np.float64)
        t_x = np.array([0, 1, 2], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        expected = np.sqrt(52) + 1e-8
        assert result == pytest.approx(expected, rel=1e-10)

    def test_single_observation_returns_epsilon(self):
        """Single observation means no differences, should return epsilon."""
        x = np.array([42.0], dtype=np.float64)
        t_x = np.array([0], dtype=np.int64)

        result = l2_norm_of_arr_diff(t_x, x)

        # With single point, loop doesn't execute, returns 0 + 1e-8
        assert result == pytest.approx(1e-8, abs=1e-10)


# =============================================================================
# Test Class: Basic Correctness Tests
# =============================================================================


class TestShiftedModifiedHYEstimator:
    """Tests for the shifted_modified_hy_estimator function."""

    def test_self_correlation_maximum(self):
        """Self-correlation at zero lag should give maximum contrast."""
        # Same series correlated with itself at k=0
        # Should return 1.0 (or close) when normalized
        n = 100
        np.random.seed(42)
        values = np.cumsum(np.random.randn(n)).astype(np.float64)
        t = np.arange(n, dtype=np.int64)

        x = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x[i] = values[i]

        result = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        # Self-correlation should be 1.0 when normalized
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_uncorrelated_series_near_zero(self):
        """Uncorrelated random series should have near-zero contrast."""
        # Two independent random series
        x, y, t_x, t_y = create_random_arrays(n=200, seed=42, time_range=500)

        result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=0, normalize=True)

        # Contrast should be small (< 0.3 for random series)
        # Note: We use a somewhat relaxed bound since random walks can have some correlation
        assert abs(result) < 0.5

    def test_positive_lag_detection(self):
        """Series with known positive lag should peak at correct lag."""
        # Create correlated series where Y lags X by 50 time units
        x, y, t_x, t_y = create_correlated_arrays(
            n=100, seed=42, lag=50, noise_level=0.05, time_range=500
        )

        # Compute contrasts for a range of lags
        lag_range = range(-100, 101, 5)
        contrasts = []
        for k in lag_range:
            c = shifted_modified_hy_estimator(x, y, t_x, t_y, k=k, normalize=True)
            contrasts.append(c)

        # Find the lag with maximum contrast
        max_idx = np.argmax(contrasts)
        detected_lag = list(lag_range)[max_idx]

        # Peak should be near the true lag (within reasonable tolerance)
        # Note: Irregular sampling and noise affect precision
        assert abs(detected_lag - 50) <= 20

    def test_negative_lag_detection(self):
        """Series with known negative lag should peak at correct lag."""
        # Y leads X by 50 time units (lag = -50)
        x, y, t_x, t_y = create_correlated_arrays(
            n=100, seed=42, lag=-50, noise_level=0.05, time_range=500
        )

        # Compute contrasts for a range of lags
        lag_range = range(-100, 101, 5)
        contrasts = []
        for k in lag_range:
            c = shifted_modified_hy_estimator(x, y, t_x, t_y, k=k, normalize=True)
            contrasts.append(c)

        # Find the lag with maximum contrast
        max_idx = np.argmax(contrasts)
        detected_lag = list(lag_range)[max_idx]

        # Peak should be near the negative true lag
        assert abs(detected_lag - (-50)) <= 20

    def test_symmetric_lags(self):
        """Contrast at lag k vs -k should behave predictably for symmetric data."""
        # For self-correlation, contrasts should be symmetric around k=0
        n = 100
        np.random.seed(42)
        values = np.cumsum(np.random.randn(n)).astype(np.float64)
        t = np.arange(n, dtype=np.int64)

        x = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x[i] = values[i]

        contrast_positive = shifted_modified_hy_estimator(x, x, t, t, k=10, normalize=True)
        contrast_negative = shifted_modified_hy_estimator(x, x, t, t, k=-10, normalize=True)

        # For self-correlation, |contrast(k)| and |contrast(-k)| should be similar
        # (not necessarily equal due to edge effects)
        assert abs(abs(contrast_positive) - abs(contrast_negative)) < 0.2


# =============================================================================
# Test Class: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_two_observations(self):
        """Minimum case with two observations (one interval)."""
        # Two points define one interval each
        x, y, t_x, t_y = create_simple_arrays(
            values_x=[0.0, 1.0],
            times_x=[0, 1],
            values_y=[0.0, 1.0],
            times_y=[0, 1],
            total_time=2
        )

        result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=0, normalize=True)

        # Should return finite value
        assert np.isfinite(result)
        # Self-correlated data should give 1.0
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_non_overlapping_time_ranges(self):
        """Non-overlapping time ranges should return zero contrast."""
        # t_x in [0, 100], t_y in [200, 300]
        # No overlap = zero covariance
        x, y, t_x, t_y = create_simple_arrays(
            values_x=[0.0, 1.0, 2.0, 3.0, 4.0],
            times_x=[0, 25, 50, 75, 100],
            values_y=[0.0, 1.0, 2.0, 3.0, 4.0],
            times_y=[200, 225, 250, 275, 300],
            total_time=301
        )

        # At k=0, intervals don't overlap
        result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=0, normalize=True)

        # No overlap should give zero contrast
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_very_large_lag(self):
        """Lag larger than time range should handle gracefully."""
        x, y, t_x, t_y = create_random_arrays(n=50, seed=42, time_range=100)

        # Lag much larger than the time range
        result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=1000, normalize=True)

        # Should return finite value (likely 0 due to no overlap)
        assert np.isfinite(result)
        # With such a large lag, no intervals should overlap
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_very_large_negative_lag(self):
        """Very large negative lag should also handle gracefully."""
        x, y, t_x, t_y = create_random_arrays(n=50, seed=42, time_range=100)

        result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=-1000, normalize=True)

        assert np.isfinite(result)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_identical_observations_different_series(self):
        """Two series with identical values but different times."""
        # Same values, but observed at different times
        x, y, t_x, t_y = create_simple_arrays(
            values_x=[0.0, 1.0, 2.0, 3.0],
            times_x=[0, 10, 20, 30],
            values_y=[0.0, 1.0, 2.0, 3.0],
            times_y=[5, 15, 25, 35],  # Offset by 5
            total_time=40
        )

        # At k=0, some overlap exists
        result_k0 = shifted_modified_hy_estimator(x, y, t_x, t_y, k=0, normalize=True)

        # At k=5, intervals should align better
        result_k5 = shifted_modified_hy_estimator(x, y, t_x, t_y, k=5, normalize=True)

        # Both should be finite
        assert np.isfinite(result_k0)
        assert np.isfinite(result_k5)

        # Both results should be positive (same direction increments)
        assert result_k0 > 0
        assert result_k5 > 0


# =============================================================================
# Test Class: Numerical Stability
# =============================================================================


class TestNumericalStability:
    """Tests for numerical stability with extreme values."""

    def test_large_values(self):
        """Very large values (1e10) should not cause overflow."""
        n = 50
        np.random.seed(42)

        # Create values scaled by 1e10
        values = np.cumsum(np.random.randn(n)).astype(np.float64) * 1e10
        t = np.arange(n, dtype=np.int64)

        x = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x[i] = values[i]

        result = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        # Should be finite and normalized to ~1.0
        assert np.isfinite(result)
        assert result == pytest.approx(1.0, rel=1e-5)

    def test_small_values(self):
        """Very small values (1e-10) should not cause underflow."""
        n = 50
        np.random.seed(42)

        # Create values scaled by 1e-10
        values = np.cumsum(np.random.randn(n)).astype(np.float64) * 1e-10
        t = np.arange(n, dtype=np.int64)

        x = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x[i] = values[i]

        result = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        # Should be finite (the 1e-8 epsilon in l2_norm helps here)
        assert np.isfinite(result)

    def test_normalized_vs_unnormalized(self):
        """Normalized result should differ from unnormalized."""
        x, y, t_x, t_y = create_random_arrays(n=50, seed=42, time_range=100)

        result_normalized = shifted_modified_hy_estimator(
            x, y, t_x, t_y, k=0, normalize=True
        )
        result_unnormalized = shifted_modified_hy_estimator(
            x, y, t_x, t_y, k=0, normalize=False
        )

        # Both should be finite
        assert np.isfinite(result_normalized)
        assert np.isfinite(result_unnormalized)

        # Results should differ (unless covariance is exactly 0)
        # For random data, they should almost certainly differ
        if result_unnormalized != 0.0:
            assert result_normalized != result_unnormalized

    def test_mixed_positive_negative_increments(self):
        """Handle mix of positive and negative increments correctly."""
        # Create alternating up-down pattern
        values = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        t = np.arange(6, dtype=np.int64)

        x = values.copy()

        result = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        assert np.isfinite(result)
        assert result == pytest.approx(1.0, rel=1e-6)

    def test_zero_variance_series(self):
        """Handle series with zero variance (constant values)."""
        # All observations have the same value
        values = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
        t = np.arange(4, dtype=np.int64)

        x = values.copy()

        # With normalize=True, this uses l2_norm which adds 1e-8 epsilon
        result = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        # Should be finite due to epsilon
        assert np.isfinite(result)
        # Covariance of constant series is 0
        assert result == pytest.approx(0.0, abs=1e-10)


# =============================================================================
# Test Class: Integration with LeadLag Class
# =============================================================================


class TestLeadLagIntegration:
    """Integration tests using the full LeadLag pipeline."""

    def test_known_lag_detected(self):
        """LeadLag should detect known lag in test pair."""
        # Use uniform spacing to avoid data pruning issues
        ts1, ts2 = generate_test_pair(
            n=2000, seed=42, true_lag=50, irregular=False,
            base_spacing_ms=1.0, min_interval_us=1000
        )
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.001)
        ll.run_inference()

        # Expected lag: 50 * 0.001 = 0.05 seconds (approximately)
        # Allow tolerance due to noise
        assert ll.lead_lag is not None
        assert abs(ll.lead_lag - 0.05) < 0.025

    def test_zero_lag_detected(self):
        """Zero-lag pair should give lead_lag near zero."""
        # Use uniform spacing to avoid data pruning issues
        ts1, ts2 = generate_test_pair(
            n=2000, seed=42, true_lag=0, noise_level=0.1, irregular=False,
            base_spacing_ms=1.0, min_interval_us=1000
        )
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.001)
        ll.run_inference()

        assert ll.lead_lag is not None
        # Zero lag should be detected close to zero
        assert abs(ll.lead_lag) < 0.025

    def test_negative_lag_detected(self):
        """Negative lag pair should give negative lead_lag value."""
        # Use uniform spacing to avoid data pruning issues
        ts1, ts2 = generate_test_pair(
            n=2000, seed=42, true_lag=-50, noise_level=0.1, irregular=False,
            base_spacing_ms=1.0, min_interval_us=1000
        )
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.001)
        ll.run_inference()

        # Expected lag: -50 * 0.001 = -0.05 seconds
        assert ll.lead_lag is not None
        assert abs(ll.lead_lag - (-0.05)) < 0.025

    def test_high_noise_still_detects_lag(self):
        """Even with high noise, lag detection should work with enough data."""
        # Use uniform spacing and more data to overcome noise
        ts1, ts2 = generate_test_pair(
            n=5000, seed=42, true_lag=50, noise_level=0.5, irregular=False,
            base_spacing_ms=1.0, min_interval_us=1000
        )
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.001)
        ll.run_inference()

        # High noise means less precision, but should still be in ballpark
        assert ll.lead_lag is not None
        assert abs(ll.lead_lag - 0.05) < 0.04

    def test_contrasts_array_populated(self):
        """After inference, contrasts array should be populated."""
        ts1, ts2 = generate_test_pair(n=500, seed=42, true_lag=50)
        ll = LeadLag(ts1, ts2, max_lag=0.05, verbose=False, min_precision=0.0001)
        ll.run_inference()

        assert ll.contrasts is not None
        assert len(ll.contrasts) > 0
        assert all(np.isfinite(ll.contrasts))
        # All contrasts should be non-negative (we take absolute value)
        assert all(c >= 0 for c in ll.contrasts)

    def test_llr_property(self):
        """Lead-lag ratio should be computed correctly."""
        ts1, ts2 = generate_test_pair(n=1000, seed=42, true_lag=50)
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.0001)
        ll.run_inference()

        # LLR is the ratio of positive to negative lag contrasts
        assert ll.llr is not None
        assert np.isfinite(ll.llr)
        # With positive lag, LLR > 1 (positive lags dominate)
        assert ll.llr > 1.0


# =============================================================================
# Test Class: Reproducibility
# =============================================================================


class TestReproducibility:
    """Tests ensuring deterministic, reproducible results."""

    def test_same_seed_same_result(self):
        """Same seed should produce identical results."""
        x1, y1, t_x1, t_y1 = create_random_arrays(n=100, seed=42, time_range=200)
        x2, y2, t_x2, t_y2 = create_random_arrays(n=100, seed=42, time_range=200)

        result1 = shifted_modified_hy_estimator(x1, y1, t_x1, t_y1, k=0, normalize=True)
        result2 = shifted_modified_hy_estimator(x2, y2, t_x2, t_y2, k=0, normalize=True)

        assert result1 == result2

    def test_different_seed_different_result(self):
        """Different seeds should produce different results."""
        x1, y1, t_x1, t_y1 = create_random_arrays(n=100, seed=42, time_range=200)
        x2, y2, t_x2, t_y2 = create_random_arrays(n=100, seed=99, time_range=200)

        result1 = shifted_modified_hy_estimator(x1, y1, t_x1, t_y1, k=0, normalize=True)
        result2 = shifted_modified_hy_estimator(x2, y2, t_x2, t_y2, k=0, normalize=True)

        assert result1 != result2


# =============================================================================
# Test Class: Properties and Invariants
# =============================================================================


class TestPropertiesAndInvariants:
    """Tests for mathematical properties the estimator should satisfy."""

    def test_contrast_is_nonnegative(self):
        """Contrast (absolute cross-correlation) should always be >= 0."""
        # Test with various lags
        x, y, t_x, t_y = create_random_arrays(n=100, seed=42, time_range=200)

        for k in range(-50, 51, 10):
            result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=k, normalize=True)
            assert result >= 0, f"Negative contrast at k={k}: {result}"

    def test_normalized_contrast_bounded(self):
        """Normalized contrast should be in [0, 1]."""
        # For correlated data, normalized contrast should not exceed 1
        x, y, t_x, t_y = create_correlated_arrays(
            n=100, seed=42, lag=0, noise_level=0.0, time_range=200
        )

        for k in range(-20, 21, 5):
            result = shifted_modified_hy_estimator(x, y, t_x, t_y, k=k, normalize=True)
            assert 0 <= result <= 1.01, f"Contrast out of bounds at k={k}: {result}"

    def test_self_correlation_is_maximum(self):
        """Self-correlation at k=0 should be the maximum contrast."""
        n = 100
        np.random.seed(42)
        values = np.cumsum(np.random.randn(n)).astype(np.float64)
        t = np.arange(n, dtype=np.int64)

        x = np.zeros(n, dtype=np.float64)
        for i in range(n):
            x[i] = values[i]

        contrast_zero = shifted_modified_hy_estimator(x, x, t, t, k=0, normalize=True)

        # Check that k=0 gives the maximum
        for k in [-20, -10, -5, 5, 10, 20]:
            contrast_k = shifted_modified_hy_estimator(x, x, t, t, k=k, normalize=True)
            assert contrast_zero >= contrast_k, f"k=0 not maximum: {contrast_zero} vs {contrast_k} at k={k}"
