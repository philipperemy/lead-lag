"""
Micro-benchmarks for individual functions.

These benchmarks measure the performance of core functions in isolation,
helping identify specific optimization opportunities.

Run with:
    uv run pytest tests/benchmarks/test_micro_benchmarks.py -v

For JSON output:
    uv run pytest tests/benchmarks/test_micro_benchmarks.py --benchmark-json=micro.json
"""

from bisect import bisect_left

import numpy as np
import pytest

from lead_lag.lead_lag_impl import shifted_modified_hy_estimator, l2_norm_of_arr_diff


class TestEstimatorMicroBenchmarks:
    """Benchmark the core HY estimator function."""

    def test_estimator_single_call_small(self, benchmark, small_arrays):
        """
        Benchmark single estimator call with small data (n=500).

        This is the core function we're optimizing in Phase 1.
        Expected baseline: ~1-5ms per call.
        """
        x, y, t_x, t_y = small_arrays

        result = benchmark(
            shifted_modified_hy_estimator,
            x, y, t_x, t_y, 0, True  # k=0, normalize=True
        )

        assert np.isfinite(result)

    def test_estimator_single_call_medium(self, benchmark, medium_arrays):
        """
        Benchmark single estimator call with medium data (n=5000).

        Expected baseline: ~10-50ms per call.
        """
        x, y, t_x, t_y = medium_arrays

        result = benchmark(
            shifted_modified_hy_estimator,
            x, y, t_x, t_y, 0, True
        )

        assert np.isfinite(result)

    def test_estimator_unnormalized(self, benchmark, small_arrays):
        """
        Benchmark estimator without normalization.

        Normalization adds l2_norm_of_arr_diff overhead.
        Compare with normalized to quantify normalization cost.
        """
        x, y, t_x, t_y = small_arrays

        result = benchmark(
            shifted_modified_hy_estimator,
            x, y, t_x, t_y, 0, False  # normalize=False
        )

        assert np.isfinite(result)


class TestHelperMicroBenchmarks:
    """Benchmark helper functions."""

    def test_l2_norm_small(self, benchmark, small_arrays):
        """
        Benchmark L2 norm computation (n=500).

        This is called twice per estimator call when normalize=True.
        """
        x, _, t_x, _ = small_arrays

        result = benchmark(l2_norm_of_arr_diff, t_x, x)

        assert result > 0

    def test_bisect_left_overhead(self, benchmark):
        """
        Benchmark Python bisect_left to quantify overhead.

        This is called O(n) times per estimator call.
        Phase 1 will replace this with a cdef binary search.
        Expected: ~100-200ns per call.
        """
        arr = np.arange(10000, dtype=np.int64)
        target = 5000

        result = benchmark(bisect_left, arr, target)

        assert result == 5000


class TestLoopOverheadBenchmarks:
    """Benchmark loop-related overhead."""

    def test_zip_iteration_overhead(self, benchmark):
        """
        Benchmark zip() iteration pattern used in current implementation.

        Phase 1 will replace this with explicit indexing.
        """
        arr = np.arange(1000, dtype=np.int64)

        def zip_pattern():
            total = 0
            for pair in zip(arr, arr[1:]):
                total += pair[0] + pair[1]
            return total

        result = benchmark(zip_pattern)
        assert result > 0

    def test_explicit_indexing(self, benchmark):
        """
        Benchmark explicit indexing pattern (Phase 1 target).

        Compare with zip_pattern to quantify improvement potential.
        """
        arr = np.arange(1000, dtype=np.int64)

        def explicit_pattern():
            total = 0
            n = len(arr)
            for i in range(n - 1):
                total += arr[i] + arr[i + 1]
            return total

        result = benchmark(explicit_pattern)
        assert result > 0
