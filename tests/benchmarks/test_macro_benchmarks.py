"""
Macro-benchmarks for end-to-end inference.

These benchmarks measure complete LeadLag inference performance,
which is what users actually experience.

Run with:
    uv run pytest tests/benchmarks/test_macro_benchmarks.py -v

For detailed stats:
    uv run pytest tests/benchmarks/test_macro_benchmarks.py -v --benchmark-verbose
"""

import os

import pytest

from tests.test_utils import generate_test_pair, generate_medium_test_pair
from lead_lag import LeadLag


class TestInferenceBenchmarks:
    """Benchmark complete inference pipeline."""

    def test_inference_small(self, benchmark):
        """
        Benchmark inference with small data (n=500, ~100 lags).

        Expected baseline: ~50-200ms
        """
        ts1, ts2 = generate_test_pair(n=500, seed=42, true_lag=25)
        ll = LeadLag(ts1, ts2, max_lag=0.05, verbose=False, min_precision=0.0001)

        def run():
            ll.run_inference(num_threads=1)
            return ll.lead_lag

        result = benchmark.pedantic(run, rounds=5, warmup_rounds=1)
        assert result is not None

    def test_inference_medium(self, benchmark):
        """
        Benchmark inference with medium data (n=2000, ~200 lags).

        This is the primary benchmark for Phase 1/2 comparison.
        Expected baseline: ~500ms-2s
        """
        ts1, ts2 = generate_test_pair(n=2000, seed=42, true_lag=50)
        ll = LeadLag(ts1, ts2, max_lag=0.1, verbose=False, min_precision=0.0001)

        def run():
            ll.run_inference(num_threads=1)
            return ll.lead_lag

        result = benchmark.pedantic(run, rounds=3, warmup_rounds=1)
        assert result is not None

    def test_inference_single_vs_multi_thread(self, benchmark):
        """
        Benchmark multi-threaded inference.

        Current implementation uses multiprocessing.Pool.
        Phase 2 will replace with OpenMP prange.
        """
        ts1, ts2 = generate_test_pair(n=1000, seed=42, true_lag=25)
        ll = LeadLag(ts1, ts2, max_lag=0.05, verbose=False, min_precision=0.0001)
        num_threads = min(4, os.cpu_count() or 1)

        def run():
            ll.run_inference(num_threads=num_threads)
            return ll.lead_lag

        result = benchmark.pedantic(run, rounds=3, warmup_rounds=1)
        assert result is not None


class TestScalingBenchmarks:
    """Benchmark scaling behavior."""

    @pytest.mark.parametrize("n", [100, 500, 1000, 2000])
    def test_data_size_scaling(self, benchmark, n):
        """
        Benchmark how performance scales with data size.

        Expected: O(n log n) per lag, so roughly linear scaling.
        """
        ts1, ts2 = generate_test_pair(n=n, seed=42, true_lag=max(10, n // 20))
        # Use proportional max_lag to keep lag count similar
        max_lag = 0.05

        ll = LeadLag(ts1, ts2, max_lag=max_lag, verbose=False, min_precision=0.0001)

        def run():
            ll.run_inference(num_threads=1)
            return ll.lead_lag

        result = benchmark.pedantic(run, rounds=3, warmup_rounds=1)
        assert result is not None

    @pytest.mark.parametrize("max_lag", [0.02, 0.05, 0.1])
    def test_lag_range_scaling(self, benchmark, max_lag):
        """
        Benchmark how performance scales with lag range.

        More lags = more estimator calls = linear scaling.
        """
        ts1, ts2 = generate_test_pair(n=1000, seed=42, true_lag=25)
        ll = LeadLag(ts1, ts2, max_lag=max_lag, verbose=False, min_precision=0.0001)

        def run():
            ll.run_inference(num_threads=1)
            return ll.lead_lag

        result = benchmark.pedantic(run, rounds=3, warmup_rounds=1)
        assert result is not None
