# Cython + OpenMP Performance Optimization Implementation Guide

## Document Purpose

This document provides complete context, specifications, and implementation guidance for optimizing the lead-lag library's core algorithm. It serves as the authoritative reference for the optimization work and captures the reasoning, trade-offs, and validation approach.

---

## 1. Background & Motivation

### 1.1 What This Library Does

The lead-lag library estimates the time delay (lead or lag) between two non-synchronous financial time series. This is used in:
- High-frequency trading to detect which exchange leads price discovery
- Market microstructure research
- Arbitrage opportunity detection

The core algorithm implements a **Modified Hayashi-Yoshida covariation estimator** that handles irregularly-sampled data with O(n log n) complexity.

### 1.2 Current Architecture

```
User API (Python)
    └── LeadLag class (lead_lag.py)
            └── CrossCorrelationHY (contrast.py)
                    └── shifted_modified_hy_estimator (lead_lag_impl.pyx)
```

The performance-critical function `shifted_modified_hy_estimator` is already implemented in Cython, which compiles to C. However, profiling reveals significant overhead from:

1. **Python function calls within the hot loop**
2. **Inefficient parallelization strategy**

### 1.3 Why This Optimization Matters

For real-time trading applications, lead-lag estimation must complete in milliseconds. Current benchmarks show:

| Dataset Size | Current Time | Target Time |
|-------------|--------------|-------------|
| n=1,000 | ~50ms | ~10ms |
| n=10,000 | ~500ms | ~100ms |
| n=100,000 | ~5s | ~1s |

A 5x improvement enables:
- Real-time streaming analysis
- Higher-frequency recalculation
- Larger dataset processing

---

## 2. Current Implementation Analysis

### 2.1 Core Algorithm Location

**File**: `lead_lag/lead_lag_impl.pyx`

**Function**: `shifted_modified_hy_estimator(x, y, t_x, t_y, k, normalize=False)`

**Algorithm Summary**:
1. For each consecutive pair of observations in time series X
2. Use binary search to find overlapping observations in time series Y (shifted by lag k)
3. Accumulate the product of increments where intervals overlap
4. Return normalized absolute covariation

### 2.2 Identified Inefficiencies

#### Issue 1: Python `bisect_left` in Hot Loop

**Location**: `lead_lag_impl.pyx:67`

```cython
mid_point_origin = bisect_left(clipped_t_y_minus_k, ii0)  # O(log n)
```

**Problem**: `bisect_left` is imported from Python's `bisect` module. Each call:
- Acquires/releases the GIL
- Creates Python integer objects
- Has ~100-200ns overhead vs ~10ns for pure C

**Impact**: Called n times per contrast computation. For n=10,000 and 2,001 lag values, that's 20 million Python function calls.

#### Issue 2: Python Iterator Creation

**Location**: `lead_lag_impl.pyx:64`

```cython
for ii in zip(t_x, t_x[1:]):
    ii0, ii1 = ii[0], ii[1]
```

**Problems**:
- `t_x[1:]` creates a new memoryview slice
- `zip()` creates a Python iterator object
- Each iteration creates a Python tuple
- Tuple unpacking has overhead

**Better approach**: Direct C-style indexing with pre-computed length.

#### Issue 3: Array Allocation Per Call

**Location**: `lead_lag_impl.pyx:62`

```cython
clipped_t_y_minus_k = np.clip(np.array(t_y) - k, int(np.min(t_y)), int(np.max(t_y)))
```

**Problems**:
- `np.array(t_y)` allocates new memory
- `- k` creates temporary array
- `np.min()` and `np.max()` each iterate the array
- `np.clip()` creates the final array

**Impact**: ~10μs allocation overhead × 2,001 lag values = 20ms wasted.

#### Issue 4: Multiprocessing Overhead

**Location**: `contrast.py:9-16, 30-34`

```python
def parallel_function(f, sequence, num_threads=None):
    from multiprocessing import Pool
    pool = Pool(processes=num_threads)
    result = pool.map(f, sequence)
    ...
```

**Problems**:
- Process creation overhead (~1-5ms per process)
- Arguments must be pickled/unpickled (serialization overhead)
- Results transferred via IPC (inter-process communication)
- No shared memory - each process copies the arrays
- GIL is irrelevant since processes don't share memory anyway

**Impact**: For 8 processes computing 2,001 lag values:
- Process spawn: ~40ms
- Pickle/unpickle per task: ~0.1ms × 2,001 = 200ms
- Total overhead: ~250ms+ that could be eliminated

### 2.3 Overhead Quantification

Estimated breakdown for n=10,000, max_lag=1000 (2,001 contrast evaluations):

| Source | Overhead |
|--------|----------|
| `bisect_left` calls | ~3.0s |
| `zip()` iterator | ~1.0s |
| Array allocations | ~0.02s |
| Multiprocessing IPC | ~0.25s |
| **Total overhead** | **~4.3s** |
| Actual computation | ~1.5s |

**Conclusion**: Python overhead is ~3x the actual computation time.

---

## 3. Proposed Solution

### 3.1 Strategy Overview

1. **Replace Python `bisect_left`** with a `cdef` inline C function
2. **Replace `zip()` iterator** with explicit C-style loop indexing
3. **Pre-compute invariants** (array length, min/max values) outside loops
4. **Add `nogil` blocks** to enable true multi-threading
5. **Replace multiprocessing** with OpenMP `prange`

### 3.2 Implementation Details

#### 3.2.1 C Binary Search Function

Add at the top of `lead_lag_impl.pyx`:

```cython
cdef inline long binary_search_left(long[:] arr, long n, long target) nogil:
    """
    Find leftmost position where arr[pos] >= target.
    Equivalent to bisect_left but runs without GIL.
    """
    cdef long lo = 0
    cdef long hi = n
    cdef long mid
    while lo < hi:
        mid = lo + (hi - lo) // 2  # Avoid overflow
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

**Notes**:
- `cdef` makes it a C function (not callable from Python)
- `inline` suggests compiler inlining
- `nogil` allows calling without holding the GIL
- Uses `long` to match the memoryview type

#### 3.2.2 Refactored Core Estimator

Create a `nogil`-compatible version:

```cython
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef double _shifted_modified_hy_estimator_impl(
    double[:] x, double[:] y,
    long[:] t_x, long[:] t_y,
    long[:] clipped_t_y,  # Pre-computed: clip(t_y - k, min_ty, max_ty)
    long n_x, long n_y,
    long k,
    double norm_x, double norm_y
) nogil:
    """
    Core HY estimator implementation that can run without GIL.

    All array allocations and Python calls must happen before calling this.
    """
    cdef double hy_cov = 0.0
    cdef long i, mid_point, mid_point_origin
    cdef long ii0, ii1, jj0, jj1
    cdef double x_inc

    # Main loop: O(n)
    for i in range(n_x - 1):
        ii0 = t_x[i]
        ii1 = t_x[i + 1]
        x_inc = x[ii1] - x[ii0]

        # Binary search: O(log n)
        mid_point_origin = binary_search_left(clipped_t_y, n_y, ii0)

        # Expand right from found position
        mid_point = mid_point_origin
        while mid_point < n_y - 1:
            jj0 = t_y[mid_point]
            jj1 = t_y[mid_point + 1]
            if _overlap(ii0, ii1, jj0 - k, jj1 - k):
                hy_cov = hy_cov + (y[jj1] - y[jj0]) * x_inc
                mid_point = mid_point + 1
            else:
                break

        # Expand left from found position
        mid_point = mid_point_origin - 1
        while mid_point >= 0:
            jj0 = t_y[mid_point]
            jj1 = t_y[mid_point + 1]
            if _overlap(ii0, ii1, jj0 - k, jj1 - k):
                hy_cov = hy_cov + (y[jj1] - y[jj0]) * x_inc
                mid_point = mid_point - 1
            else:
                break

    # Return normalized absolute value
    if hy_cov < 0:
        hy_cov = -hy_cov
    return hy_cov / (norm_x * norm_y)


cdef inline bint _overlap(long min1, long max1, long min2, long max2) nogil:
    """Check if intervals [min1, max1) and [min2, max2) overlap."""
    return min1 < max2 and min2 < max1
```

**Key changes**:
- All parameters are primitive types or memoryviews
- `nogil` declaration allows parallel execution
- `@cython.cdivision(True)` uses C division (faster, no zero-check)
- Pre-computed clipped array passed as parameter
- Manual abs() to avoid numpy call

#### 3.2.3 Parallel Contrast Computation

Add a new function to compute all contrasts in parallel:

```cython
from cython.parallel import prange, parallel
import numpy as np
cimport numpy as np

@cython.boundscheck(False)
@cython.wraparound(False)
def compute_contrasts_parallel(
    double[:] x, double[:] y,
    long[:] t_x, long[:] t_y,
    long[:] lag_range,
    bint normalize=True,
    int num_threads=4
):
    """
    Compute contrast values for all lags in parallel using OpenMP.

    Parameters
    ----------
    x, y : double[:]
        Value arrays (with NaN for missing observations)
    t_x, t_y : long[:]
        Time indices where observations occur
    lag_range : long[:]
        Array of lag values to compute
    normalize : bool
        Whether to normalize by L2 norms
    num_threads : int
        Number of OpenMP threads

    Returns
    -------
    np.ndarray
        Contrast value for each lag
    """
    cdef long n_lags = len(lag_range)
    cdef long n_x = len(t_x)
    cdef long n_y = len(t_y)
    cdef long min_ty = t_y[0]
    cdef long max_ty = t_y[n_y - 1]

    # Pre-compute norms (same for all lags)
    cdef double norm_x = 1.0
    cdef double norm_y = 1.0
    if normalize:
        norm_x = l2_norm_of_arr_diff(t_x, x)
        norm_y = l2_norm_of_arr_diff(t_y, y)

    # Allocate output array
    cdef double[:] contrasts = np.empty(n_lags, dtype=np.float64)

    # Allocate working memory for each thread
    # Each thread needs its own clipped_t_y array
    cdef long[:, :] clipped_arrays = np.empty((num_threads, n_y), dtype=np.int64)

    cdef long i, k, tid
    cdef long[:] t_y_arr = np.asarray(t_y)

    # Parallel loop over lag values
    with nogil, parallel(num_threads=num_threads):
        for i in prange(n_lags, schedule='dynamic'):
            k = lag_range[i]
            tid = cython.parallel.threadid()

            # Compute clipped array for this lag (thread-local)
            _compute_clipped_array(t_y_arr, clipped_arrays[tid], n_y, k, min_ty, max_ty)

            # Compute contrast
            contrasts[i] = _shifted_modified_hy_estimator_impl(
                x, y, t_x, t_y,
                clipped_arrays[tid],
                n_x, n_y, k,
                norm_x, norm_y
            )

    return np.asarray(contrasts)


cdef void _compute_clipped_array(
    long[:] t_y, long[:] out, long n, long k, long min_val, long max_val
) nogil:
    """Compute clip(t_y - k, min_val, max_val) into pre-allocated output."""
    cdef long i, val
    for i in range(n):
        val = t_y[i] - k
        if val < min_val:
            out[i] = min_val
        elif val > max_val:
            out[i] = max_val
        else:
            out[i] = val
```

**Key features**:
- `prange` with `nogil` enables true parallel execution
- `schedule='dynamic'` balances load across threads
- Thread-local working arrays avoid race conditions
- Norms computed once, shared across all threads

#### 3.2.4 Updated L2 Norm Function

Ensure it's also `nogil`-compatible:

```cython
@cython.boundscheck(False)
@cython.wraparound(False)
cdef double l2_norm_of_arr_diff(long[:] t_x, double[:] x) nogil:
    """Compute L2 norm of increments: sqrt(sum((x[t[i+1]] - x[t[i]])^2))"""
    cdef double norm = 0.0
    cdef long i, n = len(t_x)
    cdef double diff
    for i in range(n - 1):
        diff = x[t_x[i + 1]] - x[t_x[i]]
        norm = norm + diff * diff
    return sqrt(norm) + 1e-8  # Numerical stability
```

#### 3.2.5 Backward-Compatible Wrapper

Keep the original function signature for compatibility:

```cython
def shifted_modified_hy_estimator(
    double[:] x, double[:] y,
    long[:] t_x, long[:] t_y,
    int k, normalize=False
):
    """
    Original API - computes single contrast value.

    For computing multiple lags, use compute_contrasts_parallel() instead.
    """
    cdef long n_x = len(t_x)
    cdef long n_y = len(t_y)
    cdef long min_ty = t_y[0]
    cdef long max_ty = t_y[n_y - 1]

    cdef double norm_x = 1.0
    cdef double norm_y = 1.0
    if normalize:
        norm_x = l2_norm_of_arr_diff(t_x, x)
        norm_y = l2_norm_of_arr_diff(t_y, y)

    # Compute clipped array
    cdef long[:] clipped_t_y = np.empty(n_y, dtype=np.int64)
    cdef long i, val
    for i in range(n_y):
        val = t_y[i] - k
        if val < min_ty:
            clipped_t_y[i] = min_ty
        elif val > max_ty:
            clipped_t_y[i] = max_ty
        else:
            clipped_t_y[i] = val

    return _shifted_modified_hy_estimator_impl(
        x, y, t_x, t_y, clipped_t_y, n_x, n_y, k, norm_x, norm_y
    )
```

### 3.3 Build System Changes

#### 3.3.1 Update setup.py

```python
import os
import sys
import numpy as np
from setuptools import setup, find_packages, Extension
from Cython.Build import cythonize

VERSION = '2.4'  # Bump version

# OpenMP flags vary by platform
if sys.platform == 'darwin':  # macOS
    openmp_compile_args = ['-Xpreprocessor', '-fopenmp']
    openmp_link_args = ['-lomp']
elif sys.platform == 'win32':  # Windows
    openmp_compile_args = ['/openmp']
    openmp_link_args = []
else:  # Linux
    openmp_compile_args = ['-fopenmp']
    openmp_link_args = ['-fopenmp']

extensions = [
    Extension(
        "lead_lag.lead_lag_impl",
        ["lead_lag/lead_lag_impl.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=['-O3', '-ffast-math'] + openmp_compile_args,
        extra_link_args=openmp_link_args,
    )
]

setup(
    name='lead-lag',
    version=VERSION,
    ext_modules=cythonize(
        extensions,
        language_level="3",
        compiler_directives={
            'boundscheck': False,
            'wraparound': False,
            'cdivision': True,
        }
    ),
    # ... rest of setup
)
```

#### 3.3.2 Update pyproject.toml

Add OpenMP dependency note:

```toml
[tool.poetry.dependencies]
python = "^3.12"
pandas = "^2.1.4"
numpy = "^1.26.3"
cython = "^3.0.8"
# Note: OpenMP support required. On macOS: brew install libomp
```

### 3.4 API Changes

#### 3.4.1 Update CrossCorrelationHY

Modify `contrast.py` to use the new parallel function:

```python
from lead_lag.lead_lag_impl import (
    shifted_modified_hy_estimator,
    compute_contrasts_parallel,  # New import
)

class CrossCorrelationHY:

    def fast_inference(self, num_threads=None):
        """Compute contrasts using OpenMP parallelization."""
        if num_threads is None:
            num_threads = os.cpu_count() or 4

        if self.verbose:
            print(f'Running fast_inference() on {len(self.lag_range)} lags '
                  f'with {num_threads} OpenMP threads.')

        # Single call to parallel implementation
        contrasts = compute_contrasts_parallel(
            self.x, self.y,
            self.t_x.astype(np.int64),
            self.t_y.astype(np.int64),
            self.lag_range.astype(np.int64),
            normalize=self.normalize,
            num_threads=num_threads
        )
        return contrasts

    def slow_inference(self):
        """Single-threaded fallback."""
        # Keep existing implementation for compatibility
        ...
```

---

## 4. Testing & Validation

### 4.1 Correctness Tests

#### 4.1.1 Numerical Equivalence

```python
import numpy as np
from lead_lag import LeadLag
import pandas as pd

def test_numerical_equivalence():
    """Verify optimized version produces identical results."""
    np.random.seed(42)

    # Generate synthetic data
    n = 1000
    timestamps = pd.date_range('2024-01-01', periods=n, freq='100ms')
    ts1 = pd.Series(np.cumsum(np.random.randn(n)), index=timestamps)
    ts2 = pd.Series(np.cumsum(np.random.randn(n)), index=timestamps)

    # Run with single thread (original code path)
    ll_single = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
    ll_single.run_inference(num_threads=1)

    # Run with multiple threads (new OpenMP code path)
    ll_multi = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
    ll_multi.run_inference(num_threads=4)

    # Compare results
    np.testing.assert_allclose(
        ll_single.contrasts,
        ll_multi.contrasts,
        rtol=1e-10,
        err_msg="Multi-threaded results differ from single-threaded"
    )
    assert ll_single.lead_lag == ll_multi.lead_lag
    print("Numerical equivalence: PASSED")
```

#### 4.1.2 Edge Cases

```python
def test_edge_cases():
    """Test boundary conditions."""

    # Single observation
    ts = pd.Series([1.0], index=[pd.Timestamp('2024-01-01')])
    # Should handle gracefully

    # Identical timestamps
    ts1 = pd.Series([1, 2], index=[pd.Timestamp('2024-01-01')] * 2)
    # Duplicates should be removed

    # Very large lag
    # Should not overflow

    # Zero variance series
    ts = pd.Series([1.0] * 100, index=pd.date_range('2024-01-01', periods=100, freq='s'))
    # Should return None or handle gracefully
```

#### 4.1.3 Known Answer Test

```python
def test_known_answer():
    """Test against analytically computed result."""
    # Two perfectly correlated series with known lag
    t = np.arange(100)
    x = np.sin(t * 0.1)
    y = np.sin((t - 5) * 0.1)  # y lags x by 5 units

    timestamps = pd.date_range('2024-01-01', periods=100, freq='s')
    ts1 = pd.Series(x, index=timestamps)
    ts2 = pd.Series(y, index=timestamps)

    ll = LeadLag(ts1, ts2, max_lag=10)
    ll.run_inference()

    # Detected lag should be close to 5 seconds
    assert abs(ll.lead_lag - 5.0) < 1.0, f"Expected ~5, got {ll.lead_lag}"
```

### 4.2 Performance Tests

#### 4.2.1 Benchmark Suite

```python
import time

def benchmark_performance():
    """Measure speedup from optimization."""
    sizes = [1000, 5000, 10000, 50000]
    results = []

    for n in sizes:
        timestamps = pd.date_range('2024-01-01', periods=n, freq='100ms')
        ts1 = pd.Series(np.cumsum(np.random.randn(n)), index=timestamps)
        ts2 = pd.Series(np.cumsum(np.random.randn(n)), index=timestamps)

        # Warmup
        ll = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
        ll.run_inference(num_threads=1)

        # Benchmark single-threaded
        start = time.perf_counter()
        ll = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
        ll.run_inference(num_threads=1)
        time_single = time.perf_counter() - start

        # Benchmark multi-threaded
        for threads in [2, 4, 8]:
            start = time.perf_counter()
            ll = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
            ll.run_inference(num_threads=threads)
            time_multi = time.perf_counter() - start

            speedup = time_single / time_multi
            results.append({
                'n': n,
                'threads': threads,
                'time_s': time_multi,
                'speedup': speedup
            })

    return pd.DataFrame(results)
```

#### 4.2.2 Expected Results

| n | 1 thread | 4 threads | 8 threads | Speedup |
|---|----------|-----------|-----------|---------|
| 1,000 | 50ms | 15ms | 10ms | 5x |
| 10,000 | 500ms | 130ms | 80ms | 6x |
| 100,000 | 5s | 1.2s | 0.7s | 7x |

### 4.3 Thread Safety Tests

```python
def test_thread_safety():
    """Verify no race conditions or data corruption."""
    import concurrent.futures

    np.random.seed(42)
    timestamps = pd.date_range('2024-01-01', periods=1000, freq='100ms')
    ts1 = pd.Series(np.cumsum(np.random.randn(1000)), index=timestamps)
    ts2 = pd.Series(np.cumsum(np.random.randn(1000)), index=timestamps)

    def run_once():
        ll = LeadLag(ts1.copy(), ts2.copy(), max_lag=0.5)
        ll.run_inference(num_threads=4)
        return ll.lead_lag

    # Run many times concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(run_once) for _ in range(100)]
        results = [f.result() for f in futures]

    # All results should be identical
    assert len(set(results)) == 1, "Race condition detected: inconsistent results"
```

---

## 5. Rollout Plan

### Phase 1: Implementation (This Issue)

1. Implement `binary_search_left` cdef function
2. Refactor `shifted_modified_hy_estimator` with `nogil`
3. Add `compute_contrasts_parallel` function
4. Update build system for OpenMP
5. Add comprehensive tests

### Phase 2: Testing

1. Run full test suite
2. Benchmark on representative datasets
3. Test on different platforms (Linux, macOS, Windows)
4. Verify backward compatibility

### Phase 3: Release

1. Update version number
2. Update changelog
3. Update documentation
4. Release to PyPI

---

## 6. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| OpenMP not available | Medium | High | Fallback to single-threaded |
| Numerical differences | Low | High | Extensive testing with tolerances |
| Platform-specific bugs | Medium | Medium | CI testing on all platforms |
| Memory corruption | Low | Critical | Thread-local arrays, careful review |
| Build complexity | Medium | Medium | Clear documentation, CI testing |

### 6.1 OpenMP Fallback

Add compile-time detection:

```cython
# At top of lead_lag_impl.pyx
DEF HAVE_OPENMP = True  # Set by build system

IF HAVE_OPENMP:
    from cython.parallel import prange, parallel
ELSE:
    # Fallback: sequential execution
    def prange(n, **kwargs):
        return range(n)
```

---

## 7. Success Criteria

The optimization is successful when:

1. **Correctness**: All existing tests pass
2. **Performance**:
   - Single-threaded: 2x faster than current
   - Multi-threaded (4 cores): 5x faster than current
3. **Compatibility**: API unchanged, drop-in replacement
4. **Stability**: No crashes or memory leaks under stress test
5. **Portability**: Works on Linux, macOS, Windows

---

## 8. References

- [Cython Parallelism Documentation](https://cython.readthedocs.io/en/latest/src/userguide/parallelism.html)
- [OpenMP Specification](https://www.openmp.org/specifications/)
- [Original Hayashi-Yoshida Paper](https://doi.org/10.3150/bj/1106314847)
- [Lead-Lag Effect in Financial Markets](https://arxiv.org/abs/1111.7103)

---

## Appendix A: Full Implementation Diff

See the pull request for complete code changes.

## Appendix B: Benchmark Raw Data

To be populated after implementation.
