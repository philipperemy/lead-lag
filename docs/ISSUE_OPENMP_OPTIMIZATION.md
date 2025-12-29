# GitHub Issue: Optimize core algorithm with Cython nogil + OpenMP parallelization

> **Copy the content below into a new GitHub issue**

---

## Title

```
Optimize core algorithm with Cython nogil + OpenMP parallelization
```

## Labels

`enhancement` `performance` `cython`

---

## Body

### Summary

Replace Python function calls in the hot loop with pure C implementations and replace the multiprocessing-based parallelization with OpenMP thread parallelization. This targets a **5-8x performance improvement** for typical workloads.

### Background

The lead-lag library estimates time delays between non-synchronous financial time series. The core `shifted_modified_hy_estimator` function is already implemented in Cython, but profiling reveals that **Python overhead is ~3x the actual computation time** due to:

1. **Python `bisect_left` in hot loop** - Called n times per contrast, ~100-200ns overhead each
2. **Python `zip()` iterator** - Creates tuple objects each iteration
3. **`multiprocessing.Pool` parallelization** - Process spawn + pickle/unpickle overhead

### Proposed Changes

#### 1. Replace Python `bisect_left` with `cdef` C function

```cython
cdef inline long binary_search_left(long[:] arr, long n, long target) nogil:
    cdef long lo = 0, hi = n, mid
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

#### 2. Refactor core function with `nogil`

Convert `shifted_modified_hy_estimator` to a `cdef` function that can run without the GIL, enabling true multi-threading.

#### 3. Replace multiprocessing with OpenMP `prange`

```cython
from cython.parallel import prange

with nogil, parallel(num_threads=num_threads):
    for i in prange(n_lags, schedule='dynamic'):
        contrasts[i] = _compute_single_contrast(...)
```

#### 4. Update build system

Add OpenMP compiler flags:
```python
extra_compile_args = ['-O3', '-fopenmp']
extra_link_args = ['-fopenmp']
```

### Expected Performance Improvement

| Dataset Size | Current | Target | Speedup |
|-------------|---------|--------|---------|
| n=1,000 | ~50ms | ~10ms | 5x |
| n=10,000 | ~500ms | ~80ms | 6x |
| n=100,000 | ~5s | ~0.7s | 7x |

### Implementation Guide

Full technical specification with code examples, testing strategy, and rollout plan:

**[docs/CYTHON_OPENMP_OPTIMIZATION.md](docs/CYTHON_OPENMP_OPTIMIZATION.md)**

This document covers:
- Detailed analysis of current inefficiencies with line-by-line breakdown
- Complete implementation code with explanations
- Build system changes for cross-platform OpenMP support
- Comprehensive testing strategy (correctness, performance, thread safety)
- Rollout phases and risk mitigations

### Acceptance Criteria

- [ ] All existing tests pass
- [ ] Single-threaded performance: **≥2x faster** than current
- [ ] Multi-threaded (4 cores): **≥5x faster** than current
- [ ] API remains unchanged (drop-in replacement)
- [ ] No memory leaks or crashes under stress test
- [ ] Works on Linux, macOS, and Windows
- [ ] Benchmark results documented

### Tasks

- [ ] Implement `binary_search_left` cdef function
- [ ] Refactor `_shifted_modified_hy_estimator_impl` with nogil
- [ ] Implement `compute_contrasts_parallel` with prange
- [ ] Update `l2_norm_of_arr_diff` to be nogil-compatible
- [ ] Add backward-compatible wrapper for existing API
- [ ] Update setup.py with OpenMP flags (cross-platform)
- [ ] Add OpenMP fallback for systems without it
- [ ] Update `CrossCorrelationHY.fast_inference()` to use new function
- [ ] Write numerical equivalence tests
- [ ] Write performance benchmark tests
- [ ] Write thread safety tests
- [ ] Test on Linux, macOS, Windows
- [ ] Update documentation

### Why Not Pure C Extension?

A pure C extension was evaluated but rejected because:

| Aspect | Cython + OpenMP | Pure C |
|--------|----------------|--------|
| Lines of code | ~100 changes | ~700 new |
| New files | 0 | 4-5 |
| NumPy integration | Automatic | Manual PyArray API |
| Threading | `prange` (1 line) | pthread boilerplate |
| Memory safety | Managed | Manual |
| Expected speedup | 5-8x | 5-10x |

The marginal 10-20% additional speedup from pure C does not justify the 10x increase in code complexity and maintenance burden.

---

## Related Files

- `lead_lag/lead_lag_impl.pyx` - Core algorithm (to be modified)
- `lead_lag/contrast.py` - Parallelization wrapper (to be modified)
- `setup.py` - Build configuration (to be modified)
- `docs/CYTHON_OPENMP_OPTIMIZATION.md` - Full implementation guide
- `PERFORMANCE_ANALYSIS.md` - Initial performance analysis
