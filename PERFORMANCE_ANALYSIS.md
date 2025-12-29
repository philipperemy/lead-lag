# Lead-Lag Performance Analysis: C Extension Evaluation

## Executive Summary

The lead-lag implementation currently uses **Cython** to compile the performance-critical code to C. While this provides significant speedup over pure Python, there are identifiable inefficiencies that a pure C extension could address. **Estimated potential speedup: 3-10x** depending on dataset size and parallelization strategy.

---

## Current Implementation Analysis

### Architecture Overview

```
User API (Python)
    └── LeadLag class (lead_lag.py)
            └── CrossCorrelationHY (contrast.py)
                    └── shifted_modified_hy_estimator (lead_lag_impl.pyx - Cython)
```

### Core Algorithm: `shifted_modified_hy_estimator`

**Location**: `lead_lag/lead_lag_impl.pyx:38-99`

**Complexity**: O(n log n) per lag value

**Current Optimizations**:
- `@cython.boundscheck(False)` - Disables array bounds checking
- `@cython.wraparound(False)` - Disables negative index handling
- `cdef inline overlap()` - Inlined C function for overlap detection
- Typed memoryviews (`double[:]`, `long[:]`) - Direct C-level array access
- External C math (`sqrt` from math.h)

---

## Identified Inefficiencies

### 1. Python Function Calls in Hot Loop

**Location**: `lead_lag_impl.pyx:67`

```cython
mid_point_origin = bisect_left(clipped_t_y_minus_k, ii0)  # O(log n)
```

**Issue**: `bisect_left` is a Python function. Each call involves:
- Python function call overhead (~100-200ns)
- GIL acquisition/release
- Python object creation for return value

**Impact**: For n=10,000 points, this adds ~1-2ms of pure overhead.

### 2. Python Iterator in Main Loop

**Location**: `lead_lag_impl.pyx:64`

```cython
for ii in zip(t_x, t_x[1:]):  # O(n)
    ii0, ii1 = ii[0], ii[1]
```

**Issues**:
- `zip()` creates Python iterator object
- `t_x[1:]` creates a slice (new memoryview or array)
- Each iteration creates a Python tuple `ii`
- Tuple unpacking adds overhead

**Impact**: ~50ns overhead per iteration × n iterations

### 3. Numpy Array Creation Inside Function

**Location**: `lead_lag_impl.pyx:62`

```cython
clipped_t_y_minus_k = np.clip(np.array(t_y) - k, int(np.min(t_y)), int(np.max(t_y)))
```

**Issues**:
- Creates new numpy array on every call
- `np.min()` and `np.max()` each iterate the array
- Multiple temporary arrays created

**Better approach**: Compute min/max once, use in-place operations or pre-allocated buffer.

### 4. Redundant Checks

**Location**: `lead_lag_impl.pyx:68`

```cython
if mid_point_origin is not None:
```

**Issue**: `bisect_left` never returns `None`. This Python identity check is redundant but adds overhead.

### 5. Repeated `len()` Calls

**Location**: `lead_lag_impl.pyx:77, 88`

```cython
if mid_point + 1 > <long>(len(t_y) - 1) or mid_point < 0:
```

**Issue**: `len(t_y)` is called inside while loops. Should be cached once.

### 6. Multiprocessing Overhead

**Location**: `contrast.py:30-34`

```python
def fast_inference(self, num_threads=int(os.cpu_count())):
    contrast = parallel_function(self.call, self.lag_range, num_threads=num_threads)
```

**Issues**:
- Uses Python `multiprocessing.Pool` with process-based parallelism
- Each task requires pickling/unpickling of arguments
- Inter-process communication (IPC) overhead
- No shared memory - each process copies the arrays

**Impact**: For 2001 lag values (max_lag=1000), spawn overhead + serialization can be 100ms+

---

## Performance Overhead Breakdown

For a typical dataset (n=10,000, max_lag=1000, 2001 contrast evaluations):

| Source | Per-Call Overhead | Total (2001 calls) |
|--------|------------------|-------------------|
| `bisect_left` Python call | ~150ns × n | ~3s |
| `zip()` tuple creation | ~50ns × n | ~1s |
| `np.array()` creation | ~10μs | ~20ms |
| `len()` in loops | ~20ns × iterations | ~200ms |
| Process spawn/IPC (8 cores) | ~5ms | ~1.3s |
| **Total Python overhead** | | **~5.5s** |

Actual computation time (floating-point ops): ~1-2s

**Conclusion**: Python overhead is 3-5x the actual computation time.

---

## C Extension Improvement Strategy

### Option A: Optimized Cython (Recommended First Step)

**Estimated effort**: 2-4 hours
**Expected speedup**: 2-4x

Changes:
1. Replace `bisect_left` with `cdef` binary search:
```cython
cdef long binary_search(long[:] arr, long target, long n) nogil:
    cdef long lo = 0, hi = n, mid
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
```

2. Replace `zip()` with explicit indexing:
```cython
cdef long i, n_x = len(t_x)
for i in range(n_x - 1):
    ii0 = t_x[i]
    ii1 = t_x[i + 1]
```

3. Use `prange` with OpenMP for parallelization:
```cython
from cython.parallel import prange

@cython.boundscheck(False)
@cython.wraparound(False)
def compute_all_contrasts(double[:] x, double[:] y,
                          long[:] t_x, long[:] t_y,
                          long[:] lag_range, int num_threads) nogil:
    cdef long i, n_lags = len(lag_range)
    cdef double[:] contrasts = np.empty(n_lags)

    for i in prange(n_lags, nogil=True, num_threads=num_threads):
        contrasts[i] = shifted_modified_hy_estimator_nogil(
            x, y, t_x, t_y, lag_range[i])

    return np.asarray(contrasts)
```

4. Pre-compute min/max values:
```cython
cdef long min_ty = t_y[0]
cdef long max_ty = t_y[len(t_y) - 1]
```

### Option B: Pure C Extension with CPython API

**Estimated effort**: 1-2 weeks
**Expected speedup**: 5-10x

Structure:
```
lead_lag/
├── _lead_lag_c/
│   ├── lead_lag_impl.c      # Core algorithm
│   ├── lead_lag_impl.h      # Header
│   ├── threading.c          # Thread pool
│   └── module.c             # CPython bindings
└── lead_lag_c.cpython-312-x86_64-linux-gnu.so
```

**Advantages**:
- Zero Python overhead in hot path
- True multi-threading with thread pool (no GIL)
- SIMD optimization potential (AVX2/AVX-512)
- Better cache utilization
- Can use OpenMP pragmas directly

**Disadvantages**:
- More complex build system
- Platform-specific compilation
- Harder to debug
- Memory management responsibility

### Option C: Rust Extension with PyO3

**Estimated effort**: 1 week
**Expected speedup**: 5-10x

**Advantages**:
- Memory safety guarantees
- Modern tooling (cargo, maturin)
- Rayon for easy parallelization
- Good error handling

**Example structure**:
```rust
use pyo3::prelude::*;
use rayon::prelude::*;

#[pyfunction]
fn compute_contrasts(
    x: Vec<f64>, y: Vec<f64>,
    t_x: Vec<i64>, t_y: Vec<i64>,
    lag_range: Vec<i64>,
) -> PyResult<Vec<f64>> {
    Ok(lag_range.par_iter()
        .map(|&k| shifted_modified_hy_estimator(&x, &y, &t_x, &t_y, k))
        .collect())
}
```

---

## Benchmarking Recommendation

Before implementing, benchmark the current bottlenecks:

```python
import cProfile
import pstats

ll = LeadLag(ts1, ts2, max_lag=1)
cProfile.run('ll.run_inference()', 'profile_stats')

stats = pstats.Stats('profile_stats')
stats.sort_stats('cumulative')
stats.print_stats(20)
```

Also measure per-call overhead:
```python
import timeit

# Measure single contrast computation
setup = '''
from lead_lag.lead_lag_impl import shifted_modified_hy_estimator
import numpy as np
x = np.random.randn(10000)
y = np.random.randn(10000)
t_x = np.sort(np.random.choice(10000, 1000, replace=False)).astype(np.int64)
t_y = np.sort(np.random.choice(10000, 1000, replace=False)).astype(np.int64)
'''

time = timeit.timeit(
    'shifted_modified_hy_estimator(x, y, t_x, t_y, 0, True)',
    setup=setup, number=1000)
print(f"Average call time: {time}ms")
```

---

## Implementation Recommendation

### Phase 1: Quick Wins (Optimized Cython)

1. Replace `bisect_left` with `cdef` binary search
2. Replace `zip()` with explicit loop indexing
3. Cache `len(t_y)` outside loops
4. Pre-allocate clipped array or compute inline

**Expected result**: 2-3x speedup with minimal code changes.

### Phase 2: Parallelization Fix

Replace `multiprocessing.Pool` with Cython `prange` + OpenMP:

```cython
# In setup.py or pyproject.toml
ext_modules = cythonize(
    "lead_lag/lead_lag_impl.pyx",
    compiler_directives={'language_level': "3"},
)
for ext in ext_modules:
    ext.extra_compile_args = ['-fopenmp']
    ext.extra_link_args = ['-fopenmp']
```

**Expected result**: Additional 2-4x speedup on multi-core systems.

### Phase 3: Pure C (If Needed)

Only if Phase 1-2 don't meet performance requirements, implement pure C extension. Consider Rust with PyO3 as a safer alternative.

---

## Conclusion

| Approach | Effort | Expected Speedup | Recommendation |
|----------|--------|-----------------|----------------|
| Optimized Cython | Low | 2-4x | **Start here** |
| Cython + OpenMP | Medium | 5-8x | **Phase 2** |
| Pure C Extension | High | 5-10x | If needed |
| Rust + PyO3 | Medium-High | 5-10x | Alternative to C |

The current implementation has **substantial room for improvement** (3-10x) primarily by:
1. Eliminating Python function calls in the hot loop
2. Replacing multiprocessing with true threading

**A pure C extension is likely overkill**. Optimized Cython with OpenMP can achieve most of the potential gains with significantly less effort and maintenance burden.
