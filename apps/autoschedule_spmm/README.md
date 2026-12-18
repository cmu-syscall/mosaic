# Picking an SpMM binding by heuristic

`taco-autoschedule_spmm` lists every way to bind SpMM, `A(i,k) = B(i,j) * C(j,k)` with B in
CSR, to MKL and cuSPARSE, then ranks the list with two heuristics written as lambdas. It uses
the API in `taco/index_notation/autoschedule.h`:

```cpp
std::vector<BindingCandidate> candidates = enumerateBindings(
    A.getAssignment(),
    {new SparseMklMM(), new SparseMklMMFull(), new CudaSpMM(), new CudaSpMMFull()});
BindingCandidate best = pickBinding(candidates, [&](const BindingCandidate& c) {
  return predictMs(c, features, machine);   // any lambda; lower is better
});
A.compile(best.stmt);
```

For SpMM the five candidates are: unbound (TACO), MKL into a temporary, cuSPARSE into a
temporary, MKL in place (`fullStmt`) and cuSPARSE in place.

```
taco-autoschedule_spmm <B.mtx | uniform:N:density> [K=128]
TIME_PICK=1 taco-autoschedule_spmm cant.mtx     # also time the pick (source its library's env)
```

## Heuristics

Scored against the 27 points of the wider sweep in the SpMM schedule log (density, N, K and 10
SuiteSparse matrices; warm, 24 threads, mocha). The candidates are unbound TACO (best of its
three CPU schedules), MKL in place, and cuSPARSE in place with host-device transfers. "Best"
means the fastest of the three end to end.

| Heuristic | Picks the best | Geomean vs best | Worst |
| --- | --- | --- | --- |
| Always TACO (no binding) | 1 / 27 | 1.35× | 3.00× (K = 16) |
| Always cuSPARSE | 2 / 27 | 4.33× | 36× (0.1% density) |
| `structuralBindingScore`: host over GPU, in place over temporary, bound over unbound | 24 / 27 | 1.048× | 2.35× (N = 32000) |
| Cost model in this app | 26 / 27 | 1.001× | 1.03× (cop20k_A) |

What each one rests on:

1. **In place over a temporary.** A temporary adds a malloc, a zero-fill and a copy of A. At
   n = 2000 MKL takes 0.064 ms in place and 0.144 to 0.255 ms through a temporary, slower than
   unbound TACO (0.057 ms). cuSPARSE: 0.29 against 0.40 ms warm.
2. **Bound over unbound on the CPU.** MKL beats TACO's best schedule at 24 of 27 points, by
   1.25 to 1.45× (3× at K = 16, 1.06× at K = 512). TACO is ahead only at N = 16000 and 32000,
   where the GPU wins anyway, and by 2.5% on cop20k_A.
3. **GPU only when the copies cost less than the CPU call.** A cuSPARSE call is predicted
   well by its copies alone: 0.15 ms + (B + C + A bytes) / 15 GB/s is within 0.87 to 1.39× of
   the measured time at all 27 points. So the GPU wins only when the CPU moves the same bytes
   slower than PCIe does. MKL reaches about 38 GB/s or more on every SuiteSparse matrix, so it
   never loses there.
4. **C locality decides when the CPU is that slow.** The feature is the C data one block of
   64 rows of B touches: distinct columns of B per block × K × 4 bytes. Up to N = 8000 it is
   at most 1.9 MB and MKL runs at 600 to 800 GFLOP/s. At N = 16000 it is 3.9 MB, past the 3 MB
   L2, and MKL drops to 190 GFLOP/s. That is the only regime where cuSPARSE wins end to end.
   The cost model uses 700 GFLOP/s below L2 and 170 above, plus a 38 GB/s DRAM floor once C is
   larger than L3, and TACO at 1.3× MKL.

All features come from one pass over B's nonzeros (n, nnz, K, the C-block size). The
constants are mocha's and were fitted to the same 27 points they are scored on, so 26 / 27
is in-sample.

If operands could stay on the GPU between calls (Mosaic can't express that yet), the choice
is mostly by size: cuSPARSE if 2·nnz·K ≥ 20 MFLOP, else MKL, is best at 26 of 27 points
(kernel times only) and at most 1.05× off.

## Timed picks (mocha, `TIME_PICK=1`, warm median of 10)

| Input | Pick | Time | Schedule log, same option |
| --- | --- | --- | --- |
| uniform 4000, 1% | MKL in place | 0.053 ms | 0.057 ms |
| uniform 16000, 1% | cuSPARSE in place | 2.21 ms | 2.29 ms (MKL 3.39) |
| uniform 32000, 1% | cuSPARSE in place | 7.60 ms | 7.76 ms (MKL 18.2) |
| cant | MKL in place | 1.13 ms | 1.14 ms |
| webbase-1M | MKL in place | 24.0 ms | 38.1 ms |

The webbase-1M run was faster than the log's 38.1 ms; I haven't looked into why. The picks are
the same either way.
