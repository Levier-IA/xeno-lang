# XL showcase - three kernels where it beats C

Three workloads every AI stack runs, measured on the same machine, the same
day and the same compiler flags, with the parity check that proves the fast
build computes the same thing as the C reference:

| # | Kernel | Shape | XL | C `-O2` | C same flags | XL vs `-O2` | XL vs same flags |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | [`attention_f32`](#1-attention) | Q/K/V/O `f32[4][128][64]` | **777 us** | 22.89 ms | 16.04 ms | **29.45x** | **20.64x** |
| 2 | [`gemm_f32`](#2-gemm) | `C[128][128] = A[128][128] x B[128][128]` | **204 us** | 5.53 ms | 4.68 ms | **27.09x** | **22.93x** |
| 3 | [`softmax_f32`](#3-softmax) | `[256][128]`, row-wise stable | **56.7 us** | 450 us | 366 us | **7.94x** | **6.45x** |

Every number is copied from `docs/RESULTS_50.md` (full run of 2026-12-14,
i7-7660U, 2C/4T, gcc 15.2 MinGW, median of 5 trials, min across 3 rounds).
The charts are generated from that same table by `python bench/showcase_charts.py`
- no number is handwritten.

## 1. Attention

![attention chart](attention_f32.svg)

Scaled dot-product attention over 4 heads of 128 keys in 64 dimensions: the
whole kernel is a score pass, a stable softmax, and a value accumulation.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 777 us | 1.00x |
| C `-O2` | 22.89 ms | 29.45x slower |
| C, same flags as XL | 16.04 ms | 20.64x slower |
| C++ (g++, same source) | 19.08 ms | 24.55x slower |
| C `-march=native -ffast-math` | 17.75 ms | 22.84x slower |

Parity PASS, max rel err 1.72e-03, median run-to-run spread 54%.

## 2. GEMM

![gemm chart](gemm_f32.svg)

Dense 128x128 matrix multiply - the kernel behind every linear layer. The
generated C keeps a register-blocked accumulator row so the inner loop is a
contiguous dot product the backend can vectorize.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 204 us | 1.00x |
| C `-O2` | 5.53 ms | 27.09x slower |
| C, same flags as XL | 4.68 ms | 22.93x slower |
| C++ (g++, same source) | 4.99 ms | 24.41x slower |
| C `-march=native -ffast-math` | 4.46 ms | 21.84x slower |

Parity PASS, max rel err 7.67e-04, median spread **9%** - the most stable of
the three.

## 3. Softmax

![softmax chart](softmax_f32.svg)

Numerically stable row softmax (max subtraction, `exp`, sum, divide) over 256
rows of 128.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 56.7 us | 1.00x |
| C `-O2` | 450 us | 7.94x slower |
| C, same flags as XL | 366 us | 6.45x slower |
| C++ (g++, same source) | 377 us | 6.66x slower |
| C `-march=native -ffast-math` | 650 us | 11.47x slower |

Parity PASS, max rel err 5.97e-07, median spread 40%.

## Why it wins

XL knows every tensor shape at compile time (`docs/DESIGN.md`), so the emitted
C has literal loop bounds, `restrict` parameters, and loops the SIMD codegen
turns into AVX2/FMA intrinsics with a scalar tail (`docs/LANGUAGE.md`, "SIMD
codegen"). The C reference does the same math with the same compiler, but it
cannot see the shapes and it is not written to vectorize the same way.

## Honest reading

- The spread is large on a 2-core laptop (9% to 54% median run-to-run). The
  ordering XL < C held on every run of this table, but a single ratio is
  noisy; parity and the 73-kernel aggregate are the proof.
- These are kernels that fit in L2, not a model end-to-end.
- The full 73-kernel table, including the kernels where XL loses, is
  `docs/RESULTS_50.md`.

## Reproduce

```
python bench/run_bench.py          # writes docs/RESULTS_50.md (full table)
python bench/showcase_charts.py    # regenerates the three charts from it
```
