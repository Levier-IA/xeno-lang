# XL showcase - three kernels where it beats C

Three workloads every AI stack runs, measured on the same machine, the same
day and the same compiler flags, with the parity check that proves the fast
build computes the same thing as the C reference:

| # | Kernel | Shape | XL | C `-O2` | C same flags | XL vs `-O2` | XL vs same flags |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | [`attention_f32`](#1-attention) | Q/K/V/O `f32[4][128][64]` | **725.2 us** | 17.17 ms | 13.56 ms | **23.67x** | **18.69x** |
| 2 | [`gemm_f32`](#2-gemm) | `C[128][128] = A[128][128] x B[128][128]` | **180.4 us** | 4.42 ms | 4.36 ms | **24.49x** | **24.17x** |
| 3 | [`softmax_f32`](#3-softmax) | `[256][128]`, row-wise stable | **54.1 us** | 451.6 us | 371.4 us | **8.34x** | **6.86x** |

Every number is copied from `docs/RESULTS_50.md` (full run of 2026-12-15,
i7-7660U, 2C/4T, gcc 15.2 MinGW, median of 15 trials, min across 3 rounds).
The charts are generated from that same table by `python bench/showcase_charts.py`
- no number is handwritten.

## 1. Attention

![attention chart](attention_f32.svg)

Scaled dot-product attention over 4 heads of 128 keys in 64 dimensions: the
whole kernel is a score pass, a stable softmax, and a value accumulation.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 725.2 us | 1.00x |
| C `-O2` | 17.17 ms | 23.67x slower |
| C, same flags as XL | 13.56 ms | 18.69x slower |
| C++ (g++, same source) | 13.72 ms | 18.92x slower |
| C `-march=native -ffast-math` | 23.40 ms | 32.27x slower |

Parity PASS, max rel err 1.72e-03, median run-to-run spread 3%.

## 2. GEMM

![gemm chart](gemm_f32.svg)

Dense 128x128 matrix multiply - the kernel behind every linear layer. The
generated C keeps a register-blocked accumulator row so the inner loop is a
contiguous dot product the backend can vectorize.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 180.4 us | 1.00x |
| C `-O2` | 4.42 ms | 24.49x slower |
| C, same flags as XL | 4.36 ms | 24.17x slower |
| C++ (g++, same source) | 4.12 ms | 22.85x slower |
| C `-march=native -ffast-math` | 5.70 ms | 31.58x slower |

Parity PASS, max rel err 7.67e-04, median spread **8%** - the largest of
the three.

## 3. Softmax

![softmax chart](softmax_f32.svg)

Numerically stable row softmax (max subtraction, `exp`, sum, divide) over 256
rows of 128.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 54.1 us | 1.00x |
| C `-O2` | 451.6 us | 8.34x slower |
| C, same flags as XL | 371.4 us | 6.86x slower |
| C++ (g++, same source) | 390.3 us | 7.21x slower |
| C `-march=native -ffast-math` | 611.8 us | 11.30x slower |

Parity PASS, max rel err 5.97e-07, median spread 5%.

## Why it wins

XL knows every tensor shape at compile time (`docs/DESIGN.md`), so the emitted
C has literal loop bounds, `restrict` parameters, and loops the SIMD codegen
turns into AVX2/FMA intrinsics with a scalar tail (`docs/LANGUAGE.md`, "SIMD
codegen"). The C reference does the same math with the same compiler, but it
cannot see the shapes and it is not written to vectorize the same way.

## Honest reading

- The spread is real on a 2-core laptop (3% to 8% median run-to-run for
  these three, 7% overall). The ordering XL < C held on every run of this
  table, but a single ratio is noisy; parity and the 77-kernel aggregate are
  the proof.
- These are kernels that fit in L2, not a model end-to-end.
- The full 77-kernel table, including the kernels where XL loses, is
  `docs/RESULTS_50.md`.

## Reproduce

```
python bench/run_bench.py          # writes docs/RESULTS_50.md (full table)
python bench/showcase_charts.py    # regenerates the three charts from it
```
