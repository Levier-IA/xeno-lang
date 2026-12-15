# XL showcase - three kernels where it beats C

Three workloads every AI stack runs, measured on the same machine, the same
day and the same compiler flags, with the parity check that proves the fast
build computes the same thing as the C reference:

| # | Kernel | Shape | XL | C `-O2` | C same flags | XL vs `-O2` | XL vs same flags |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | [`attention_f32`](#1-attention) | Q/K/V/O `f32[4][128][64]` | **270.7 us** | 4.78 ms | 3.72 ms | **17.67x** | **13.74x** |
| 2 | [`gemm_f32`](#2-gemm) | `C[128][128] = A[128][128] x B[128][128]` | **90.8 us** | 1.74 ms | 1.74 ms | **19.15x** | **19.16x** |
| 3 | [`softmax_f32`](#3-softmax) | `[256][128]`, row-wise stable | **20.4 us** | 138.5 us | 18.1 us | **6.77x** | **0.88x** |

Every number is copied from `docs/RESULTS_50.md` (full run of 2026-12-15 on a
GitHub Actions runner: x86_64 Linux, 4 vCPUs, gcc 15.2.0, median of 15 trials,
min across 3 rounds). The charts are generated from that same table by
`python bench/showcase_charts.py` - no number is handwritten.

## 1. Attention

![attention chart](attention_f32.svg)

Scaled dot-product attention over 4 heads of 128 keys in 64 dimensions: the
whole kernel is a score pass, a stable softmax, and a value accumulation.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 270.7 us | 1.00x |
| C `-O2` | 4.78 ms | 17.67x slower |
| C, same flags as XL | 3.72 ms | 13.74x slower |
| C++ (g++, same source) | 3.72 ms | 13.75x slower |
| C `-march=native -ffast-math` | 4.80 ms | 17.72x slower |

Parity PASS, max rel err 1.72e-03, median run-to-run spread 1%.

## 2. GEMM

![gemm chart](gemm_f32.svg)

Dense 128x128 matrix multiply - the kernel behind every linear layer. The
generated C keeps a register-blocked accumulator row so the inner loop is a
contiguous dot product the backend can vectorize.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 90.8 us | 1.00x |
| C `-O2` | 1.74 ms | 19.15x slower |
| C, same flags as XL | 1.74 ms | 19.16x slower |
| C++ (g++, same source) | 1.74 ms | 19.16x slower |
| C `-march=native -ffast-math` | 1.66 ms | 18.32x slower |

Parity PASS, max rel err 7.67e-04, median spread 0%.

## 3. Softmax

![softmax chart](softmax_f32.svg)

Numerically stable row softmax (max subtraction, `exp`, sum, divide) over 256
rows of 128.

| Build | Time | Relative to XL |
|---|---:|---:|
| XL | 20.4 us | 1.00x |
| C `-O2` | 138.5 us | 6.77x slower |
| C, same flags as XL | 18.1 us | **0.88x - XL is slower here** |
| C++ (g++, same source) | 18.1 us | **0.89x - XL is slower here** |
| C `-march=native -ffast-math` | 157.1 us | 7.68x slower |

Parity PASS, max rel err 5.97e-07, median spread 0%.

## Why it wins

XL knows every tensor shape at compile time (`docs/DESIGN.md`), so the emitted
C has literal loop bounds, `restrict` parameters, and loops the SIMD codegen
turns into AVX2/FMA intrinsics with a scalar tail (`docs/LANGUAGE.md`, "SIMD
codegen"). The C reference does the same math with the same compiler, but it
cannot see the shapes and it is not written to vectorize the same way.

## Honest reading

- The run comes from a GitHub Actions runner (0-1% median spread for these
  three), so the ratios are clean for that machine but still machine-dependent:
  on this runner softmax at equal flags is a loss (0.88x), and that is shown
  rather than hidden. The ordering XL < C `-O2` holds for all three.
- These are kernels that fit in L2, not a model end-to-end.
- The full 77-kernel table, including the kernels where XL loses, is
  `docs/RESULTS_50.md`.

## Reproduce

```
python bench/run_bench.py          # writes docs/RESULTS_50.md (full table)
python bench/showcase_charts.py    # regenerates the three charts from it
```
