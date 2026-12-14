# XL GPU verify on a real T4 - 2026-12-14

The Colab notebook `notebooks/t4_gpu_verify.ipynb` was run on a Tesla T4 by the
repo owner; the output below is the pasted result (cells 1, 3, 4 and 5 of the
executed copy). It is the first GPU execution of the code in this repo.

## Environment (from the notebook output)

- Tesla T4, sm_75, 40 SMs, 14.6 GB VRAM, driver 580.82.07, CUDA 13.0.
- nvcc 13.0 (`cuda_13.0.r13.0/compiler.36424714_0`), `-arch=sm_75` as set by
  `notebooks/t4_gpu_verify.py`.
- Repo cloned at run time (`git clone --depth 1`), 5 codegen tests OK on the
  Colab machine first.

## Raw output

```
[emit] /content/gpu_verify
[gcc] CPU reference compiled: out_cpu.o
[nvcc] verify built
=== XL GPU verify ===
[device] Tesla T4 sm_75, 40 SMs, 14.6 GB
[parity] pack_and_scale PASS (64/64 int8 equal)
[parity] vec_silu       PASS max|gpu-cpu| = 2.384e-07
[parity] vec_silu_big   PASS max|gpu-cpu| = 4.768e-07
[time]   vec_silu_big N=65536: GPU 0.0086 ms/iter, CPU 1.0131 ms/iter, GPU/CPU = 118.02x
[done] all parity checks passed
```

The final paste-back cell re-ran the binary:

```
[parity] pack_and_scale PASS (64/64 int8 equal)
[parity] vec_silu       PASS max|gpu-cpu| = 2.384e-07
[parity] vec_silu_big   PASS max|gpu-cpu| = 4.768e-07
[time]   vec_silu_big N=65536: GPU 0.0085 ms/iter, CPU 1.0448 ms/iter, GPU/CPU = 122.32x
```

## What each line proves

| Line | Meaning |
|---|---|
| `pack_and_scale PASS (64/64 int8 equal)` | the shared-memory max reduction over 256 threads + the broadcast back to every thread produce **exactly** the CPU kernel's int8 output (max is exact regardless of reduction order) |
| `vec_silu PASS 2.384e-07` | elementwise grid-stride (2 blocks x 64 threads over 128 elements) matches the CPU kernel to 1 ulp |
| `vec_silu_big PASS 4.768e-07` | 16 blocks x 256 threads over 65536 elements, grid-stride, matches to a few ulp (GPU `expf` vs host libm) |
| `GPU/CPU = 118x / 122x` | the same XL source: CUDA on the T4 vs C99 on the Colab CPU, 2000 event-timed iterations vs 20 CPU iterations of `vec_silu_big` |

The parity differences are explained by the different math libraries (device
`expf` vs host `expf`), not by the parallel mapping: the reduction kernel, which
is order-sensitive in principle, is bit-exact.

## Caveats

- One machine, one run: the two timings (118x, 122x) are point estimates, the
  CPU side is a Colab vCPU core and the GPU side includes launch overhead.
- `N = 65536` fits in L2 and the kernel is pure streaming: this measures the
  mapping, not a model.
- The T4 output was pasted by the user; it was not re-executed by the assistant
  (no GPU here). The notebook that produced it is in `notebooks/`.
