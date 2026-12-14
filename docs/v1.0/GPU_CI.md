# GPU codegen in CI - v1.0

Workflow: `.github/workflows/gpu-codegen.yml` (run
[49392652252](https://github.com/bahira/xeno-lang/actions/runs/49392652252),
commit `2c56694`, conclusion **success**).

## What runs there

GitHub-hosted runners have no GPU, so CI verifies the **codegen and the
compilation**, not the execution:

1. `python tests/test_gpu_and_simd.py` - the 5 GPU codegen tests (parallel
   mapping assertions, WGSL structure, serial fallback, and the generated CUDA
   compiled as host C++ against a shim).
2. `python notebooks/t4_gpu_verify.py --emit-only` - compiles the same XL
   source three ways (C99 with `xlc`, CUDA with `xlc_gpu`, then `gcc` for the
   CPU reference object and the real **nvcc** for the driver + kernels,
   `-arch=sm_75`, the T4 architecture).
3. Uploads `gpu_verify.log` and `gpu_out/` (generated `out.cu`, `out_c.c`,
   `driver.cu`, `out_cpu.o`, `verify` executable).

`nvcc` comes from the official `nvidia/cuda:12.4.0-devel-ubuntu22.04` image run
by docker, because the first attempt with a CUDA toolkit action failed to
install `cuda-12-4` on the current Ubuntu runner (real log: `E: Unable to
locate package cuda-12-4`). The docker step keeps checkout and artifact upload
as normal host actions.

## Artifact contents (downloaded from the run)

| File | Size |
|---|---:|
| `gpu_verify.log` | 549 B |
| `gpu_out/out.cu` (generated CUDA kernels) | 2 873 B |
| `gpu_out/out_c.c` (generated C99 reference) | 3 693 B |
| `gpu_out/driver.cu` (host driver) | 3 843 B |
| `gpu_out/out_cpu.o` | 4 192 B |
| `gpu_out/verify` (linked ELF) | 1 014 328 B |

`gpu_verify.log`:

```
Ran 5 tests in 0.131s
OK
[emit] gpu_out
[gcc] CPU reference compiled: out_cpu.o
[nvcc] verify built
[run] skipped (--emit-only)
```

## Analysis

- nvcc accepts the emitted CUDA for `sm_75`: the three `__global__` kernels
  (grid-stride elementwise, shared-memory reduction) compile and link into
  `verify`.
- The GPU and CPU kernels come from the same XL source, so the binary is
  ready to run on a T4; no GPU exists on the runner, hence no execution and no
  timing in CI.
- The execution + parity + timing part is the Colab notebook
  `notebooks/t4_gpu_verify.ipynb`, whose output is meant to be pasted back.

## Not reached

- No GPU execution in CI (impossible on GitHub-hosted runners).
- The `verify` binary was built but never run in CI.
