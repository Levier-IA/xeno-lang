# GPU codegen - v1.0

`xlc_gpu.py` emits WGSL and CUDA for `@export` kernels. Before this pass both
backends emitted **one-thread** kernels (`if (_gid.x > 0u) { return; }`,
`if (blockIdx.x != 0 || threadIdx.x != 0) return;`): correct output, no GPU
parallelism.

## What changed

| Area | Before | After |
|---|---|---|
| Loop mapping | one thread does everything | each top-level loop is classified: elementwise -> grid-stride over the whole launch; reduction -> per-thread partials + shared/workgroup tree reduction + broadcast |
| Soundness | n/a | a kernel is parallelized only if every top-level loop is provably independent and nothing outside the loops writes memory; otherwise the old single-thread form stays, with a comment naming the reason (no silent race) |
| WGSL module | every kernel re-declared `x`/`out` at module scope (duplicate symbols) | bindings suffixed per kernel (`x_0`, `x_1`, ...) and references rewritten |
| WGSL reduction | none | `var<workgroup>` scratch + `workgroupBarrier()` tree |
| CUDA reduction | none | `__shared__` scratch + `__syncthreads()` tree |
| CUDA device math | emitted `xl_silu_fast`, `xl_clamp`, ... with no device definitions | device-side definitions emitted (`XL_GPU_FAST_MATH` guard) |

The independence proof (conservative): every write inside the loop is indexed
by the loop variable; an array written in the loop may only be read at the same
index expression; calls must be to builtins or to user functions that do not
write their parameters; `return` inside the loop rejects it. Reduction
accumulators are only `+`, `*`, `max`, `min` (not `-`/`/`: not associative).

## Verified

`python tests/test_gpu_and_simd.py` -> `Ran 5 tests ... OK`:

- WGSL: no one-thread guard, grid-stride `i = i + 64u * _nwg.x`,
  `var<workgroup> _xl_red0`, `workgroupBarrier()`, tree `max(...)`,
  non-colliding `x_0`/`x_1` bindings.
- CUDA: no one-thread guard, `blockIdx.x * blockDim.x + threadIdx.x`,
  `__shared__ float _red0[1024]`, `__syncthreads()`, `fmaxf` tree.
- Serial fallback: a kernel whose loop updates `n[0]` keeps the guard with a
  `// single-thread fallback: ...` comment.
- **CUDA syntax**: the generated `.cu` compiles with `g++ -fsyntax-only`
  against a CUDA-builtin shim (real compile of the emitted text, on CPU).

## Not verified / remaining

- **No GPU executed anything on the dev machine**: no CUDA toolkit or GPU
  there. The CUDA output is compiled by the real nvcc in CI
  (`docs/v1.0/GPU_CI.md`), and it was executed on a Tesla T4 with the Colab
  notebook (`docs/v1.0/T4_GPU_RUN.md`: 3/3 parity PASS, 118-122x GPU/CPU on
  the 65536-element elementwise kernel).
- No cross-block reduction: reduction kernels must launch with one block
  (CUDA) / one workgroup (WGSL), stated in the generated comment.
- No shared-memory tiling, vectorized loads, or coalescing analysis: the
  mapping is "every thread does its share of a flat range".
- WGSL is checked textually only (no `naga`/`tint` validator here).
- The INT8 pack store (`int8_pack`) remains the known scalar miss of M11.
