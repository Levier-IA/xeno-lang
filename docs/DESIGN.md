# XL design and material integration

## 1. Thesis

AI code is a small set of shape-parametric array kernels repeated at scale.
XL makes the shape a compile-time fact and the kernel a language primitive:

1. **Static shapes.** `f32[256][128]` is checked at compile time; indexing is
   lowered to `base[i*128 + j]` with no bounds check in the hot loop.
2. **Flat, explicit memory.** Arrays are row-major, parameters are
   `T *restrict`, locals are fixed-size and zero-initialized. No hidden
   allocation in a kernel.
3. **AI vocabulary.** Activations, normalizations, attention, quantization,
   sampling and XENO/SuperSpear primitives have one canonical meaning, so the
   backend - not every user - decides how they are implemented.
4. **Backend freedom.** v1.0 emits portable C99; the same AST can later target
   AVX2 intrinsics, a WASM backend, or a GPU backend, as SuperSpear already
   does for its discovered formulas.

## 2. Compiler pipeline (`xlc.py`)

```
source .xl
  -> lexer            (tokens, comments, hex/float literals)
  -> recursive-descent parser
  -> shape checker    (constants folded, array dims resolved, call shapes unified)
  -> C99 codegen      (monolithic module, forward declarations, flat indexing)
  -> module.c + manifest.json (@export ABI)
```

The manifest is the contract with the benchmark driver: it lists every
exported function with each argument's base type, dimensions, flat length and
array-ness, plus the return type. The driver is generated from it, so the XL
and C sides cannot drift silently.

## 3. Numeric contract

- XL's benchmark build is fast-math (`-ffast-math`), matching what production
  inference kernels actually compile with. The C reference is strict scalar
  C. Parity is therefore verified numerically before timing, with a declared
  per-kernel tolerance (1e-5 to 1e-3 relative).
- Integer kernels are required to match bit-exactly.
- `exp`, `log`, `tanh`, ... are libm; XL does not silently swap in an
  approximation. Approximations (`xl_exp_fast`) are opt-in runtime functions.

## 4. What was mined, and where it went

Four audits were produced in parallel and are kept verbatim in
`docs/materials/`.

| Source | What was extracted | Where it is used in XL |
|---|---|---|
| **37 papers** (`papers/`, `docs/research/`) | Histogram softmax, Sinkhorn-Knopp, Pareto exp, XPv4 dual bounds, exact BF16 dot, KV rank, thermodynamic monitor | `histogram_softmax_f32`, `sinkhorn_4x4_f32`, `pareto_exp_f32`, `xpv4_topk_f32` benchmark kernels; `xl_exp_fast`; design notes for future XPv4 builtins |
| **SuperSpear** (`../superspear`, `SPEAR-FAST-SLOTS.md`) | Discovered fast formulas, dual precise/fast operating points, parity-audit method, MISRA/C/WASM codegen | Runtime primitives (`mish`, `swiglu`, `normcdf`, `huber`, `smoothstep`, `smootherstep`, `lorentz`); the dual-implementation benchmark protocol |
| **XENO-2765** (`core/`, `benchmarks/`, `xenocc/`) | Kernel corpus, XENO-CC lowering/codegen pattern, BF16 lane format, ledger-driven codegen | `xeno_bf16_pack_unpack_f32`, `int8_*`, `softmax_*`, `layernorm_*` benchmark kernels; compiler design (manifest, shape specialization); runtime naming |
| **bahira repos** (`../xeno-repos`, `../bahira`) | 155 remote repos enumerated (69 cloned), grouped by capability | Reference-only for v1.0; the XPv4/exact-numerics/KV repos are the roadmap for v0.2 builtins |

The audits list exact file paths, what was actually read, and what was
skipped. Nothing in this repo's source was modified to build XL.

## 5. Benchmark protocol

- 50 kernels across elementwise, normalization, softmax, reduction,
  GEMV/GEMM, attention, quantization, sampling, loss, optimizer, tensor
  plumbing, and five XENO-specific kernels.
- Fixed sizes fit in L2 (64 KB - 768 KB working sets), deterministic
  `splitmix64` inputs, all outputs compared against the C reference.
- Median of N timed runs after warmups, with per-call batching so the timer
  resolution is negligible.
- Three builds from one generated driver: C `-O2` (primary baseline),
  C native (control), XL (`-O3 -mavx2 -mfma -ffast-math`).

## 6. Roadmap

- v0.2: XPv4 retrieval and XENO BF16 codec as true runtime intrinsics, shape
  generics, AVX2 intrinsic backend, per-kernel `@approx(tol)` attribute.
- v0.3: autodiff (`grad` of a restricted pure subset), KV-cache types with
  rank policies, exact-numerics types (Kulisch, Welford).
- Later: WASM/GPU backends, package/module system, dynamic shapes.
