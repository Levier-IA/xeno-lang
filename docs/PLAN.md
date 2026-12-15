# XL / Xeno-AI Language — master plan

Goal: a small, AI-native compiled language whose code generator and runtime are
shape-specialized, and a reproducible 77-kernel benchmark against C (the report
keeps its historical `RESULTS_50.md` name).

Status legend: [ ] todo, [~] in progress, [x] done, [!] blocked/negative result.

## 1. Deliverables

| # | Deliverable | Path | Status |
|---|---|---|---|
| D1 | Material audit (papers, SuperSpear, XENO repo, bahira repos) | `docs/materials/` | [x] |
| D2 | Language spec v0.1 | `docs/LANGUAGE.md` | [x] |
| D3 | Compiler `xlc` (lexer, parser, shape checker, C99 codegen) | `xlc.py` | [x] |
| D4 | Runtime header (math, bit ops, RNG, XENO/SPEAR primitives) | `runtime/xl_runtime.h` | [x] |
| D5 | 77-kernel benchmark suite in XL + C reference | `bench/kernels.xl`, `bench/cref.c` | [x] |
| D6 | Benchmark runner + generated drivers | `bench/run_bench.py` | [x] |
| D7 | Results report (honest wins/losses) | `docs/RESULTS_50.md` | [x] |
| D8 | Tests (compiler + runtime + parity) | `tests/` | [x] |

## 2. Language thesis

AI code is dominated by a small set of shape-parametric array kernels. A language
that knows tensor shapes at compile time can:

1. check shapes statically (no runtime bounds checks in the hot loop);
2. specialize loops per concrete shape (unrolling, alignment, `restrict`);
3. expose AI primitives (softmax, RMSNorm, attention, quantization, sampling)
   as first-class builtins with one canonical semantic;
4. let the backend pick the fastest implementation (scalar, AVX2, or an
   XENO/SuperSpear kernel) without changing user code.

XL v0.1 is deliberately small: static shapes, no heap, no structs, no strings.
Arrays are flat, row-major, zero-initialized locals, `restrict` parameters.

## 3. Benchmark protocol (must stay honest)

Three builds of the same generated driver:

| Build | Flags | Purpose |
|---|---|---|
| `c_base` | `gcc -O2 -std=c99` | the "C" the language claims to beat |
| `c_native` | `gcc -O3 -march=native -ffast-math` | strongest C control |
| `xl` | `gcc -O3 -mavx2 -mfma -ffast-math -fopenmp-simd` | XL codegen contract |

Rules:
- Every kernel is verified for numerical parity against the C reference before
  timing; max abs/rel error is reported per kernel.
- Median of 15 trials, warmup, deterministic inputs, fixed sizes that fit in L2.
- A kernel is a "win" only if `xl` median < `c_base` median. We report both
  comparisons; we never claim a win over `c_native` unless measured.
- Target: beat `c_base` on all 77. Current run: 74/77, the three losses
  (`fp8_dequant_f32` 0.98x, `top_k16_f32` 0.87x, `sparse_loco_f32` 0.98x) are
  reported in `docs/RESULTS_50.md`. Hard gate: no regression without an
  explanation there.
- Hardware is recorded with every number (i7-7660U, 2C/4T, AVX2+FMA).

## 4. Phases

- P0 Discovery: mine the 37 papers, SuperSpear, XENO-2765 and the bahira repo
  clones. Output: `docs/materials/*.md`. [x]
- P1 Spec: grammar, types, semantics, numeric contract. Output: `LANGUAGE.md`. [x]
- P2 Compiler: `xlc.py` + unit tests. [x]
- P3 Runtime: `xl_runtime.h` + self-checks. [x]
- P4 Suite: 77 XL kernels + C references + driver generator. [x]
- P5 Measure: run the builds, aggregate, write `RESULTS_50.md`. [x]
- P6 Optimize: only where a kernel loses; document each attempt and outcome. [~]

## 5. Rolling must-have backlog

State on 2026-12-15 (each line points at its proof):

| # | Item | State |
|---|---|---|
| 1 | Full view model: runtime length, per-dim strides, broadcast, alias safety through parameters (#43) | open; static contiguous views and restrict provenance through `let` bindings shipped |
| 2 | CUDA cross-block reductions (#38) | open; needs a real GPU to accept. The WGSL host side now has a runnable verified demo (`tools/webgpu_demo.html`, `ALL PASS`) and a CPU-vs-GPU benchmark (`tools/webgpu_bench.html`): the WGSL reduction is a single workgroup, so `vscale` loses 23-37x to the CPU - the cross-workgroup reduction is the dominant GPU handicap, not the hardware. Planned WGSL fix: a two-pass reduction - pass 1 writes one partial per workgroup to a scratch storage buffer, pass 2 reduces the scratch - which adds one binding the host must size to the dispatch; design it together for CUDA and WGSL so both backends share the shape |
| 3 | Re-verify Qwen2.5-0.5B / SmolLM2 parity on a T4 (#36) | open; blocked, needs a T4 run |
| 4 | P6 optimize where a kernel loses at equal flags | ongoing; settle single ratios with `--kernel` focused runs (the `top_k*` "2x loss" was noise) |
| 5 | Compiler robustness under mutated inputs | smoke run: only `XLError` escapes |
| 6 | `docs/API.md` vs `lib/*.xl` | audited: every function named or covered by a section note |
| 7 | `docs/codegraph/` | regenerate after compiler changes |
| 8 | Stale remote feature branches | delete only after approval |
| 9 | Release/tag | the user's call |
| 10 | CI | every workflow green on the pushed commits |
| 11 | More ideas from Miyamoto-Renya/Why | surveyed 2026-12-15: `slots.py` already mined (packed MoE); the NCA/optimizer Triton kernels are vendored binaries, not source; GRPO sequence log-probs and speculative accept/reject are kernel-shaped but marginal; bloom dedup and shard packing are not kernels |

## 6. Risks

- "Beat C on all 50" is not guaranteed: memory-bound kernels have no headroom,
  and `c_native` often matches hand-written AVX2. We report the truth.
- 2-core laptop timing is noisy; medians and pinning sizes to L2 mitigate it.
- Fast-math changes rounding; parity tolerances are declared per kernel.
- The existing XENO corpus targets many platforms; XL only reuses what builds
  with the verified local toolchain (gcc 15.2 MinGW, no cmake/ninja/clang).
