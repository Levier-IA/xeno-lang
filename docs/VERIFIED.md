# Verified results (registry)

> Historical dev-machine baseline at `fb4a09a`. For current public GitHub Actions CI snapshots (`77` kernels @ `5.13x` geomean, `65` compiler tests, sanitizers, ARM64 NEON), see [CI.md](CI.md) and [ci/2026-12-15_RUNS.md](ci/2026-12-15_RUNS.md).

This file records what was **actually run** on the dev machine, with the exact
commands and outputs, and what was not. Any claim absent from this registry must
be treated as unverified.

## Environment

- Windows 10, Intel64 Family 6 Model 142 Stepping 9 (i7-7660U class), AMD64.
- gcc / g++ 15.2.0 (MinGW-w64, x86_64-posix-seh, MinGW-Builds project).
- Python 3.10.4, numpy 2.2.6, PyYAML 6.0.3.
- No clang, no libasan/libubsan, no nvcc / nvidia-smi / CUDA.
- Clone: depth 1, branch `main` at `fb4a09a` (not at the `v1.0` / `v1.0.0` tags).
- Timing numbers (benchmark ratios, ns) vary with machine load; parity
  results, test pass/fail and compiler outputs are deterministic.

## Reproduction commands

```
python tests/test_xlc.py
python tests/test_generics.py
python tests/test_simd_codegen.py
python tests/test_print.py
python tests/test_spear.py
python tests/test_xeno.py
python tests/test_xpv4.py
python tests/test_xpv4py.py
python tests/test_tensor.py
python tests/test_autodiff.py
python tests/test_gpu_and_simd.py
python bench/run_bench.py --trials 3 --rounds 1 --no-native --report <tmp>/bench.md
```

## 1. Compiler suite: `tests/test_xlc.py`

Command: `python tests/test_xlc.py`

```
Ran 59 tests in 68.592s

OK
```

(exit code 0. Timings vary with machine load: the same suite took 12.5 s to
39.8 s on other runs, same result.)

- Covers parsing, typing, shapes, structs, heap/strings, modules, and the
  end-to-end cases that build the generated C with gcc.
- Limits: it compiles with the local MinGW gcc only; the fast-math and AVX2
  code paths are exercised on x86-64, not on ARM.

## 2. Library and binding suites

Each was run from the repository root; `n` is the number of tests.

| Command | Output | Exit |
|---|---|---|
| `python tests/test_generics.py` | `Ran 15 tests in 1.687s` `OK` | 0 |
| `python tests/test_simd_codegen.py` | `Ran 11 tests in 40.563s` `OK` | 0 |
| `python tests/test_print.py` | `Ran 1 test in 4.250s` `OK` | 0 |
| `python tests/test_xeno.py` | `Ran 1 test in 14.087s` `OK` | 0 |
| `python tests/test_xpv4.py` | `Ran 1 test in 2.132s` `OK` + the lines below | 0 |
| `python tests/test_xpv4py.py` | `Ran 3 tests in 3.214s` `OK` | 0 |
| `python tests/test_tensor.py` | `Ran 1 test in 16.850s` `OK` | 0 |
| `python tests/test_autodiff.py` | `Ran 1 test in 7.233s` `OK` | 0 |
| `python tests/test_gpu_and_simd.py` | `Ran 3 tests in 2.345s` `OK` | 0 |

`test_xpv4.py` also prints (from the parity driver):

```
topk: 50 queries parity, pages visited 124/800, pruned queries 50
ivf: mapped top-k 20/20 exact vs original space
prepared: top-k 10/10 exact
hamming: total 16413 parity, distance 32768
m61: 40090 products parity (edges + 20000 random pairs)
```

`test_spear.py` (not in `ci.yml`'s list) passed with exit code 0 and printed:

```
--- parity (max abs error vs expf reference) ---
  exp_fast 3.815e-06
  softmax  1.417e-09
  pareto   7.619e-08

--- min of 3 runs, ns/element (XL vs C) ---
  [O2] exp      XL   23.27 | C   19.07 |  0.82x
  [O2] softmax  XL   27.47 | C   19.99 |  0.73x
  [O2] pareto   XL   12.94 | C   11.47 |  0.89x
  [XL] exp      XL    1.14 | C   23.27 | 20.41x
  [XL] softmax  XL    1.83 | C   20.60 | 11.26x
  [XL] pareto   XL    1.46 | C    9.28 |  6.36x
```

- Limits: the `x` ratios above are machine- and load-dependent (the runner
  itself says the machine is shared; a previous run printed `108.65x` for
  `[XL] exp`). The parity errors (`exp_fast 3.815e-06`, `softmax 1.417e-09`,
  `pareto 7.619e-08`) are stable; the ratios are not.; `test_xpv4py.py` needs numpy, which was
  installed here. `test_gpu_and_simd.py` generates the CUDA/WGSL sources but
  only *executes* the C SIMD target with gcc: no GPU was run.

## 3. Benchmark smoke: `bench/run_bench.py`

Command (report written to a temp file, not to `docs/RESULTS_50.md`):

```
python bench/run_bench.py --trials 3 --rounds 1 --no-native --report <tmp>/bench.md
```

Output (exit code 0; only the tail was captured in this run, the earlier lines
were truncated by the runner):

```
      parity failures: 0
[5/5] report ...
      wins vs C -O2: 68/73  geomean 4.34x
      wins vs C equal flags: 54/73  geomean 2.37x
      wins vs C++: 32/73  geomean 1.38x
      wins vs asm subset: 3/3  geomean 1.21x
      wins vs native: 0/0  geomean 0.00x
      parity failures: 0
      special-value parity failures: 0 (over 49 kernels)
      scaling curve: N=16384: XL 35700.0 ns  N=65536: XL 117000.0 ns  N=262144: XL 688500.0 ns
      median run-to-run spread: 0%
```

- `--no-native` skips the native control, hence `wins vs native: 0/0`.
- Limits: `--trials 3 --rounds 1` is a smoke run, not the full `15`-trial
  measurement behind `docs/RESULTS_50.md`; the geomeans move with machine load
  from run to run (4.34x / 2.37x here, 5.83x / 2.09x on a previous run, 5.75x /
  2.48x committed). The parity line (0 failures over 73 kernels, 49
  special-value kernels) is the stable part.

## 4. Standalone C test sources

Each source was built with the same command the harness uses (see
`tests/test_xlc.py`, `bench/top10_v04_runner.py`, `xeno-synthetic-parity.yml`)
and run:

```
gcc -std=c11 -O2 -Wall -Wextra -Werror -I runtime tests/test_runtime.c -lm -o rt.exe
./rt.exe                                   -> runtime OK                                  (rc 0)
gcc -std=c11 -O2 -mavx2 -mfma -Wall -Wextra -Werror -I runtime tests/test_asm.c bench/asm_kernels.c bench/cref.c -lm -o asm.exe
./asm.exe                                  -> asm OK (dot 11000.195312 vs 11000.095703)   (rc 0)
gcc -O3 -std=c99 -Wall -Wextra tests/test_v04_xeno_xpv4.c -lm -o v04.exe
./v04.exe                                  -> PASS v0.4 err=0 evals=80/512               (rc 0)
gcc -O2 -std=c99 -Wall -Wextra -Werror tests/test_xeno_synthetic_parity.c -lm -o syn.exe
./syn.exe                                  -> PASS: 60 cases (12 dims x 5 seeds) max_abs_err=0 (tol=0.0001)  (rc 0)
python xlc.py bench/kernels.xl -o kernels.c
gcc -std=c11 -O2 -Wall -Wextra -Werror -I runtime tests/test_plato.c kernels.c bench/cref.c -lm -o plato.exe
./plato.exe                                -> plato OK (s=1.850087 true 1.85 s_C=1.850087 orth=1.89e-12 max|R_XL-R_C|=0.0e+00)  (rc 0)
```

- Limits: these were run on x86-64 with AVX2; the AVX2 asm test cannot run on a
  machine without AVX2.

## 5. Sanitizers: NOT verified locally

Command attempted:

```
gcc -std=c11 -O2 -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -I runtime tests/test_runtime.c -lm -o rt_asan.exe
```

Output:

```
ld.exe: cannot find -lasan: No such file or directory
ld.exe: cannot find -lubsan: No such file or directory
collect2.exe: error: ld returned 1 exit status
```

The same link failure happened for `tests/test_v04_xeno_xpv4.c` and
`tests/test_xeno_synthetic_parity.c`. MinGW here ships no libasan/libubsan, so
the ASan/UBSan build can only run in CI
(`.github/workflows/sanitizers.yml`).

## Not verified

- **ASan/UBSan runs**: impossible locally (no libasan/libubsan); CI only.
- **clang**: not installed on this machine; the clang half of the sanitizer
  matrix was never run here.
- **GitHub Actions runs**: no workflow result was observed from here; the
  YAML was only checked to parse.
- **GPU targets**: the CUDA/WGSL sources are generated and checked as text,
  but no GPU, nvcc or nvidia-smi exists here to run them.
- **`docs/site.py`** and **`bench/verify_codex.py`**: not run in this pass.
- **The tagged trees**: the suites above ran on `main` (`fb4a09a`), not on
  the `v1.0` or `v1.0.0` tagged tree; the tags were only inspected through
  `git show`.
- **ARM/NEON paths**: no ARM hardware.
- **Performance claims** of `README.md` / `docs/RESULTS_50.md`: not
  re-measured at full trials; only the smoke run above was done.

## 6. GPU execution: verified on a Tesla T4 (user-provided output)

The dev machine has no GPU. The Colab notebook `notebooks/t4_gpu_verify.ipynb`
was executed by the repo owner on a Tesla T4 (sm_75, 40 SMs, 14.6 GB, driver
580.82.07, CUDA 13.0, nvcc 13.0). Full analysis: `docs/v1.0/T4_GPU_RUN.md`.

```
[device] Tesla T4 sm_75, 40 SMs, 14.6 GB
[parity] pack_and_scale PASS (64/64 int8 equal)
[parity] vec_silu       PASS max|gpu-cpu| = 2.384e-07
[parity] vec_silu_big   PASS max|gpu-cpu| = 4.768e-07
[time]   vec_silu_big N=65536: GPU 0.0086 ms/iter, CPU 1.0131 ms/iter, GPU/CPU = 118.02x
```

This output was pasted by the user; the assistant did not re-execute it.

## 7. MoE / FP8 / SparseLoCo kernels and batched prefill (2026-12-15)

Four new bench kernels (`moe_packed_f32`, `fp8_quant_f32`, `fp8_dequant_f32`,
`sparse_loco_f32`), each with an independent C reference in `bench/cref.c`,
plus a batched KV-cache prefill in `examples/llama_tiny1m_kv.xl`.

Command (full settings; the report went to `bench/build/final_results.md` and
was copied to `docs/RESULTS_50.md`):

```
python bench/run_bench.py --report bench/build/final_results.md
```

Output (exit code 0):

```
      77 exported kernels
      parity failures: 0
      wins vs C -O2: 75/77  geomean 5.81x
      wins vs C equal flags: 55/77  geomean 2.14x
      wins vs C++: 56/77  geomean 2.20x
      wins vs asm subset: 3/3  geomean 1.24x
      wins vs native: 73/77  geomean 5.15x
      parity failures: 0
      special-value parity failures: 0 (over 49 kernels)
      median run-to-run spread: 17%
```

The four new kernels, from the report table (XL ns | C -O2 ns | x vs -O2 |
max abs | max rel | parity):

| Kernel | XL ns | C -O2 | x | max abs | max rel | parity |
|---|---:|---:|---:|---:|---:|---|
| `fp8_quant_f32` | 996300 | 22014600 | 22.10 | 0 | 0 | PASS |
| `fp8_dequant_f32` | 3477300 | 3481300 | 1.00 | 0 | 0 | PASS |
| `sparse_loco_f32` | 580500 | 562800 | 0.97 | 0 | 0 | PASS |
| `moe_packed_f32` | 42239700 | 49989900 | 1.18 | 9.54e-07 | 3.27e-05 | PASS |

- Limits: the `fp8_quant_f32` ratio compares against the exhaustive 127-code
  nearest-value search of the reference (deliberately simple, not a production
  quantizer); ratios are machine-dependent (17% median spread here).
- `moe_packed_f32` ports `_routed_forward_batched_bmm` from
  Miyamoto-Renya/Why `src/why/model/slots.py` without the routing step; the
  reference runs each (token, k) assignment directly instead of packing, so
  parity checks the math, not the packing layout.

`python tests/test_llama_tiny1m_prefill.py` -> `Ran 1 test in 11.629s OK`:
batched `forward` and sequential `decode` agree on the logits and on the K/V
cache for prefix lengths 1, 2, 3, 5, 17, 64, 128 and 255.

`python examples/hf_tiny1m_kv.py --new-tokens 8 --repeats 2` (real checkpoint,
this machine): `parity=max_abs:1.239777e-05 cosine:1.000000000 argmax:PASS`,
`KV CACHE PARITY PASS`; XL batched prefill 6.999 ms vs PyTorch 27.615 ms.
Prefill/decode timings are load-dependent and are not a speed claim.

## 8. Published run, let-bound views (2026-12-15)

- Commit `9ca9d27` pushed to `main` (`51bef7d..9ca9d27`). GitHub Actions on
  that commit, all green (`gh run list`): CI `1m31s`, Hugging Face checkpoint
  parity `1m42s`, XL Auto-Improve & Parity Loop `47s`, sanitizers `25s`,
  Deploy GitHub Pages `17s`.
- `let v: &f32[64] = x[0..64]` used to emit `float *v[64]; memcpy(v, x, ...)`
  (an array of pointers). It now emits `float *v = (x + 0);`.
  `tests/test_xlc.py::TestXL::test_view_slice_end_to_end_gcc` builds the view
  in a `let` and checks the value computed through it at runtime.
- The restrict alias check now follows a let-bound view (and nested bindings)
  back to its base array: `f(v, x)` and `f(w, x)` are rejected, while
  `f(v, x[4..8])` stays legal
  (`tests/test_xlc.py::TestXL::test_restrict_alias_through_view_binding`).

`python tests/test_xlc.py` -> `Ran 64 tests in 97.888s` ... `OK`.

- Negative result, nothing shipped: the equal-flags `top_k16_f32` / `top_k_f32`
  "2x loss" is not stable. A focused re-run (`--kernel ... --trials 15
  --rounds 5`) gives XL 94.1 / 105.3 us against C 115.3 / 110.8 us - XL wins
  1.23x / 1.05x, not 0.51x / 0.54x. The C sample moves between runs (54.0 ->
  115.3 us) while XL stays near 100 us. A fused-insert rewrite showed no
  measurable win and was reverted rather than invalidating the report.

`python bench/fuzz_smoke.py 600` -> `600 cases, 0 non-XLError exceptions`:
mutated programs may only fail with `XLError`, never with a Python exception.

`tools/webgpu_demo.html` (WGSL from `tools/webgpu_demo.xl` via
`python xlc_gpu.py tools/webgpu_demo.xl --target wgsl`), executed on the WebGPU
device of the in-app Chromium:

```
page loaded: WGSL and XL source rendered
WebGPU device acquired
shader module compiled
vadd dispatched (4 workgroups) and checked
vscale dispatched (1 workgroup) and checked
ALL PASS
```

The vadd dispatch uses 4 workgroups (grid-stride loop); vscale's max reduction
is a workgroup tree with barriers, so its dispatch is exactly one workgroup.
The CUDA side still needs a real GPU for multi-block reductions.

## 9. CPU vs WebGPU on the same XL kernels (2026-12-15)

`tools/webgpu_bench.xl` (N elements, `vadd` elementwise + `vscale` max
reduction then normalize) compiled twice from the same source: to C for the CPU
(`python xlc.py tools/webgpu_bench.xl -o bench.c`, gcc `-O3 -mavx2 -mfma
-ffast-math -fopenmp-simd`) and to WGSL for WebGPU
(`python xlc_gpu.py tools/webgpu_bench.xl --target wgsl`), the WGSL executed in
the in-app Chromium's WebGPU device. Sweep: `python tools/webgpu_sweep.py` then
each `bench/build/webgpu_bench_N.html` (CPU driver `tools/webgpu_bench_cpu.c`).

CPU and GPU are the best of the repeats (ns per iteration; GPU repeats differ
by up to 27%, CPU by up to 2.5x under load, so ratios are indicative):

| N (per array) | kernel | CPU | WebGPU | CPU/GPU |
|---|---|---:|---:|---:|
| 65,536 (256 KB) | vadd | 41.9 us | 120.0 us | 0.35 |
| 65,536 | vscale | 55.9 us | 1.89 ms | 0.030 |
| 262,144 (1 MB) | vadd | 257.8 us | 494.0 us | 0.52 |
| 262,144 | vscale | 234.8 us | 8.78 ms | 0.027 |
| 1,048,576 (4 MB) | vadd | 1.18 ms | 1.51 ms | 0.78 |
| 1,048,576 | vscale | 1.62 ms | 36.9 ms | 0.044 |

Both kernels together (sum), CPU/GPU: 0.049 (N=64K), 0.053 (N=256K), 0.073
(N=1M).

Reading:

- On this machine the CPU wins at every size. The GPU part is the Intel Iris
  Plus iGPU of the 2-core i7-7660U, sharing system RAM with the CPU, and GPU
  time is `submit + onSubmittedWorkDone` around 50 (vadd) / 20 (vscale)
  dispatches per round, min over 5 rounds - dispatch overhead included.
- `vadd` converges toward parity as N grows (2.9x slower -> 1.3x). At N=1M,
  dispatching 16,384 workgroups vs 1,024 (grid-stride) changed it by <2%
  (1.51 ms vs 1.54 ms): the workgroup count is not the bottleneck.
- `vscale` is 23-37x slower on the GPU because the WGSL backend's reduction
  spans one workgroup, so the dispatch is exactly one 64-thread workgroup for
  the whole array. That is a backend limit (cross-workgroup reductions, #38),
  not a hardware verdict.
- Workgroup sizes are 64; the GPU results were checked against a JS reference
  (`same(got, want, 1e-5)`) before being timed.

## 10. Adam cross-check against SpearVM (2026-12-15)

`tools/cross_adam.py` runs the Adam step of `examples/train_mlp.xl` (written in XL)
and SpearVM's `spur_math.nn.Adam` (C/numpy, documented as equivalent to
`torch.optim.Adam`) on the same fixed gradient stream - 4x16 parameters, 50
steps, lr 0.01, b1 0.9, b2 0.999, eps 1e-8 - and compares the parameter
trajectories element by element. The gradient is computed once from the initial
point: with a gradient that depends on the evolving parameters the two runs
diverge chaotically (Adam turns any near-zero gradient into a full step), which
measures nothing.

SpearVM checkout: `gh repo clone bahira/SpearVM`, native kernels built with
`gcc -O3 -mavx2 -mfma -fopenmp -shared -static -o spur_math/spur_kernels.dll
src/spur_kernels.c`, then `set SPEARVM=<path>; python tools/cross_adam.py`:

| step | max abs diff |
|---:|---:|
| 1 | 7.44e-08 |
| 5 | 5.22e-07 |
| 10 | 9.38e-07 |
| 25 | 1.89e-06 |
| 50 | 3.28e-06 |

Both sides are f32 and use algebraically equivalent but differently rounded
forms of the bias correction, so the diff grows with the step count and stays at
f32 rounding level. Not part of CI: it needs an external checkout.

## Verdicts

| Element | Verdict |
|---|---|
| `tests/test_xlc.py` (64 tests) | TRUE locally (MinGW gcc, Windows) |
| All 10 other `tests/*.py` suites | TRUE locally (numpy present) |
| 73-kernel benchmark parity, smoke settings | TRUE locally (0 failures, 49 special-value kernels) |
| 77-kernel benchmark parity, full settings (2026-12-15) | TRUE locally (0 failures, 49 special-value kernels) |
| Let-bound view codegen and restrict provenance | TRUE locally (`TestXL.test_view_slice_end_to_end_gcc`, `test_restrict_alias_through_view_binding`) |
| Standalone C tests (runtime, asm, v04, synthetic, plato) | TRUE locally (rc 0) |
| ASan/UBSan on this machine | UNVERIFIABLE locally (CI) |
| clang builds | UNVERIFIABLE (not installed) |
| GPU targets compiled by nvcc | TRUE in CI (`docs/v1.0/GPU_CI.md`) |
| GPU kernels executed | TRUE on a Tesla T4, user-run (`docs/v1.0/T4_GPU_RUN.md`) |
| `v1.0` tree test status | UNVERIFIED (tests ran on `main`) |
