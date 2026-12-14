# 03 - stored notebook outputs: xeno-u, xeno-gpu, xeno-papers, and XL's own T4 validator

Mined 2026-12-14 with Python `json` (cell index, source, `execution_count`, every output object dumped
raw). Full auditable dump: `C:\Users\Yuri\AppData\Local\Temp\opencode\xl-synergy\dump_other_nb.md`
(166,063 bytes) + the parser `dump_other_nb.py` beside it. Nothing was re-executed: this machine has no
GPU and every notebook clones external repos. Read-only cross-references: `docs/RESULTS_50.md`,
`docs/XPv4_CONTEXT.md`, `bench/build/` listing.

## Scope

| notebook | bytes | cells (code) | code cells with stored output | execution_count order | verdict |
|---|---:|---:|---:|---|---|
| `xeno-u/notebooks/xeno_pruning_t4.ipynb` | 14,151 | 10 (8) | **0 / 8** | all `null` | design only |
| `xeno-u/notebooks/xeno_t4_memory_bound.ipynb` | 12,041 | 9 (7) | **0 / 7** | all `null` | design only |
| `xeno-u/notebooks/xeno_ecosystem_t4.ipynb` | 10,079 | 11 (9) | **0 / 9** | all `null` | design only |
| `xeno-u/notebooks/xeno_gpu_t4.ipynb` | 5,671 | 8 (6) | **0 / 6** | all `null` | design only |
| `xeno-u/notebooks/xeno_u_colab_t4.ipynb` | 8,552 | 18 (10) | **0 / 10** | all `null` | design only |
| `xeno-u/notebooks/qwen4_xeno_colab_t4.ipynb` | 23,296 | 9 (4) | **0 / 4** | all `null` | design + unbacked claims |
| `xeno-gpu/notebooks/T4_verify.ipynb` | 7,511 | 8 (6) | **0 / 6** | all `null` | design only |
| `xeno-repos/xeno-papers/notebooks/XENOCLEAN_T4_2026-12-04.ipynb` | 303,917 | 14 (7) | **7 / 7** | 1, 8, 3, 9, 5, 10, 11 | the only mineable one |
| `xeno-lang/notebooks/validate_t4_colab.ipynb` (read-only) | 21,525 | 22 (11) | **0 / 11** | all `null` | claims live only in docs |

All nine carry `colab.gpuType = T4`, `accelerator = GPU`, kernel `python3`; none stores a `text/html`
or widget body large enough to hide a result (XENOCLEAN's bulk is inline C source, not outputs).
Zero `output_type == "error"` objects in the whole set - **no traceback exists to quote anywhere**;
what is missing is the output, not a recorded failure.

Only `XENOCLEAN_T4_2026-12-04.ipynb` is executed. Its execution counts are **not** monotonic
(1, 8, 3, 9, 5, 10, 11): at least six executions happened in another order than the visible tab order,
so stored outputs are a mix of passes, not one `Run all`.

## Measured results

Only values that literally appear in a stored output. `XC` = XENOCLEAN. "HIGH" = stored output and
arithmetically self-consistent with the code that printed it; "MED" = stored output, single run, no
repetition/normalisation; "LOW" = quoted in a markdown/doc file while the notebook's own output is
cleared; "INF" = inferred from source, not measured.

| notebook | metric | value | unit | cell | confidence |
|---|---|---|---:|---|---|
| XC | T4 reported by the kernel | Tesla T4, 14.56 GiB, sm_75, BF16 HW True | - | 1 | HIGH (self-report) |
| XC | host CPU / RAM / toolchain | 2 vCPU Xeon @2.00 GHz, 12.67 GiB, gcc 13.3.0, CUDA 13.0, torch 2.14.1+cu130 | - | 1 | HIGH |
| XC | phi16 bijection, exhaustive under ASan+UBSan `-Werror` | 65536 / 65536 | patterns | 3 | HIGH |
| XC | phi32 bijection, 5M LCG + 2 sentinels (0xFFFFFFFF, 0x80000000) | pass (assert) | - | 3 | HIGH |
| XC | LeGall 5/3 integer roundtrip, N=4096 | memcmp == 0 | - | 3 | HIGH |
| XC | ARC-2099 Q16.16 encode/decode weight | 56803 == 56803 | - | 3 | HIGH |
| XC | tANS-11 Zero-Gap x5 ratio (32 MiB synthetic, 4/16 alphabet + 25 % `127`) | 47.64 | % of raw | 3 | HIGH (entropy bound 47.7 %, see checks) |
| XC | tANS-11 decode, 1 thread / OpenMP(2) | 0.52 / 0.71 | GiB/s | 3 | MED |
| XC | Kulisch 1e18 test: fp32 / fp64 / bucket-factored | 0.0 / 0.0 / 3.140625 | sum | 5 | HIGH |
| XC | AVX2 `vpmaddwd` sum, 1T vs OMP over 1M int16 | -177209344 == -177209344 | - | 5 | HIGH |
| XC | Freivalds over F(2^61-1), honest / 1-bit cheat | VERIFIED / CAUGHT | - | 5 | HIGH |
| XC | CUDA `__dp4a` 9-bit split on real `down_proj` 896x4864 | max abs dy vs fp64 = 8.181e-08, run1==run2 True | - | 5 | HIGH |
| XC | Top7-3bit GEMV 4096x8192, raw BF16 (`uint4`) reference | 0.685 ms, 97.92 GB/s | ms, GB/s | 7 | MED |
| XC | Top7-3bit GEMV, coalesced in-register decode | 0.209 ms, 222.17 GB/s VRAM, 320.38 GB/s effective | ms, GB/s | 7 | MED |
| XC | Top7-3bit speedup / exactness / CSR rate | 3.27x, max abs dy vs fp64 2.615e-05, 0.20 % outliers | - | 7 | MED |
| XC | eager Qwen2.5-0.5B, fp16 reference | 24.7 tok/s, 942.3 MiB | tok/s, MiB | 9 | MED |
| XC | eager same model, Top15-4bit in-register | 17.9 tok/s (0.72x), 709.2 MiB (-24.7 %), Exact 68/68 tokens | tok/s, MiB | 9 | MED |
| XC | CUDAGraph decode, B = 1 / 512 / 1024 | 148.1 / 13,566.4 / 15,356.0 tok/s (6.75 / 37.74 / 66.68 ms/step) | tok/s | 9 | MED (batch, not codec) |
| XC | Hölder KV gate, 524,288 tokens (256 MiB) | 97.50 % pages gated, hits 2136 vs 2136 (recall 100 %), 1.582 -> 0.096 ms (**16.48x**) | %, ms | 11 | MED (synthetic page magnitudes) |
| XC | XENO-WAVE 3D 512x512x512, 12 steps | 3640 / 262144 tiles active (98.61 % pruned), VRAM 1536.0 -> 24.3 MiB (63.1x), 115.77 -> 2.08 ms (**55.67x**), diffs 0 | - | 11 | MED |
| XC | SIGSEGV arena, 2.00 GiB float*, 500 probes | 500/500 exact, 80.7 us/fault, VmHWM 2.44 MiB (838.9x) | us | 13 | MED |
| XC | W^X `memfd_create` JIT, 9-byte `x*2+42` code | JIT(100) = 10042 | - | 13 | HIGH |
| XC | base-3 DNA codec, 200 floats | 4800 nt, homopolymer runs 0, healed 10/10 injected errors, max err 2.26e-06 | - | 13 | MED |
| XPv4_CONTEXT (quoted from `validate_t4_colab`, 2026-12-11) | real Qwen2.5-0.5B keys, D=64, ROWS=8960, 16 queries, PAGES=35/140/560 | 16/16 argmax each, avg_visited 35.00/140.00/560.00, prune **0.0 %** | - | nb 16 | LOW |
| XPv4_CONTEXT (same run) | k-means clustered vs shuffled control, PAGES=35 | 16/16 both; 12.25/35 visited (65.0 %) vs 35.00/35 (0.0 %) | - | nb 18 | LOW |

Cross-checks I could run here (no GPU needed, all arithmetic):

| claim | check | result |
|---|---|---|
| tANS ratio 47.64 % | symbol entropy of the generator (0.25 at `127`, 0.75/16 uniform else) = 3.81 bit/sym | 47.7 % -> codec within 0.1 pp of the bound |
| Top7 ratio 75.22 % at exc=22622 (qwen4 markdown claim) | size formula `3/8 + 1 + 6*E/N` bytes per weight = 0.6875 + 3E/N, N=2^20 | 0.7522 -> **TRUE** (arithmetic), artifact absent |
| ledger ratio 74.60 % at exc=20461, N=1048581 | same formula | 0.7460 -> **TRUE** |
| the two above "disagree" | difference is N (2^20 vs 1,048,581) and E, not the codec | not a contradiction |
| prune 65.0 % at avg_visited 12.25/35 | 1 - 12.25/35 | 0.650 -> TRUE |
| 3.27x / 16.48x / 55.67x | 0.685/0.209, 1.582/0.096, 115.77/2.08 | 3.28 / 16.48 / 55.66 -> TRUE |
| -24.7 % VRAM | 1 - 709.2/942.3 | 0.2473 -> TRUE |
| 320.38 GB/s effective | 67.11 MB of BF16 weights / 0.209 ms | 321.1 -> TRUE |

### `validate_t4_colab.ipynb` - what it compares, and whether it agrees with `RESULTS_50.md`

**Stored result: none.** All 11 code cells have `execution_count = null` and `outputs = []`. There is
no PASS, no FAIL, no number from that notebook in the file, and `bench/build/colab_results.md` (what
cell 21 prints) does not exist in the repo, so the run did not reach its own summary.

What it *would* compare, cell by cell (source, verified by reading the code):

| cell | compared against | pass criterion |
|---|---|---|
| 6 | `tests/test_xlc.py`, `test_generics.py`, `test_simd_codegen.py`, `test_xeno.py`, `test_xpv4.py`, `test_tensor.py`, `test_autodiff.py`, `test_gpu_and_simd.py` on Linux | each exit code 0 |
| 8 | `bench/top10_v04_runner.py` (native C99 gate of the v0.4 top-10) | exit code |
| 10 | XL-compiled CUDA `xl_saxpy` vs host-side `x[i]*2.0f + y[i]` recomputed in C, 256 elements, `nvcc -O2 -Drestrict=__restrict__`, `-arch=sm_75` then default | `max_err <= 1e-5`, exit 0 = parity |
| 12 | emitted WGSL accepted by naga (`wgpu.create_shader_module`) | any exception is caught and printed, so a **failure is text, not an error** |
| 14 | `lib/xpv4.xl` (ROWS=8960, PAGES=35, patched in) `xl_xpv4_topk_bb` `idx[0]` vs brute-force **f32** argmax over the same 8960 rows, D=64, 16 query tokens | 16/16, exit `matches != NQ` |
| 16 | same on contiguous pages, PAGES = 35/140/560 | 16/16 each, prints prune % |
| 18 | same after k-means ordering vs a shuffled control | 16/16 each |
| 20/21 | `bench/run_bench.py --trials 2 --rounds 1` on the T4 host CPU | report file printed |

Agreement with `docs/RESULTS_50.md`: **UNVERIFIABLE - no overlapping measurement.** `RESULTS_50.md` is a
Windows run (Intel64 Family 6 Model 142, 4 logical CPUs, gcc 15.2.0, commit `afe0564`, 2026-12-10,
15 trials / 3 rounds) of the 73-kernel bench. Its only xpv4 entry is `xpv4_topk_f32 = 6405.3 ns`,
10.38x vs C `-O2`, parity PASS - a synthetic single-query kernel, no pruning metric, no real weights.
The notebook measures *pruning rate and argmax exactness on real Qwen keys*, on a 2-vCPU Linux Xeon at
`--trials 2 --rounds 1`. Different machine, different quantity, and one of the two sides has no stored
output: nothing can agree or disagree. Note the scale mismatch that would bite even with a T4 run:
`RESULTS_50` self-reports a median run-to-run spread of **57 %**, so a 2-trial/1-round T4 run could not
reproduce a 10.38x ratio meaningfully.

The XPv4 numbers that do exist ("2026-12-11" block in `docs/XPv4_CONTEXT.md`, format-identical to what
cells 16/18 print) are single-source: a doc quote whose notebook output is cleared, so they are
**LOW** confidence here - I can confirm they are internally consistent and consistent with the code's
printf, not that the run happened. `XPv4_CONTEXT.md` also contradicts the notebook's framing on
purpose: the same doc says page count is "a vanity metric", that this exact wrapper recomputes
`page_bounds` per query and measures 0.54x (contiguous) / 0.74x (IVF) of a flat scan, and that only
`xpv4_page_bounds` once + `topk_prepared` reaches 2.60x. The notebook's headline is prune %, which is
not a speedup, and it cannot detect that from inside itself.

## Failures / cleared cells

No error traceback exists in any of the nine files (0 `error` outputs), so every entry below is a
**missing** output, quoted where a claim was made in its place.

1. **Seven of nine notebooks are entirely unexecuted.** Every code cell reports
   `execution_count = None`, `outputs = []`. Affected: all six `xeno-u` notebooks, `xeno-gpu/T4_verify.ipynb`,
   and `xeno-lang/notebooks/validate_t4_colab.ipynb`. Their sources assert aggressively
   (`assert r.returncode == 0`, `assert torch.cuda.is_available()`, ...), so a run either passed or
   stopped at the first assert - the file cannot tell which.
2. **Unbacked claim, qwen4 markdown cell 0**, quoted verbatim:
   `Cell 1, C/AVX2 half | CLAIM, no artifact: Parity=True | Top7-3Bit=75.22% | Shannon=65.92% | exc=22622 | Freivalds=(1,0)`
   and the same cell notes the repo ledger has `74.60 % / 65.78 % / exc=20461 at N=1048581`. Both
   numbers reproduce exactly from the size formula (see cross-checks); the cell's own `(1,0)` Freivalds
   tuple is the intended `honest=1, cheat=0`. Arithmetic TRUE, artifact absent.
3. **XENOCLEAN cell 13 hides a failing compile on purpose**, quoted from the source:
   `subprocess.run(["gcc", "-O2", "xeno_sec.c", "-lm", "xeno_sec.c", "-o", "xeno_sec"], check=False) # fix below:`
   followed by the correct call. The first invocation passes `xeno_sec.c` twice (duplicate `main`), so it
   fails and `check=False` swallows it. Harmless here (the second call succeeds, `xeno_sec` runs), but it
   is a masked build failure in the visible source.
4. **`validate_t4_colab` cell 12 swallows its own validation**, quoted:
   `print("WGSL validation skipped/failed:", type(e).__name__, e)` - a naga rejection would appear as
   plain text and still let the notebook finish, so "no error" would not mean "valid WGSL".
5. **`validate_t4_colab` cell 20/21 is dead evidence**: `bench/build/colab_results.md` does not exist in
   the repo, so the only cell that would have produced a T4 bench table for comparison with
   `RESULTS_50.md` never wrote it.
6. **XENOCLEAN freshness caveat**: non-monotonic execution counts (1, 8, 3, 9, 5, 10, 11) mean the seven
   outputs were produced across several passes. Each is self-consistent with its own printf format, but
   they cannot be shown to come from one session on one binary.

## What XL should implement from this

| item | provenance | what it adds to XL | effort | why |
|---|---|---|---|---|
| Cluster-first (IVF) XPv4 index as the documented default, plus the prepared-bounds path | `validate_t4_colab` cells 14/16/18 + `XPv4_CONTEXT` 2026-12-11 block + its wall-clock table | pruning that exists on real keys: 0 % contiguous -> 65 % clustered at 16/16 exactness; 2.60x wall clock only with `xpv4_page_bounds` once + `topk_prepared` per query | M | the helpers (`xpv4_reorder`, `xpv4_topk_bb_mapped`) are already in `lib/xpv4.xl`; what is missing is the default path, a documented offline k-means contract, and a test that fails if the default reverts to contiguous |
| Report ms/query and visited pages in the XPv4 tests, never prune % alone | same, plus `XPv4_CONTEXT` "page count is a vanity metric" | stops a 65 % page reduction from being quoted as a 65 % win when the wrapper was measured at 0.74x | S | the notebook's own headline is the trap; a metric that cannot be a speedup should not be printed without the timer beside it |
| Map fast-math builtins to CUDA intrinsics in `xlc_gpu.CUDACodegen` | `validate_t4_colab` cell 9 markdown ("math builtins like `silu_fast` are not mapped to CUDA yet (known gap)"), confirmed in `xlc_gpu.py` (`silu_fast` handled only by `WGSLCodegen`, line ~202) | GPU targets for the activation/norm families instead of arithmetic-only kernels; the T4 saxpy test would stop being the ceiling of what can be validated | S | one `expr` branch per builtin (`__expf`, `tanhf`, `__fdividef`) plus a GPU parity test; no new IR |
| Freivalds certificate over F(2^61-1) as a verification builtin (`verify`/`@check`) | XENOCLEAN cell 5 (honest VERIFIED, 1-bit cheat CAUGHT) + cell 3 | certifies a compiled bf16/f32 matmul in one extra matvec instead of re-running it; directly strengthens `verify_codex.py` and the SIMD-parity claims in M11 | M | exact integer arithmetic in a prime field, no float trust needed; catches the silent-mismatch class that the 73-kernel `max abs` column cannot (it only samples kernels, not layouts) |
| `@exact` / associative-reduction attribute wired to the existing bucket accumulator | XENOCLEAN cell 5 (1T == OMP sum, run1 == run2 on CUDA `__dp4a`, 8.181e-08 vs fp64) + `runtime/xl_runtime.h:279-364` | thread-count- and vector-width-invariant sums at the language level; the accumulator already exists, only the attribute/codegen/tests are missing | M | removes the "which .c flags" ambiguity from the parity story: exact means exact regardless of SIMD width, which is the M11 weak spot |
| BF16 exponent-histogram entropy floor as a stdlib function | XENOCLEAN cell 5/9 (`Shannon=65.92 %`), qwen4 cell 2 (`xeno_bf16_shannon_ratio`, `(H_exp+8)/16`) | one pass over a tensor returns the exact lossless size floor before choosing a codec; gives `lib/xeno.xl` a budget check instead of a post-hoc ratio | S | ~15 lines over the existing histogram; prevents claiming a codec "works" when its ratio is just the entropy bound |
| Decode-in-register GEMV for the 3-bit XENO format on the GPU target | XENOCLEAN cell 7 (3.27x over raw `uint4`, 320 GB/s effective, 2.6e-05 vs fp64) and cell 9 (68/68 exact tokens, -24.7 % VRAM) | direct compute from the compressed format, i.e. compression that pays in throughput, not only bytes; today `lib/xeno.xl` only packs/unpacks | L | the only measured case in the whole corpus where lossless compression beats dense on the same hardware; blocked on milestone #11 (no GPU toolchain here), so implement after the CPU path |
| Bench report line: break-even decode GB/s a compressed path must reach | `xeno-u/xeno_t4_memory_bound` cell 7 (method only, **no output**) | makes "compression would win if the GPU decoded at X GB/s" a printed line instead of a hand computation; kills a whole class of overclaim | S | 5 lines in `run_bench.py`: `raw_bytes / dense_ms` and `raw_bytes / (dense_ms / 1.2)`; INFERRED from source, not measured |

## Reject list

| rejected | provenance | why |
|---|---|---|
| tANS-11 Zero-Gap entropy coder (`_bzhi_u64` decode, 0.52/0.71 GiB/s) | XENOCLEAN cell 3 | XL's codec is fixed-width BF16 (Top7/Top15 + CSR); there is no symbol stream in the language to encode, and 0.5 GiB/s is below the L3-bound kernels XL already ships |
| W^X `memfd_create` JIT + self-healing base-3 DNA codec | XENOCLEAN cell 13 | OS/security surface, Linux-only, needs a runtime loader; XL emits ahead-of-time C99. The healing test (10/10 injected symbol errors, 2.26e-06) validates a codec no XL program would use |
| SIGSEGV demand-paging arena (2 GiB `MAP_NORESERVE` + handler tiling, 2.44 MiB VmHWM) | XENOCLEAN cell 13 | signal-handler-driven lazy materialisation, non-portable, and the "838.9x" is against a 2 GiB virtual reservation that was never resident - not a compression result |
| Hölder / exponent-envelope KV gate at 16.48x | XENOCLEAN cell 11 | the speedup is manufactured: the generator gives 1 page in 40 a 25x larger magnitude (`sc = 1.25` vs `0.05`). It measures the generator, not key structure. Keep the *bound* only as a variant to try on the real `db.bin` the XL validator already extracts |
| XENO-WAVE 3D tiled wave solver (55.67x, diffs 0) | XENOCLEAN cell 11 | XL has no PDE/stencil workload; the 98.61 % tile pruning comes from an initial condition confined to 8 of 262,144 tiles |
| CUDAGraph batch throughput (15,356 tok/s at B=1024) | XENOCLEAN cell 9 | scheduling/batching, orthogonal to codegen; the B=1 number (148.1 tok/s) is the only comparable one and it still mixes graph capture with the codec |
| Full Top15-4bit model runtime (68/68 exact, -24.7 % VRAM) | XENOCLEAN cell 9 | L-sized, GPU-only, needs the CUDA toolchain that milestone #11 lists as blocked; the 3-bit GEMV item above is the portable slice |
| ARC-2099 Q16.16 sigmoid LUT | XENOCLEAN cell 3 | XL already has a vectorised sigmoid at 2.7e-07 rel err (`RESULTS_50` row 3); a 2^-16 fixed-point LUT is strictly coarser |
| LeGall 5/3 reversible integer wavelet | XENOCLEAN cell 3 | the cell proves roundtrip only (`memcmp == 0`), no ratio, no XL use case |
| phi16 / phi32 bijections, bucket-factored dot | XENOCLEAN cells 3 and 5 | **already implemented**: `runtime/xl_runtime.h:41-51` (`xl_phi32_enc/dec`, `xl_phi16_enc/dec`) and `:279-364` (20-word bucket accumulator). M10 closed this; nothing to port, the notebook only re-confirms parity |
| Spectral/windowed `lm_head` pruning, T4 dense baselines | `xeno_pruning_t4`, `xeno_gpu_t4`, `xeno_u_colab_t4` | no output stored, and the pruning is exact against an INT8 oracle by construction (its own markdown says so) - the interesting number (agreement with fp32 argmax) was never produced |

## Not reached

- **Six `xeno-u` notebooks + `xeno-gpu/T4_verify.ipynb`: zero stored outputs.** Mined for method only:
  `xeno_pruning_t4` would have measured exact spectral `lm_head` pruning on 200 real Qwen hidden states
  plus fp16/fp32 T4 GEMM baselines (`V=151936, D=896`); `xeno_t4_memory_bound` would have measured T4
  achieved copy bandwidth, the dense GEMV floor at B=1/8/16, and the XENO codec's decode GB/s against
  `~66.4 %` ratio; `xeno_gpu_t4` would have built `xeno_holder_kv.cu`, `xeno_top7_3bit_v2.cu`,
  `xeno_wave3d.cu`; `qwen4_xeno_colab_t4` would have run the `sm_75` `__dp4a` page-bound kernel, a
  per-tensor Top7/Shannon audit on Qwen4-35B-A3B shards, and a BF16/NF4/XENO VRAM duel on Qwen2.5-3B;
  `T4_verify` would have given the first PASS/FAIL for the `.xnt` CUDA decoder vs the CPU codec.
  All of those remain **UNVERIFIED claims** and none is used as a number above.
- `xeno_ecosystem_t4` (llama.cpp CUDA build, GGUF sidecar sha256, omega-inference certificates): no output.
- `validate_t4_colab`: the 8-test suite result, the CUDA/WGSL codegen verdicts, the 7b/7c sweeps, and any
  T4 bench table - none stored; only the doc-quoted 2026-12-11 XPv4 block exists, at LOW confidence.
- Two embedded PNGs (XENOCLEAN cell 13) were not decoded; they plot GB/s bars whose values are already in
  the text above, so nothing new is behind them.
- Nothing was re-executed (no GPU here, and every notebook clones external repos or downloads 1-19 GB).
  Residual risk: the seven executed cells' numbers are single-run measurements on a 2-vCPU shared Colab
  VM with no repetition count reported, so every "MED" row is a point estimate, not a median.
