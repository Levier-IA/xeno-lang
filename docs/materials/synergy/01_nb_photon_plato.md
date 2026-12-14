# 01 - XENOPLATO_LAST.ipynb (XENO-PHOTON / Plato's Key, XPv4 on T4)

Mined 2026-12-14 with Python `json` (not regex). Dumped every code cell + output to a temp file, then analysed.
Cross-reference (read, not re-run): `AUDIT-XENOPLATO-NOTEBOOK.md` in the same repo reaches the same
conclusions on freshness and confounding; `code/xp_v4_portable.c` (68 KB, AVX2 INT8 dot kernels)
is the scalar/CPU counterpart of the CUDA kernel in cell 3.

## Scope

| item | value |
|---|---|
| file | `C:\Users\Yuri\Documents\xeno-repos\xeno-photon\notebooks\XENOPLATO_LAST.ipynb` |
| size | 1,608,740 bytes; nbformat 4.0 |
| metadata | `colab.gpuType = T4`, `accelerator = GPU`, `kernelspec.name = python3`; widget state (the bulk of the 1.5 MB) = Colab download progress bars only |
| cells | 21 total: 12 code, 9 markdown |
| code cells with stored outputs | 12 / 12 (0 cleared, 0 error tracebacks). Cell 7 has 36 outputs (31 progress-bar `display_data` + 5 stream); cell 20 has 18 (8 `display_data`: progress bars + Audio players; 10 stream) |
| execution_count order | 4, 9, 10, 11, 12, 13, 17, 18, 19, 22, 23, 24 - monotonic but with gaps (1-3, 5-8, 14-16, 20-21 missing) |
| freshness | **PARTIAL.** Monotonic execution counts and a single self-consistent run (variables threaded: `xpv4_ext` -> `XPv4Memory` -> `best_pk` -> `mem_1m` -> `mem_voice_1m`). But 12 execution numbers are absent from the file (1-3, 5-8, 14-16, 20-21) and cell 13 jumps 13 -> 17, so some cells were re-run or deleted; a stored output cannot be proven to match the currently visible source byte-for-byte. Kernel is Colab "python3" on Tesla T4, PyTorch 2.14.1+cu130 / CUDA 13.0 (self-reported; version string not independently checked). |
| environment (cell 1) | Tesla T4, sm_75, VRAM 15.64 GB |

## Measured results

Only numbers that literally appear in an output or in a markdown cell. "ck" = chunks opened
(the kernel's own counter `ck_opened`, out of `B * N/16` chunks).

| metric | value | unit | notebook cell | confidence |
|---|---|---|---|---|
| nvcc compile time of `/tmp/libxpv4.so` (`-O3 --use_fast_math`) | 1.69 | s | 3 | MEASURED |
| XPv4 build, T=1M, D=64 (16-bit split, page 256 / chunk 16 hierarchy) | 23.99 | ms | 3 | MEASURED (1 sample) |
| VRAM, XPv4 vs vanilla FP16, T=1M, D=64 | 161.5 vs 268.4 | MB | 3 | MEASURED (exact tensor sizes by construction) |
| T=1M D=64 B=1: XPv4 / PyTorch-FP16 / speedup / hits / min_cos / ck | 0.908 / 3.981 / 4.4x / 1/1 / 0.999977 / 3 of 65536 | ms / ms / x / - / cos / chunks | 3 | MEASURED (best of 10; baseline best of 5; single run) |
| T=1M D=64 B=8: same fields | 1.695 / 3.932 / 2.3x / 8/8 / 0.999977 / 23 of 524288 | " | 3 | MEASURED |
| T=1M D=64 B=16: same fields | 2.105 / 4.917 / 2.3x / 16/16 / 0.999977 / 43 of 1048576 | " | 3 | MEASURED |
| XPv4 build, T=1M, D=128 | 44.05 | ms | 3 | MEASURED (1 sample) |
| VRAM, XPv4 vs vanilla FP16, T=1M, D=128 | 313.6 vs 536.9 | MB | 3 | MEASURED |
| T=1M D=128 B=1: XPv4 / PyTorch-FP16 / speedup / hits / min_cos / ck | 2.131 / 2.801 / 1.3x / 1/1 / 0.999981 / 1 of 65536 | ms / ms / x / - / cos / chunks | 3 | MEASURED |
| T=1M D=128 B=8: same fields | 2.822 / 3.647 / 1.3x / 8/8 / 0.999967 / 8 of 524288 | " | 3 | MEASURED |
| T=1M D=128 B=16: same fields | 3.442 / 4.882 / 1.4x / 16/16 / 0.999967 / 16 of 1048576 | " | 3 | MEASURED |
| Dinkelbach ROCS-Tanimoto, 3 iters, B=8, 1,048,576 conformers in 64D (63 + `-|x|^2` column), beta=12 | 103.58 | ms | 5 | MEASURED (wall clock incl. 3 CUDA sync; single run) |
| Tanimoto of query 0 after 3 Dinkelbach iters / its hit token | 0.99908 / 4891 | - / index | 5 | MEASURED (one query reported, index is synthetic) |
| Loaded model dims: donor Qwen2.5-1.5B-Instruct / receiver SmolLM2-1.7B-Instruct | D_A=1536 (28L) / D_B=2048 (24L) | hidden size (layers) | 7 | MEASURED (from config) |
| VRAM after loading Whisper-small enc + donor + receiver | 6.80 / 15.64 | GB | 7 | MEASURED |
| Causal-swap sweep, 9 layer pairs (Qwen L{7,9,11} x SmolLM2 L{6,8,10}) | 8/8 for every pair | hits/pairs | 9 | MEASURED but **saturated** (see Reject list: fit and eval use the same 80 entities) |
| Procrustes norm-matched scale, range across 9 pairs / best pair `Qwen L7 -> SmolLM2 L6` | 2.658 .. 3.226 / 2.738 | ratio | 9 | MEASURED |
| Calibration wall clock (collect 80 entities x 4 templates x 6 layers, fit, eval 9 pairs) | 41.0 | s | 9 | MEASURED |
| Causal swap top-1 prob: France->Germany, Japan->Italy, Egypt->Brazil, Greece->Canada | 0.946 Paris / 0.883 Tokyo / 0.56 Cairo / 0.974 Athens | softmax prob | 11 | MEASURED (4 hand-picked examples) |
| Random-vector control top-1 prob (same 4 prompts) | 0.158 Rome / 0.07 "the" / 0.136 Moscow / 0.225 Rome | softmax prob | 11 | MEASURED (control never reproduces the donor answer) |
| Whisper-small noise-denoising, initial cos(noisy, clean) | 0.6150 | cos | 13 | MEASURED |
| LAST loop 1 / 2 / 3 / 4: beta -> cos, entropy S, PageHit (expected 5), ck | 1.8->0.93637, 8.866, 16, 512; 3.0->0.94672, 8.812, 16, 512; 5.0->0.94680, 8.575, 29, 512; 8.0->0.94459, 8.172, 29, 512 | - / - / - / - | 13 | MEASURED; **target page never retrieved** |
| 1M KV (D=128) VRAM after build, total allocated | 7.16 | GB | 15 | MEASURED |
| Platonic LoopLM query latency ('Project Hyperion', 'Project Aether', 'Project Solaris') | 323.2 / 292.6 / 287.8 | ms | 15 | MEASURED (includes 2x SmolLM2 generate of <=6 tokens; NOT a retrieval time) |
| LoopLM hops: hit index sequence and S / dH / ck / cos(DarkMem) | #50000->#120000->#180000 (also 250k/320k/380k, 450k/520k/580k); S=0.0000; dH 1.0 -> ~1.1 -> 0.0; ck=1 of 65536; cos(DarkMem) -0.1487/-0.1265/-0.0832 then 1.0000 | - | 15 | MEASURED on **planted** rows |
| Audio->Dark-Memory pipeline v3 (3 commands): LAST cos, page, 1M hop count | -0.1418 (p4) / 1.0000 (p1) / 1.0000 (p2); 3 hops each | cos / index | 18 | MEASURED; cos=1.0000 is self-match (see Reject list) |
| Audio pipeline latency per command | 120.3 / 105.7 / 107.6 | ms | 18 | MEASURED |
| Audio #0 (cos -0.1418) hops: ck per hop | 64630 -> 2015 -> 7 | chunks | 18 | MEASURED (first hop visits almost everything; hops 2-3 collapse) |
| Kokoro base voices / voice manifold size / VRAM after build | 54 / 1,048,576 personas (D=64) / 7.34 | voices / rows / GB | 19 | MEASURED |
| XENO-SOUL end-to-end latency, 3 requests | 14514 / 10997 / 10612 | ms | 20 | MEASURED (dominated by Kokoro ONNX synthesis; see Reject list) |
| XENO-SOUL spoken replies (3 requests) | #1 Zürich, #2 Zürich, #3 Cairo | text | 20 | MEASURED; #1 differs from cell 15's `Bern.` for the same cue (UNVERIFIED why; INFERRED: different injection prompt/position) |
| XENO-SOUL voice manifold hits (index, ck, top-3 mix) | #731325 ck=83 ff_siwis 41% + bf_emma 35% + af_heart 23%; #731325 ck=83 (same); #341800 ck=690 bf_lily 35% + bm_george 34% + af_alloy 31% | - | 20 | MEASURED |
| Whisper ASR transcription of the 3 questions | 2 exact; "Project Aether" heard as "Project Ether" | text | 20 | MEASURED; the entity is still answered Zürich (prior-driven) |

## What XL should implement from this

Provenance = cell index + literal fragment. Effort: S = < 1 focused change, M = a new helper/library
function with tests, L = needs new infra in `xlib` (e.g. an SVD). Items 1-4 target XPv4 / M11 directly;
5-11 are language/library pieces.

| # | item | provenance | what it adds to XL | effort | why it matters |
|---|---|---|---|---|---|
| 1 | 15-bit dot as two exact int8 halves: `q = (q_hi<<7) + q_lo`, `q_hi in [-128,127]`, `q_lo in [0,127]`; dot = `(dot(q_hi,k)<<7) + dot(q_lo,k)` | cell 3: `q_hi[b * D + lane] = (int8_t)hi; q_lo[b * D + lane] = (int8_t)lo;` and `return (float)((warp_reduce_sum_i32(s_hi) << 7) + warp_reduce_sum_i32(s_lo));` | runtime helper pair `xl_rt_dot15_f32(const i8 q_hi[], const i8 q_lo[], const i8 k[], usize d)` with an AVX2 inner loop: `q_lo` is in `[0,127]` so the low half is a direct `_mm256_maddubs_epi16(permuted q_lo bytes, k)` (u8 x i8), while the signed `q_hi x k` half has no direct AVX2 instruction and needs either an i16 unpack (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`) or a sign split. XL already has `i8`/`u8` scalars and `u8` pointers (`alloc`), so no new type is needed, only the helper + widening. `INFERRED`: this is the AVX2 lowering; it was not written or timed. | M | Gives ~15-bit accuracy at int8 throughput. M11's int8 path missed 2.0x (0.76x) with plain f32->i8; the hi/lo split is the known way to keep the dot exact enough for argmax parity while staying in 8-bit lanes. Backend-agnostic math; also works for `xl_rt_dot` on u8 packed blobs. |
| 2 | Dual page bound: `min(box, ball)` where box = sum_d q_d * (L_d if q_d<0 else U_d) and ball = q·mu + ||q|| * rad, with per-group mean `mu` (int8 + scale) and `rad = sqrt(max_i ||x_i - mu||^2)*(1+eps)` | cell 3: `float ub_box = ((float)d_box * q_s * sc + 127.0f * eps_Q1 * sc) * beta_inv_sqd; float ub_ball = ((float)d_mu * q_s * k_sc + 127.0f * eps_Q1 * k_sc + q_norm2 * rad) * beta_inv_sqd; return fminf(ub_box, ub_ball);` | New `fn xpv4_ball_bounds(mu: f32[PAGES][D], rad: f32[PAGES], db: f32[ROWS][D])` + `fn xpv4_page_ub_ball(...)` in `lib/xpv4.xl`, and make `xpv4_topk_prepared` take both bounds (f32 or f64). Keeps the existing exact f32 scoring and the f64 AABB. | S | `docs/XPv4_CONTEXT.md` shows the box bound prunes **0%** on contiguous high-D pages because the corner grows like `D*sigma`; a mean+radius ball grows like `sqrt(D)*sigma` and does not need k-means to be tight. This is the cheapest possible fix to the documented 0% prune. |
| 3 | Two-level hierarchy: page 256 with per-page bounds, plus chunk 16 with its own `L,U,km,vm,sc` (4 scales per group: box, k-mean, v-mean, radius) | cell 3: `build_hierarchy_kernel<CHUNK_SZ>` / `build_hierarchy_kernel<PAGE_SZ>` and `if (diff > delta_cut + 7.0f) { ... aggregate page mean ... } else { open chunks }` | `fn xpv4_chunk_bounds(...)` in `lib/xpv4.xl` and a `xpv4_topk_twolevel` that only opens 16-row chunks from pages that pass the page bound. Data layout stays flat row-major. | M | Cell 18 shows the chunk tier doing real work: `ck=64630 -> 2015 -> 7` when the page bound is loose. Complements the existing single-tier `xpv4_page_bounds`. |
| 4 | Outward-rounded quantized bounds: scale multiplied by `(1+OUTWARD_EPS)` and bounds rounded away from the mean (`floorf` for L, `ceilf` for U) | cell 3: `float sk = (mk > 0.0f) ? (mk / 127.0f) * (1.0f + OUTWARD_EPS) : 1.0f;` and `int lq = (int)floorf(kmin / sc); int uq = (int)ceilf(kmax / sc);` | A single documented helper `fn quant_scale_outward(maxabs: f32) -> f32 { return maxabs * (1.0 + 1e-5) / 127.0; }` plus a test in `tests/test_xpv4.py` proving the quantized bound >= exact f32 bound on random data. | S | XL's XPv4 value proposition is a *proven* upper bound. A quantized bound that silently rounds inward breaks that proof. Encoding the outward rounding once, with a test, is what makes item 2/3 admissible in an exact engine. |
| 5 | Order-preserving float-to-u32 key so max+index travels as one integer (`atomicMax` on a packed pair) | cell 3: `return (u & 0x80000000u) ? ~u : (u | 0x80000000u);` and `unsigned long long packed = ((unsigned long long)float_to_ordered(best_s) << 32) | (unsigned long long)best_t;` | Two builtins next to `bits_f32`/`from_bits_f32`: `u32 f32_to_ordered(f32)` and `f32 from_ordered_u32(u32)`, or just a `lib/xpv4.xl` helper. Enables a single `u64` compare in any max-reduce with payload. | S | XL already has `bits_f32`, so this is ~4 lines. Replaces two-pass max-then-argmax in `topk_insert`-style reductions and makes the branchless payload tie-break deterministic. |
| 6 | One-pass retrieve-and-aggregate (online softmax): accumulate `gl = sum exp(s - m)` and `ws = sum exp(s - m) * (-s/beta)` and `V_out = sum exp(s - m) * V` while scoring, never materialize scores | cell 3: `atomicAdd(&out_gl[b], w); atomicAdd(&out_ws[b], w * (-ms / beta)); ... finalize: float F = -(mb + logf(sw)) / beta; out_V[b * D + d] *= inv_sw;` | `fn xpv4_topk_attend(v_out: f32[D], argmax: i32[1], F: f32[1], S: f32[1], db_k: f32[ROWS][D], db_v: f32[ROWS][D], query: f32[D], beta: f32)` in `lib/xpv4.xl`; values can be a second row array (`V`), which `xpv4.xl` does not have yet. | M | XL's `lib/tensor.xl` has `tsoftmax` but no fused attention; this gives exact-top-k retrieval **and** the weighted value sum (the K/V pattern in the notebook) without an M x N score matrix, matching the XPv4 memory argument in `XPv4_CONTEXT.md`. |
| 7 | Free-energy + entropy readout and a convergence predicate: `S = beta*(E_mean - F)` with `E_mean = ws/sw`, `F = -(m + log sw)/beta`, stop when `S < 0.05` and `dH = 1 - cos(V_r, V_{r-1}) < 0.01` | cell 3: `out_S[b] = beta * (E_mean - F);` cell 15: `if r >= 1 and Sv.item() < 0.05 and delta_h < 0.01:` | Return `F`, `S` from item 6 (two scalars, already accumulated) and ship a loop helper `xpv4_loop(dst, ...)` in `lib/xpv4.xl` that iterates query -> attend -> renormalize until the predicate holds, capped at `max_loops`. | S | Gives a principled, cheap stopping rule for iterative retrieval (the LoopLM hops in the notebook) using only quantities the kernel already computes. Testable on synthetic data without any model. |
| 8 | Ratio top-k (Dinkelbach) as a plain dot top-k on an augmented coordinate: append `tau` to the query and `-||x||^2` to the key, `q_para = [(1+tau)*q, tau]`, update `tau = q·x / (||q||^2 + ||x||^2 - q·x)` | cell 5: `Q_para = torch.cat([(1.0 + tau.unsqueeze(1)) * Q_mol, tau.unsqueeze(1)], dim=-1)` and `K_rocs[:, 63] = -(K_rocs[:, :63] ** 2).sum(dim=-1);` | `fn topk_ratio(idx: i32[K], score: f32[K], db: f32[ROWS][D], q: f32[D], tau_in: f32, iters: usize)` in `lib/xpv4.xl`, reusing the existing exact top-k (D+1 appended as the last coordinate, shapes via `fn f<S>` generics, M12). | S | Converts Tanimoto / cosine-ratio top-k into the dot-product engine with zero new kernel; one extra dimension. The notebook's 103.58 ms / Tanimoto 0.99908 is on synthetic conformers, so port the method, not the number. |
| 9 | Values as mixing weights: the V row is a coefficient vector (here 54 mixture weights in the first 54 of 64 dims), so a retrieval returns the blend directly | cell 19: `V_vox[:, :n_voices] = w_all.to(torch.float16)` and `K_vox.copy_((w_all @ base_embeds_64)...)`; cell 20: `w_mix = w_ret[0, :n_voices]...` | `fn xpv4_topk_mix(w_out: f32[NV], db_k: f32[ROWS][D], db_w: f32[ROWS][NV], q: f32[D], beta: f32)` = item 6 with small `NV`; or simply document the pattern ("V = weights, not embeddings") in `lib/xpv4.xl` header. | S | Turns k-NN retrieval into a softmax-weighted blend of an arbitrary basis (voices, LoRA experts, prototype kernels) with one reuse of the existing engine. |
| 10 | Closed-form centred orthogonal Procrustes between two spaces: `R = V U^T` from SVD of `Xc^T Yc`, scale = mean-norm ratio `s = mean||Yc|| / mean||Xc||`, plus centering `h' = mu_B + s * R (h - mu_A)` | cell 9: `U, S, Vh = torch.linalg.svd(Xc.T @ Yc, full_matrices=False); R = Vh.T @ U.T; scale = (Yc.norm(dim=-1).mean() / (Xc.norm(dim=-1).mean() + 1e-8)).item()` | `fn tsvd_ge(a: f32[M][N], ...)` in `lib/tensor.xl` (one-sided Jacobi SVD on the Gram `A^T A` or directly; `tensor.xl` currently has no SVD/QR) and `fn procrustes_fit(R: f32[DB][DA], s: f32[1], mu_a: f32[DA], mu_b: f32[DB], xa: f32[N][DA], yb: f32[N][DB])` + `fn procrustes_apply`. | L | No-gradient alignment of two representation spaces is genuinely useful (embedding portability, weight tying between modules) and is pure linear algebra XL can own with `f64` accumulation. Effort is L because SVD is missing from `lib/tensor.xl`; for `DA=1536 -> DB=2048` a truncated Jacobi on the smaller Gram is enough. |
| 11 | Fixed-rank subspace projection P from the top-r right singular vectors, then everything runs in `r=128` dims (`P_128 = Vh_A[:128,:].T`, `R_128 = R @ P_128`) | cell 15: `_, _, Vh_A = torch.linalg.svd(Xc_A, full_matrices=False); P_128 = Vh_A[:128, :].T.contiguous(); R_128 = (R_AB @ P_128).contiguous()` | Two lines of `lib/tensor.xl`: `fn tproj(out: f32[R][N], p: f32[N][R], x: f32[N])` + a shape-generic test `fn f<S: usize>` with `S=128` (exercises M12). | S | Gives a concrete compile-time-shape test for XL's shape generics and lets the alignment R be stored as `[64][128]` instead of `[2048][1536]`. |
| 12 | Batch-shared page pruning: one active bitmask per page across B queries, iterate set bits (`s_active_mask`, `__ffs`), so a page's bounds check is shared and a skipped page is skipped for all queries | cell 3: `if (lane == 0) atomicOr(&s_active_mask, (1u << b));` ... `while (m) { int b = __ffs(m) - 1; m &= (m - 1); ... }` | `fn xpv4_topk_prepared_b(idx: i32[B][K], ..., q: f32[B][D], ...)` in `lib/xpv4.xl` with a `u64` mask for `B <= 64` (XL has `u64` and `popcount`). | M | B=16 is the benchmark's batch setting and a page loaded once serves all queries; avoids B separate scans of bounds. Low risk, reuses item 2/3 bounds. |

## Reject list

| thing | why not worth porting |
|---|---|
| "Plato's Key works 8/8 on every layer pair" as an accuracy claim | Fit (`train_ents = [x[0] for x in ANCHOR_FACTS]`, 80 entities) and validation (`val_pairs`: France, Japan, Spain, Greece, Poland, Russia, China, Austria - all inside `ANCHOR_FACTS`) use the **same** entities. Train-set evaluation. The hit metric is also `src_ans.lower() in top_tok.lower()` on a decoded top-1, which rewards short answers. Keep the Procrustes math (item 10), discard the 8/8 number. |
| Causal-swap quality beyond the 4 demos | 4 hand-picked country pairs, one prompt template, no held-out set; negative control is a single random draw scaled by `norm/sqrt(len)` (not a proper null distribution). Evidence that the hook fires and overrides the prior, not that the mapping generalises. `INFERRED`: a larger unseen-entity eval would be far below 8/8. |
| "Dark Memories" LoopLM retrieval (cells 15, 18, 20) | The 3 memories are manually written into `K_1m`/`V_1m` at chosen indices (`50000 + idx_f*200000` etc.) with 1.45x...1.55x norm inflation; `S=0.0000`, `ck=1/65536`, `cos(DarkMem)=1.0000` at hop 2. That is a read-out of inserted rows, not emergent memory. The 287-323 ms "latency" includes two `mod_B.generate` calls. |
| XENO-SOUL end-to-end answers and latency | Answers are the real capitals the receiver already knows (the repo's own audit calls cells 10/12 confounded); #1 returns `Zürich` here but `Bern.` in cell 15 for the same cue and same loop trace (inconsistent), #2 is asked about "Project Ether" (misheard) yet returns the same `Zürich` and the same voice #731325 as #1, showing the injection, not the question, drives the output. The 10-14.5 s latency is Kokoro ONNX synthesis on CPU. |
| XENO-LAST audio denoising (cell 13) and pipeline cos=1.0000 (cell 18) | Cell 13 never retrieves the expected page (`PageHit 16/29 (exp 5)`), so the cos recovery 0.615 -> 0.947 is not evidence of recovering the clean prototype. Cell 18's `Cos=1.0000` for Audio #1/#2 is self-match: the query is `whisper_embed(sig_bad)` projected on a subspace built from the same 16 commands, and `K_aud` pages are copies of `cmds_128[i]` + 0.06 noise. |
| Speedup ratios (4.4x / 2.3x / 1.3x) as proof for real KV | Synthetic keys: `base + 0.12 * randn` per 256-row page (tight clusters), random unit-norm queries, planted near-exact matches (`K[10000+b*61000] = Q[b]*(14.70/sqrt(D))`). The baseline is naive full 1M softmax + `fp16 @ V` in PyTorch (no flash-decoding, no top-k baseline). Ratios are real T4 measurements but say nothing about real Qwen keys; `XPv4_CONTEXT.md` already owns the real-data numbers (65% prune after IVF, 2.6x wall clock). |
| CUDA-only mechanics: `__dp4a`, `__shfl_xor_sync`, `char4` vector loads, `atomicMax(unsigned long long*)`, `__expf`, `atomicAdd` on float | XL's single backend is C99 scalar/AVX2+FMA. Port the algorithms (items 1-5), not these intrinsics; the scalar C/AVX2 counterpart already exists in `xeno-photon/code/xp_v4_portable.c` if a reference is needed. |
| fp16 KV bank storage (`K_i8`, fp16 K/V) | XL's contract is exact f32/f64 with proven bounds; storing keys as fp16 changes the error analysis and is not needed for the algorithm. |
| 1M-persona Kokoro voice manifold as a feature | 1,048,576 rows are synthetic Dirichlet mixtures of 54 base voices (jitter 0.04 per row); nothing is learned or retrieved from real audio. The reusable idea is only "V = weights" (item 9). |
| `torch.cuda` VRAM bookkeeping (7.16 GB / 7.34 GB / 6.80 GB) | Environment-specific; not a language or library property. Listed in Measured results for completeness only. |

## Not reached

- Read: the full parsed dump of all 21 cells (every code cell's source and every stored output, with
  progress-bar `display_data` entries reduced to their `text/plain` label). Not read: the 1.5 MB of
  Colab widget state (`metadata.widgets`, download progress only) and markdown cell 2's LaTeX
  formulas beyond the cell 2 text already quoted in the source dump.
- Not opened: the other notebooks/files in `xeno-photon` beyond the two named at the top
  (`code/xp_v4_portable.c` was listed and its section headers grepped, not read);
  `notebooks/validate_t4_colab.ipynb` and `lib/` of xeno-photon were not inspected.
- Not re-run: no GPU here, none of the numbers were reproduced. All are as-stored T4 outputs.
  Execution-count gaps (1-3, 5-8, 14-16, 20-21 lost) mean the stored outputs of cell 13 (exec 17)
  and cells 18-20 (exec 22-24) could come from an edited version of the cell; the variable
  threading across cells argues against a mismatch, but it is not proven.
- Not verified: that PyTorch 2.14.1+cu130 exists as reported; the `ck` counter's correctness
  (it is the kernel's own `atomicAdd(out_ck_opened, 1ULL)`); the 15-bit split's claimed parity
  against f32 (the notebook only reports `min_cos` and top-1 hits, never an argmax-parity count vs
  an exact f32 scan).
- Residual risk: items 1-4 and 6-8 change numeric behaviour and must ship with parity tests
  against the existing exact f32/f64 `lib/xpv4.xl` engine (as M14/M13 did); item 2's ball bound is
  only useful once its per-page mean+radius is computed in `f64` and rounded outward, otherwise it
  can be looser than the box bound on tight pages (the `fminf` keeps it sound, never unsound).
