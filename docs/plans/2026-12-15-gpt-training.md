# GPT training in XL - Implementation Plan

> **For the implementing agent:** execute task by task, in order. Every task ends green and committed.

**Goal:** train a tiny decoder-only GPT end to end in XL (forward, backward, optimizer), so the weights in `examples/tiny_gpt.xl` can come from training instead of a fixed synthetic seed.

**Architecture:** do NOT hand-write transformer backprop. Extend the existing reverse-mode tape (`lib/autodiff.xl`) with the few ops a transformer needs (`scale`, `log`, optionally a fused `rmsnorm`), express the model as a tape graph over `lib/tensor.xl`, and get gradients from `ad_backward`. This keeps one gradient engine, already gradchecked against finite differences.

**Tech stack:** XL (`xlc.py`), `lib/tensor.xl`, `lib/autodiff.xl`, the C99 runtime, `tests/test_autodiff.py` (gradcheck harness), `examples/build.py`.

---

## Ground truth (read these before starting)

- `lib/tensor.xl:20` `const TCAP: usize = 256`; `Tensor { rows, cols, data: f32[TCAP] }` is rank-2 row-major (`lib/tensor.xl:22`). `tensor_matmul` accumulates in `f64`; `tensor_softmax` is per row.
- `lib/autodiff.xl:24-33` `ADCAP = 64` nodes, ops `LEAF ADD MUL MATMUL SUM RELU SOFTMAX`. `ADNode` holds three `Tensor`s (`val`, `adj`, `saved`). `ad_backward_node` implements every VJP in one function (`lib/autodiff.xl:157`).
- `tests/test_autodiff.py:45-46` duplicates `TCAP`/`ADCAP` and `:55-79` `_Static_assert`s the C layout of `Tensor`, `ADNode`, `Tape`. **Any capacity or struct change must be mirrored there.**
- `examples/tiny_gpt.xl` is a hand-written forward (constants `SEQ=8, D=32, HEADS=2, FF=64, VOCAB=32, LAYERS=2`, flat weight array `f32[WT]`, rmsnorm, KV-cache decode). It is inference only.
- `examples/autodiff_demo.xl` is today's only training loop (one parameter, SGD, 16 steps).
- `bench/kernels.xl:684,689` have `sgd_step_f32` / `adamw_step_f32` over flat arrays - useful as math reference, not reusable for `Tensor`.

Known arithmetic limits in XL (do not fight them in this plan): no dynamic arrays of records, no pointer casts, no `pow`/`sqrt` op on the tape, no broadcasting, no batched (rank-3) matmul.

## Capacity decision

Training a `SEQ=8 x D=32` GPT needs many live tensors per step. Plan:

- `TCAP: 256 -> 512` (activations `[8][32] = 256` fit with room for `[8][64]` FFN rows).
- `ADCAP: 64 -> 256` (a 2-layer block graph is easily > 64 nodes).
- Size check: `Tape = 256 nodes * 3 * sizeof(Tensor)`, `sizeof(Tensor) = 2*8 + 512*4 = 2064 B` -> ~1.5 MB. The default Windows stack is 1 MB, so the driver **must** declare the `Tape` as a file-scope static (not a local) or the build must pass a bigger stack. Prefer the static.

---

## Task 1: Raise the capacities and keep the layout test honest

**Files:**
- Modify: `lib/tensor.xl:20`, `lib/autodiff.xl:24`
- Modify: `tests/test_autodiff.py:45-46`

**Step 1:** change `TCAP` to `512` and `ADCAP` to `256`; update the two `#define`s in the driver.
**Step 2:** run `python tests/test_autodiff.py` - expect `Ran 1 test ... OK` (the `_Static_assert`s recompute from the defines, so a drift in the XL records fails loudly).
**Step 3:** run `python examples/build.py autodiff_demo` - expect the same 16 steps and `fitted w = 2.81567264`.
**Step 4:** commit `perf(autodiff): raise TCAP to 512 and ADCAP to 256 for model-sized tapes`.

## Task 2: `ad_scale` (multiply a tensor by a constant)

**Files:** `lib/autodiff.xl` (new `OP_SCALE: u32 = 7`, exported `ad_scale`), `lib/tensor.xl` (nothing: `tensor_scale` exists), `tests/test_autodiff.py` (new `g_scale` graph + gradcheck line).

**Step 1 (test first):** in the C driver add
```c
static void g_scale(const Tensor *L, size_t *out) {
    size_t n = ad_leaf(&T, &L[0]);
    *out = ad_scale(&T, n, 2.5f);
}
/* in main: gradcheck("scale", g_scale, L, 1); */
```
`gradcheck` perturbs each leaf element and compares with the analytic adjoint, so it fails until `ad_scale` exists.

**Step 2:** run `python tests/test_autodiff.py` - expect a compile error (`ad_scale` undeclared).

**Step 3:** implement in `lib/autodiff.xl`:
```xl
@export
fn ad_scale(t: &Tape, a: usize, s: f32) -> usize {
  if a >= t.n { return ADNONE }
  let i: usize = tape_push(t, OP_SCALE, a, ADNONE, t.nodes[a].val.rows, t.nodes[a].val.cols)
  if i == ADNONE { return ADNONE }
  tensor_scale(&t.nodes[i].val, &t.nodes[a].val, s)
  t.nodes[i].saved.data[0] = s   // the backward rule needs the constant
  return i
}
```
and in `ad_backward_node`: `else if op == OP_SCALE { for j in 0..n { t.nodes[pa].adj.data[j] += t.nodes[i].adj.data[j] * t.nodes[i].saved.data[0] } }`.

**Step 4:** run `python tests/test_autodiff.py` - expect OK (all gradchecks).
**Step 5:** commit `feat(autodiff): ad_scale with its VJP`.

## Task 3: `ad_log` (needed for a real cross-entropy)

**Files:** `lib/autodiff.xl` (`OP_LOG: u32 = 8`, `ad_log`), `tests/test_autodiff.py`.

**Step 1 (test):** `g_log` graph over a positive leaf (`L` values must be > 0), `gradcheck("log", g_log, L, 1)`.
**Step 2:** run the test - fails to compile.
**Step 3:** forward `val = log(x)` elementwise (XL has `log` in the runtime); VJP `dx += dy / x`. Guard: if any `x <= 0`, `ad_log` returns `ADNONE` (never record a NaN).
**Step 4:** run the test - OK.
**Step 5:** commit `feat(autodiff): ad_log with its VJP`.

## Task 4: an optimizer over `Tensor`

**Files:** create `lib/optim.xl`, create `tests/test_optim.py`.

**Step 1 (test first):** `tests/test_optim.py` compiles `lib/optim.xl` with `xlc` and a C driver that minimizes `f(w) = (w - 3)^2` (gradient `2*(w-3)`) from `w = 0` for 200 steps with `lr = 0.01`; asserts `|w - 3| < 1e-2`. Mirror the compile-and-run boilerplate of `tests/test_autodiff.py`.
**Step 2:** run `python tests/test_optim.py` - fails (no `lib/optim.xl`).
**Step 3:** implement
```xl
// lib/optim.xl - parameter updates over the Tensor record.
import tensor

@export
fn sgd_step(param: &Tensor, grad: &Tensor, lr: f32) -> bool {
  if !tensor_same(param, grad) { return false }
  for i in 0..(param.rows * param.cols) { param.data[i] = param.data[i] - lr * grad.data[i] }
  return true
}

// AdamW, same math as bench/kernels.xl adamw_step_f32, one moment per element.
@export
fn adamw_step(param: &Tensor, grad: &Tensor, m: &Tensor, v: &Tensor,
              lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, t: i32) -> bool
```
**Step 4:** run `python tests/test_optim.py` - OK.
**Step 5:** commit `feat(optim): SGD and AdamW over Tensor`.

## Task 5: a MLP trained end to end (first real training on the tape)

**Files:** create `examples/train_mlp.xl`, create `tests/test_train.py` (driver + assertions).

**Model:** `x [8,4] -> matmul W1 [4,16] -> relu -> matmul W2 [16,1] -> MSE vs y [8,1]`. Fits `TCAP` easily, and a tiny MLP can learn `y = sum(x^2)` on random data.

**Step 1 (test first):** `tests/test_train.py` builds and runs `train_mlp`, parses `loss step 0 ...` and `loss step 400 ...`, asserts `final < 0.1 * initial`.
**Step 2:** run it - fails (`no such example: train_mlp`).
**Step 3:** write `examples/train_mlp.xl`: fixed seeded inputs (`X[i] = (i % 7) / 7.0`), parameters as `Tensor`s, per step: `tape_init`, record the graph with `ad_leaf`/`ad_matmul`/`ad_relu`/`ad_add` (for the residual `-y` trick), `ad_sum` of the squared error, `ad_backward`, `ad_grad` per parameter, then `sgd_step` on each parameter. Print the loss every 50 steps.
**Step 4:** run `python tests/test_train.py` - OK.
**Step 5:** commit `feat(examples): train an MLP on the autodiff tape`.

## Task 6: one transformer block on the tape

**Files:** `lib/model.xl` (new), `tests/test_model.py` (new).

**Shapes for the test (small, inside TCAP):** `S=4`, `D=8`, `VOCAB=6`.

Block (attention + FFN, residual):
1. `Q = X Wq`, `K = X Wk`, `V = X Wv` (matmuls `[S,D] x [D,D]`).
2. `Scores = matmul(Q, transpose(K))` -> add `OP_TRANSPOSE` here, or compute `K^T` once with a helper `tensor_transpose` in `lib/tensor.xl` (add it; VJP of the matmul is already inline, so transpose is only a forward helper - simpler: add `tensor_transpose` and express `Scores` as `matmul(Q, Kt)` where `Kt` is a **leaf** recomputed outside the tape each step; document that choice).
3. Causal mask: `mask[r][c] = -1e9 if c > r else 0`, added with `ad_add` before softmax.
4. `Att = ad_softmax(Scores)`, `Out = ad_matmul(Att, V)`.
5. `X2 = ad_add(X, Out)`, `H = ad_relu(ad_matmul(X2, W1))`, `X3 = ad_add(X2, ad_matmul(H, W2))`.

**Step 1 (test first):** `tests/test_model.py` gradchecks the whole block against central finite differences at the block output (sum of squares), perturbing every parameter element one at a time, tolerance `1e-2` relative. Reuse the harness shape of `tests/test_autodiff.py`.
**Step 2:** run - fails.
**Step 3:** implement `lib/model.xl` with `@export fn block_forward(t: &Tape, x: usize, p: &Params) -> usize` (returns the node index) - or an equivalent decomposition that keeps every op recorded.
**Step 4:** run - OK.
**Step 5:** commit `feat(model): transformer block forward/backward on the tape`.

## Task 7: full GPT training + checkpoint + inference parity

**Files:** create `examples/train_gpt.xl`, extend `tests/test_train.py`, modify `examples/tiny_gpt_infer.py` (accept a trained weights file).

**Step 1 (test first):** in `tests/test_train.py`, a test that runs `train_gpt --steps 200` and asserts (a) the final cross-entropy is lower than the initial one by at least 2x on a repeating 4-token pattern, and (b) the trained weights file is written and reloadable.
**Step 2:** run - fails.
**Step 3:** implement the 2-layer GPT on the tape: token embedding via one-hot matmul (`onehot [S,VOCAB] x Embed [VOCAB,D]`), position embedding the same way, two blocks, `ad_softmax` at the end, cross-entropy as `-sum(onehot_y * log(softmax))` using `ad_mul`/`ad_log`/`ad_sum`. Optimizer: `adamw_step` from Task 4. Save the flat weights (same layout as `tiny_gpt.xl` constants) with file IO.
**Step 4:** run - OK. Then `python examples/tiny_gpt_infer.py --weights <file>` prints a decode.
**Step 5:** commit `feat(examples): train the tiny GPT and decode with the trained weights`.

## Task 8 (optional, only after 7 is green): fused `ad_rmsnorm`

`rmsnorm = x * rsqrt(mean(x^2) + eps) * g`. On the tape without broadcasting this is 3 ops plus a row-broadcast. Add `OP_RMSNORM` with its analytic VJP:
`dx = g * inv * (dy - x * inv^2 * mean(dy * x) / D)`, `dg = dy * x * inv`. Gradcheck it. Only then switch `train_gpt` to rmsnorm so its weights match `tiny_gpt.xl` exactly.

## Task 9: docs and changelog

Update `docs/LANGUAGE.md`? No - this adds no syntax. Add `docs/API.md` entries for `lib/optim.xl` and `lib/model.xl`, a `CHANGELOG.md` line under `Unreleased`, and a short `examples/README.md` paragraph with the exact commands. Commit.

---

## Verification summary

| Level | Command | Expected |
|---|---|---|
| Every new op | `python tests/test_autodiff.py` | gradcheck OK vs finite differences |
| Optimizer | `python tests/test_optim.py` | `|w - 3| < 1e-2` after 200 SGD steps |
| MLP | `python tests/test_train.py` | final loss < 10% of the first |
| Block | `python tests/test_model.py` | per-parameter gradcheck OK |
| GPT | `python tests/test_train.py` | cross-entropy drops >= 2x; checkpoint reloads |
| Inference | `python examples/tiny_gpt_infer.py --weights <file>` | prints a decode |

## Risks / open decisions

- **Stack size:** a 1.5 MB `Tape` local overflows the 1 MB Windows stack; make it static in the driver or raise the stack in the build flags.
- **No batched matmul:** everything is rank-2, so the attention scores are `[S,S]`; heads must be looped, not batched.
- **No transpose op on the tape:** the plan keeps `K^T` as a leaf recomputed outside the tape. If that proves numerically wrong, add `OP_TRANSPOSE` (VJP is a transpose of the adjoint) before touching anything else.
- **Fixed capacity:** `TCAP`/`ADCAP` bound the model size; document the limits in `lib/model.xl` rather than making them dynamic.
- **Numerical parity:** the reference is the `f64` accumulation already used by `tensor_matmul`; compare the trained loss curve against a NumPy re-implementation, not just "it decreased".
