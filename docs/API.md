# XL library API

Signatures extracted from the sources in `lib/` (`fn` lines, verbatim).
`@export` functions are part of the emitted C ABI (see the JSON manifest that
`xlc --manifest` writes); the others are internal helpers. Semantics are the
one-line summaries below the signature; read the source for the exact bounds.

## `lib/xeno.xl` - XENO codec (fixed shape `N = 32768`)

| Function | Semantics |
|---|---|
| `bf16_pack(out: u16[N], x: f32[N]) -> void` | f32 -> bf16, round-to-nearest-even, NaN quieted, sign kept |
| `bf16_rne(x: f32) -> u32` | the scalar core of the above: bf16 bits of one f32 |
| `bf16_unpack(out: f32[N], q: u16[N]) -> void` | bf16 -> f32 (`bits << 16`); 16 bits/weight, lossless for bf16 |
| `xeno_pack(enc: u8[ENC_N], x: f32[N]) -> void` | 9 bits/weight block format: per block of 8, one bf16 exponent + 1 byte/weight (`sign | 3-bit delta | 4-bit mantissa`) |
| `xeno_unpack(out: f32[N], enc: u8[ENC_N]) -> void` | inverse of `xeno_pack`; error bounded by one ulp of the block max |

`ENC_N = (N / 8) * 9 = 36864` bytes per block of 32768 weights. `xeno_pack`
is lossy; `bf16_*` is the exact path. Python binding: `lib/xenopy.py`
(`encode`, `decode`).

## `lib/xpv4.xl` - exact top-k retrieval (branch and bound)

| Function | Semantics |
|---|---|
| `m61_reduce(x: u64) -> u64` | reduce mod 2^61-1 |
| `m61_mul(a: u64, b: u64) -> u64` | multiply mod 2^61-1 |
| `m61_hash(x: u64) -> u64` | M61-based hash |
| `hamming64_sketch(out: u64[HW], in: f32[HN]) -> u32` | sign-bit Hamming sketch of 32768 f32 into 512 u64 words |
| `hamming_dist64(a: u64[HW], b: u64[HW]) -> u32` | Hamming distance between sketches |
| `xpv4_page_bounds(lo: f32[PAGES][D], hi: f32[PAGES][D], db: f32[ROWS][D]) -> void` | per-page `[L, U]` box of a flat row-major database |
| `xpv4_topk_prepared(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D], lo: f32[PAGES][D], hi: f32[PAGES][D]) -> void` | exact top-k over precomputed page bounds (Hölder bound prunes pages; survivors reranked in f32) |
| `xpv4_topk_bb(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D]) -> void` | same, computing the bounds first |
| `xpv4_reorder(db_out: f32[ROWS][D], order: i32[ROWS], db_in: f32[ROWS][D]) -> void` | apply a permutation to the database (locality reorder) |
| `xpv4_topk_bb_mapped(idx: i32[K], score: f32[K], visited: i32[1], db: f32[ROWS][D], query: f32[D], order: i32[ROWS]) -> void` | top-k in reordered space, indices mapped back through `order` |

Shapes are compile-time constants at the top of the file (`D`, `ROWS`,
`PAGES`, `K`); the Python binding `lib/xpv4py.py` substitutes them and caches
the compiled shared library on disk. Internal: `topk_insert` (descending
top-K, same ties as the C reference), `page_bounds` (per-page AABB) and
`page_ub` (the f64 Hölder upper bound).

## `lib/tensor.xl` - tensor ops

| Function | Semantics |
|---|---|
| `tensor_init(t: &Tensor, rows: usize, cols: usize) -> bool` | set the shape of a `Tensor` (fixed capacity `TCAP = 256` elements) |
| `tensor_add / tensor_mul (out, a, b) -> bool` | elementwise, shapes must match |
| `tensor_scale(out, a, s) -> bool` | multiply by a scalar |
| `tensor_relu(out, a) -> bool` | ReLU |
| `tensor_sum / tensor_max / tensor_mean(t) -> f32` | reductions |
| `tensor_matmul(out, a, b) -> bool` | 2-D matrix product, shape-checked |
| `tensor_softmax(out, a) -> bool` | row-wise softmax |

The shape-generic core (`fn tadd<S: usize>`, `tadd_row<M, N>`, `tmatmul<M, K, N>`, ...)
monomorphizes per shape; the `@export` wrappers at the bottom (`add8`, `sum32`,
`matmul` with `[3][5] = [3][4] x [4][5]`, ...) are the fixed-shape entry points.
Internal: `tensor_same(a, b)` is the shape-equality test every checked op uses.

## `lib/autodiff.xl` - reverse-mode AD

Tape of fixed capacity `ADCAP = 64` nodes. Ops: `OP_LEAF`, `OP_ADD`, `OP_MUL`,
`OP_MATMUL`, `OP_SUM`, `OP_RELU`, `OP_SOFTMAX`.

| Function | Semantics |
|---|---|
| `tape_init(t: &Tape) -> void` | reset the tape |
| `ad_leaf(t, x: &Tensor) -> usize` | push a leaf; returns its node id |
| `ad_add / ad_mul / ad_matmul (t, a, b) -> usize` | push a binary op node |
| `ad_sum / ad_relu / ad_softmax (t, a) -> usize` | push a unary op node |
| `ad_backward(t) -> void` | reverse sweep, accumulating gradients on the tape |
| `ad_value(t, i, out: &Tensor) -> bool` | copy the forward value of node `i` |
| `ad_grad(t, i, out: &Tensor) -> bool` | copy the gradient of node `i` |

A push that does not fit returns `ADNONE` (`4294967295`), never a valid index.
Internally `tape_push` appends a node and `ad_backward_node` propagates one
node's adjoint during the sweep; `ad_backward` walks the tape with it.

## `lib/spear.xl` - SuperSpear primitives (shape-generic)

| Function | Semantics |
|---|---|
| `spear_softmax<S: usize>(x: f32[S], out: f32[S]) -> void` | numerically stable softmax |
| `spear_logsumexp<S: usize>(x: f32[S]) -> f32` | log-sum-exp |
| `spear_pareto_exp<S: usize>(x: f32[S], out: f32[S]) -> void` | Pareto-tail exponential |

`lib/spear_bench.xl` wraps them at `W = 1024` / `N = 65536` for the benchmark.

## `libxl` - the versioned runtime library

`lib/xl.h` (whole API of `runtime/xl_runtime.h`, header-only) plus
`XL_VERSION_MAJOR/MINOR/PATCH`, `XL_VERSION`, `XL_VERSION_STRING "1.4.2"`,
`xl_version()` and `xl_version_string()`. Static archive: `python lib/build_libxl.py`
-> `lib/build/libxl.a`.

## Caveats

- Extracted from the `fn` lines on 2026-12-14, re-audited against `lib/*.xl` on
  2026-12-15 (every function is named or covered by a section note); the
  one-line semantics are a reading of each source file, not a test per function
  (the tests in `tests/` cover the exported ones).
- `lib/xpv4.xl` and `lib/xeno.xl` have fixed compile-time shapes: changing
  `D`/`ROWS`/`K`/`N` means editing the constants (the Python bindings do it
  programmatically).
