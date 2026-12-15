# Hugging Face checkpoint integration: shibatch/tiny1m

This integration targets the immutable Hub revision
`fdacad8ff9dc27bd72c77d3684075a494be1ba11` and its native
`hf/` files: `config.json`, `model.safetensors`, and
`tokenizer.model`. The checkpoint is a compact Llama-family model:
4 layers, width 128, 2 attention heads, head dimension 64, intermediate
width 352, vocabulary 512 and context 256. The Hub model card declares MIT.

## Install and run

Python 3.10+, GCC, and the optional model stack:

```sh
python -m pip install -e '.[huggingface]'
python examples/hf_tiny1m.py --prompt "Tom and Jerry are "
python examples/hf_tiny1m.py --prompt "Once upon a time" --save-weights /tmp/tiny1m-xl.npy
```

The runner downloads the pinned checkpoint through `huggingface_hub`,
validates the architecture, imports the Safetensors tensors by their exact
Llama state-dict names and dimensions, and constructs the XL row-major
weight vector. It loads the checkpoint's SentencePiece model and applies
Llama's BOS convention. No model weights or tokenizer vocabulary are
fabricated or checked into this repository.

## XL weight ABI

The flat float32 vector is laid out as:

1. Token embeddings `[512, 128]`.
2. For each of four layers: input RMSNorm; Q, K, V and O matrices
   `[128, 128]`; post-attention RMSNorm; gate and up matrices
   `[352, 128]`; down matrix `[128, 352]`.
3. Final RMSNorm `[128]`.
4. Untied LM head `[512, 128]`.

All matrices remain in the Hugging Face `[out, in]` row-major orientation.
The importer rejects missing, unexpected, incorrectly shaped or non-finite
tensors instead of silently reshaping them.

## Numerical contract

`examples/llama_tiny1m.xl` implements Llama pre-norm RMSNorm, causal
multi-head attention, half-split RoPE (`rotate_half` convention), SiLU-gated
MLP, residuals and the untied LM head. The reference runner executes the same
token IDs in Transformers/PyTorch and compares the complete final-position
512-logit vector. Default tolerance is `atol=rtol=3e-3`; the report includes
maximum absolute/relative error, cosine similarity and next-token argmax.

The original `examples/hf_tiny1m.py` remains the full-prefill reference.
The separate `examples/llama_tiny1m_kv.xl` kernel exports `forward` and
`decode`. `forward` is the batched prefill: every prompt token goes through
the layers in one causal pass and each layer writes its K/V rows into the
caller-owned `[layers, context, width]` buffers. `decode` then processes one
token at an absolute position and updates the same buffers. Keys are
RoPE-transformed before being cached; values are cached unchanged. The caller
must start at position zero, advance positions monotonically, and keep the
total sequence within the 256-token context. `tests/test_llama_tiny1m_prefill.py`
checks that prefill leaves the same logits and cache entries as sequential
decode, so decode can continue from a prefilled cache.

Run incremental parity and the CPU benchmark with:

```sh
python examples/hf_tiny1m_kv.py --prompt "Tom and Jerry are " --new-tokens 16 --repeats 5
```

The runner compares XL logits against Transformers/PyTorch after the prompt
and after every generated token, checks greedy token agreement, and reports
separate prefill and per-token decode medians. Both prefill numbers are now
batched (XL `forward` vs PyTorch), but the two implementations differ enough
in kernel quality that the prefill number is still informational rather than a
throughput claim; per-token decode latency is the meaningful steady-state
comparison. Timings are informational and hardware-
dependent; CI gates numerical parity, not a speed claim.

### Initial KV-cache result

The first GitHub Actions run passed on 2026-12-15
([run 49426090886](https://github.com/bahira/xeno-lang/actions/runs/49426090886)).
With the pinned checkpoint, prompt `Tom and Jerry are ` (11 tokens), and
8 generated tokens:

- Maximum absolute logit error across the prompt and generated steps:
  `1.001358e-05`.
- Cosine similarity on the prompt's final-position logits: `0.999999940`.
- Greedy sequence: `337, 299, 322, 265, 282, 295, 433, 426`; XL and PyTorch
  agreed at every checked step.
- XL sequential cache-fill prefill: `1.558 ms`; PyTorch batched prefill:
  `1.667 ms`. These prefill paths are not equivalent.
- Median steady-state decode: XL `0.147 ms/token`; PyTorch
  `0.928 ms/token`; observed ratio `6.291x` on that CI runner.

This is an initial measurement from one hosted CI environment, not a
portable performance guarantee. Re-run the benchmark on target hardware
before making deployment decisions.

### Batched-prefill result (local, 2026-12-15)

Same harness after `forward` became the batched prefill, on the developer
laptop (i7-7660U, 2C/4T, Windows; `--new-tokens 8 --repeats 2`):

- `parity=max_abs:1.239777e-05 cosine:1.000000000 argmax:PASS`, `KV CACHE
  PARITY PASS`; greedy sequence `337, 299, 322, 265, 282, 295, 433, 426`,
  identical to the CI run above.
- XL batched prefill: `6.999 ms`; PyTorch batched prompt: `27.615 ms`.
- Decode median: XL `0.880 ms/token`, PyTorch `27.262 ms/token` (ratio
  `30.987x`); P95 XL `1.604 ms`, PyTorch `51.928 ms`; 14 decode steps over
  2 repeats, all at a 19-token context.

The short context flatters XL: PyTorch pays a large per-call overhead there.
This loaded laptop is the same machine whose benchmark ratios move 17-51%
between runs, so treat the ratios as anecdotes, not claims.

### Long-generation stress result

The expanded 192-token test passed on 2026-12-15
([run 49428279339](https://github.com/bahira/xeno-lang/actions/runs/49428279339)).
It generated 192 consecutive tokens after the 11-token prompt, exercising
203 positions of the 256-token context, and compared every next-token logit
vector and greedy token against PyTorch.

- Maximum absolute logit error over the full generation: `2.479553e-05`.
- Cosine similarity on the prompt's final-position logits: `0.999999940`.
- Greedy next-token agreement: all 192 generated tokens.
- XL median decode: `0.128 ms/token` (P95 `0.172 ms`), or
  `7,819.7 tokens/s`.
- PyTorch median decode: `1.000 ms/token` (P95 `1.060 ms`), or
  `999.6 tokens/s`.
- Observed decode ratio: `7.823x` on this hosted runner.
- Measured sample: 573 decode steps per implementation across 3 repeats.

The result supports numerical stability over a much longer autoregressive
run. It remains a single batch-size-1 CPU comparison against the default Transformers CPU attention backend; it is not a comparison against optimized PyTorch backends,
quantized runtimes, or GPU inference.

### Near-context-limit stress result

The CI was then extended to 240 generated tokens, reaching 251 of the
checkpoint's 256 context positions
([run 49428574358](https://github.com/bahira/xeno-lang/actions/runs/49428574358)).
All 240 generated tokens and their per-step logits matched PyTorch. The PyTorch baseline reported its `sdpa` attention implementation.

- Maximum absolute logit error: `2.31266e-05`.
- Cosine similarity on the prompt's final-position logits: `0.999999940`.
- XL median decode: `0.220 ms/token`; P95 `0.295 ms`.
- PyTorch median decode: `0.963 ms/token`; P95 `1.037 ms`.
- XL throughput: `4,553.5 tokens/s`; PyTorch: `1,038.7 tokens/s`.
- Observed ratio: `4.384x`, with 478 decode samples over 2 repeats.

The context buckets expose the expected attention-length cost:

| Cached context | XL median | PyTorch median |
|---|---:|---:|
| 0–63 | 0.161 ms | 0.915 ms |
| 64–127 | 0.196 ms | 0.943 ms |
| 128–191 | 0.240 ms | 0.974 ms |
| 192–255 | 0.281 ms | 1.007 ms |

This shows XL latency increasing as the cache grows, while remaining faster
than this particular PyTorch SDPA CPU baseline. These figures are specific to
the hosted CI runner and should not be generalized to other CPUs or runtimes.

A second run on the final merged revision
([run 49429042150](https://github.com/bahira/xeno-lang/actions/runs/49429042150))
again passed the same 240-token/251-position test using PyTorch SDPA:

- Maximum absolute logit error: `3.051758e-05`; cosine similarity
  `1.000000000`; all 240 greedy tokens matched.
- XL median: `0.183 ms/token` (P95 `0.254 ms`), `5,459.5 tokens/s`.
- PyTorch SDPA median: `1.323 ms/token` (P95 `1.430 ms`),
  `756.0 tokens/s`.
- Observed ratio: `7.222x`.
- Context-bucket medians: XL `0.122 / 0.160 / 0.202 / 0.240 ms`;
  PyTorch `1.292 / 1.305 / 1.331 / 1.351 ms` for the four buckets above.

The two hosted-runner measurements (4.384x and 7.222x) vary substantially,
especially on the PyTorch side. Treat them as CI observations, not a stable
speedup claim. Use pinned hardware, explicit CPU affinity, warmups and more
repetitions for a defensible performance report.

Quantized formats, grouped-query attention and GPU execution remain out of
scope.

### Verified result

The pinned checkpoint passed the GitHub Actions parity job on 2026-12-14
(run [49421123055](https://github.com/bahira/xeno-lang/actions/runs/49421123055)).
For the CI prompt `Tom and Jerry are `, XL and Transformers/PyTorch produced
the same next-token argmax (337). Across all 512 logits:

- Maximum absolute error: `6.91414e-06`.
- Maximum relative error: `0.000446688`.
- Cosine similarity: `0.999999940`.
- Result: `PARITY PASS` at `atol=rtol=3e-3`.

This verifies the pinned checkpoint, tokenizer path, XL C compilation and
full-prefill logits for the tested prompt. It does not claim general model
coverage, incremental KV-cache decoding or GPU execution.

## Tokenizer

The wrapper uses the exact upstream SentencePiece model, with BOS enabled and
EOS disabled for ordinary prompt encoding. `encode` returns the original
token IDs; `decode` delegates to SentencePiece. This keeps tokenization
independent from the XL numerical kernel and makes the same token IDs
available to the PyTorch comparison.
