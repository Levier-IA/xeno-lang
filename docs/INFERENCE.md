# Tiny GPT inference demo

This is a deliberately small, deterministic decoder-only Transformer used to
exercise XL's end-to-end inference path. It is not a pretrained language model
and its default synthetic weights do not produce meaningful natural language.

## Architecture

- Vocabulary: 32 token IDs
- Context: 8 positions
- Width: 32, 2 attention heads, 2 decoder blocks
- Learned token and position embeddings
- Pre-norm RMSNorm, causal attention, SwiGLU MLP, residual connections
- Full-sequence prefill that populates caller-owned K/V caches, followed by incremental decode

## Run

From the repository root, with Python 3.10+, NumPy and GCC installed:

```sh
python -m pip install numpy
python examples/tiny_gpt_infer.py --prompt 1,3,7 --steps 5
python tests/test_gpt_forward.py
```

The runner compiles `examples/tiny_gpt.xl` to C99, builds a temporary shared
library, performs prompt prefill in one pass through the exported `forward`
function (which fills the per-layer K/V caches), then generates greedily with
`decode` on the same cache.

For real weights, pass a NumPy `.npy` file containing a contiguous float32
vector of exactly 22,944 values in the documented flat layout. The authoritative
weight count is printed by the script with `--show-layout`. The current model
is a correctness/ABI showcase; it does not yet load Hugging Face checkpoints,
tokenizers, or quantized model formats.

## Correctness contract

`tests/test_gpt_forward.py` compares both the full-prefix `forward` path and
the incremental cached `decode` path against an independent float64 NumPy
implementation at every prefix length from 1 through 8. This catches causal
masking, positional embedding, attention scaling, residual, MLP and cache
indexing regressions.
