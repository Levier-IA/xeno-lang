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

This is deliberately a full-prefill reference path. Incremental KV-cache
decode, quantized formats, grouped-query attention and GPU execution are not
claimed by this integration. The parity command is the acceptance test: until
it passes in CI on the pinned upstream revision, the model integration must
be treated as experimental rather than verified.

## Tokenizer

The wrapper uses the exact upstream SentencePiece model, with BOS enabled and
EOS disabled for ordinary prompt encoding. `encode` returns the original
token IDs; `decode` delegates to SentencePiece. This keeps tokenization
independent from the XL numerical kernel and makes the same token IDs
available to the PyTorch comparison.
