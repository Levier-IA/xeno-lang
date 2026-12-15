#!/usr/bin/env python3
"""Benchmark XL incremental Llama KV-cache decoding against CPU PyTorch."""
from __future__ import annotations

import argparse
import ctypes
import inspect
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import xlc  # noqa: E402

REPO_ID = "shibatch/tiny1m"
REVISION = "fdacad8ff9dc27bd72c77d3684075a494be1ba11"
SEQ, D, VOCAB, LAYERS = 256, 128, 512, 4
FLOAT_P = ctypes.POINTER(ctypes.c_float)
SIZE_T = ctypes.c_size_t


def load_assets(cache_dir: Path):
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file
    import sentencepiece as spm

    config = Path(hf_hub_download(REPO_ID, "hf/config.json", revision=REVISION, cache_dir=cache_dir))
    weights_path = Path(hf_hub_download(REPO_ID, "hf/model.safetensors", revision=REVISION, cache_dir=cache_dir))
    tokenizer_path = Path(hf_hub_download(REPO_ID, "hf/tokenizer.model", revision=REVISION, cache_dir=cache_dir))
    import json
    cfg = json.loads(config.read_text(encoding="utf-8"))
    expected = {"hidden_size": 128, "num_hidden_layers": 4, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 512,
                "max_position_embeddings": 256, "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0}
    for key, value in expected.items():
        # LlamaConfig's documented default is 10000 when rope_theta is omitted.
        actual = cfg.get(key, 10000.0 if key == "rope_theta" else None)
        if actual != value:
            raise ValueError(f"unexpected config {key}: {actual!r} != {value!r}")
    state = load_file(str(weights_path))
    expected_keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        expected_keys.update({
            p + "input_layernorm.weight", p + "self_attn.q_proj.weight",
            p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight",
            p + "self_attn.o_proj.weight", p + "post_attention_layernorm.weight",
            p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight",
            p + "mlp.down_proj.weight",
        })
    missing, unexpected = sorted(expected_keys - set(state)), sorted(set(state) - expected_keys)
    if missing or unexpected:
        raise ValueError(f"checkpoint tensor keys mismatch; missing={missing}, unexpected={unexpected}")
    pieces = []

    def add(name, shape):
        a = np.asarray(state[name], dtype=np.float32)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"invalid checkpoint tensor {name}: shape={a.shape}")
        pieces.append(np.ascontiguousarray(a).reshape(-1))

    add("model.embed_tokens.weight", (VOCAB, D))
    ff = int(cfg["intermediate_size"])
    layer_w = 2 * D + 4 * D * D + 2 * ff * D + D * ff
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        add(p + "input_layernorm.weight", (D,))
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add(p + f"self_attn.{name}.weight", (D, D))
        add(p + "post_attention_layernorm.weight", (D,))
        add(p + "mlp.gate_proj.weight", (ff, D))
        add(p + "mlp.up_proj.weight", (ff, D))
        add(p + "mlp.down_proj.weight", (D, ff))
    add("model.norm.weight", (D,))
    add("lm_head.weight", (VOCAB, D))
    weights = np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    return cfg, weights, tokenizer, layer_w, ff


def build_decoder(tmp: str):
    source = ROOT / "examples" / "llama_tiny1m_kv.xl"
    generated, manifest = xlc.compile_source(source.read_text(encoding="utf-8"))
    names = [fn["name"] for fn in manifest]
    if names != ["forward", "decode"]:
        raise RuntimeError(f"unexpected XL export manifest: {names}")
    c_path = os.path.join(tmp, "llama_tiny1m_kv.c")
    lib_path = os.path.join(tmp, "libllama_tiny1m_kv.so")
    Path(c_path).write_text(generated, encoding="utf-8")
    cmd = ["gcc", "-O3", "-march=native", "-std=c11", "-shared", "-fPIC",
           "-I", str(ROOT / "runtime"), c_path, "-lm", "-o", lib_path]
    built = subprocess.run(cmd, capture_output=True, text=True)
    if built.returncode:
        raise RuntimeError(built.stderr)
    lib = ctypes.CDLL(lib_path)
    forward = lib.xl_forward
    forward.argtypes = [FLOAT_P, ctypes.POINTER(SIZE_T), SIZE_T, FLOAT_P, FLOAT_P, FLOAT_P]
    forward.restype = None
    decode = lib.xl_decode
    decode.argtypes = [FLOAT_P, SIZE_T, SIZE_T, FLOAT_P, FLOAT_P, FLOAT_P]
    decode.restype = None
    return lib, forward, decode


def new_cache():
    shape = (LAYERS, SEQ, D)
    return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)


def xl_step(decode, token, pos, weights, kc, vc, logits):
    decode(logits.ctypes.data_as(FLOAT_P), int(token), int(pos),
           weights.ctypes.data_as(FLOAT_P),
           kc.ctypes.data_as(FLOAT_P), vc.ctypes.data_as(FLOAT_P))


def xl_prefill(forward, tokens, weights, kc, vc, logits):
    ids = np.asarray(tokens, dtype=np.uintp)
    forward(logits.ctypes.data_as(FLOAT_P),
            ids.ctypes.data_as(ctypes.POINTER(SIZE_T)), len(tokens),
            weights.ctypes.data_as(FLOAT_P),
            kc.ctypes.data_as(FLOAT_P), vc.ctypes.data_as(FLOAT_P))


def torch_model():
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID, subfolder="hf", revision=REVISION, dtype=torch.float32,
    ).to("cpu")
    model.eval()
    print(f"torch_attention_implementation={getattr(model.config, '_attn_implementation', 'unknown')}")
    cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return torch, model, cache_arg


def output_cache(output):
    if hasattr(output, "cache") and output.cache is not None:
        return output.cache
    return output.past_key_values


def median_ms(samples):
    return statistics.median(samples) * 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", default="Tom and Jerry are ")
    ap.add_argument("--new-tokens", type=int, default=16)
    ap.add_argument("--prompt-repeat", type=int, default=1,
                    help="repeat the prompt N times to test longer prefill/context")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "xeno-hf")
    ap.add_argument("--atol", type=float, default=3e-3)
    ap.add_argument("--rtol", type=float, default=3e-3)
    args = ap.parse_args()
    if args.new_tokens < 0 or args.repeats < 1 or args.prompt_repeat < 1:
        ap.error("--new-tokens must be >= 0, --prompt-repeat >= 1 and --repeats >= 1")

    cfg, weights, tokenizer, layer_w, ff = load_assets(args.cache_dir)
    prompt_text = " ".join([args.prompt.strip()] * args.prompt_repeat)
    token_ids = list(tokenizer.encode(prompt_text, out_type=int, add_bos=True, add_eos=False))
    if not token_ids or len(token_ids) + args.new_tokens > SEQ:
        ap.error(f"prompt + generated tokens must fit the {SEQ}-token context")
    torch, model, cache_arg = torch_model()
    ids = torch.tensor([token_ids], dtype=torch.long)

    # the loaded shared library cannot be deleted on Windows; the .so is reloaded
    # from a fresh directory on every run, so leaving it in temp is harmless
    with tempfile.TemporaryDirectory(prefix="xl-tiny1m-kv-", ignore_cleanup_errors=True) as tmp:
        _lib, forward, decode = build_decoder(tmp)

        # Correctness: one batched pass prefills logits and the K/V cache.
        kc, vc = new_cache()
        xl_logits = np.zeros(VOCAB, dtype=np.float32)
        t0 = time.perf_counter()
        xl_prefill(forward, token_ids, weights, kc, vc, xl_logits)
        xl_prefill_s = time.perf_counter() - t0

        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(input_ids=ids, use_cache=True)
            torch_prefill_s = time.perf_counter() - t0
            torch_logits = out.logits[0, -1].cpu().numpy()
            past = output_cache(out)

        np.testing.assert_allclose(xl_logits, torch_logits, atol=args.atol, rtol=args.rtol)
        if int(xl_logits.argmax()) != int(torch_logits.argmax()):
            raise AssertionError("XL and PyTorch next-token argmax differ after prompt")
        max_abs = float(np.max(np.abs(xl_logits.astype(np.float64) - torch_logits.astype(np.float64))))
        cosine = float(np.dot(xl_logits, torch_logits) /
                       (np.linalg.norm(xl_logits) * np.linalg.norm(torch_logits) + 1e-30))

        xl_decode_times, torch_decode_times = [], []
        generated = []
        current_xl = xl_logits.copy()
        current_torch = torch_logits.copy()
        for step in range(args.new_tokens):
            token_xl = int(np.argmax(current_xl))
            token_torch = int(np.argmax(current_torch))
            if token_xl != token_torch:
                raise AssertionError(f"greedy token mismatch at generation step {step}: {token_xl} != {token_torch}")
            generated.append(token_xl)
            pos = len(token_ids) + step
            if step + 1 == args.new_tokens:
                break
            # Advance both caches with the token just selected.
            t0 = time.perf_counter()
            xl_step(decode, token_xl, pos, weights, kc, vc, current_xl)
            xl_decode_times.append(time.perf_counter() - t0)
            with torch.inference_mode():
                t0 = time.perf_counter()
                tout = model(input_ids=torch.tensor([[token_torch]], dtype=torch.long),
                              use_cache=True, **{cache_arg: past})
                torch_decode_times.append(time.perf_counter() - t0)
                current_torch = tout.logits[0, -1].cpu().numpy()
                past = output_cache(tout)
            np.testing.assert_allclose(current_xl, current_torch, atol=args.atol, rtol=args.rtol)
            max_abs = max(max_abs, float(np.max(np.abs(current_xl.astype(np.float64) -
                                                        current_torch.astype(np.float64)))))

    # Repeated timing: separate prefill and steady-state one-token decode.
    xl_pre, torch_pre, xl_dec, torch_dec = [], [], [], []
    xl_by_context, torch_by_context = {}, {}
    for _ in range(args.repeats):
        kc, vc = new_cache()
        logits = np.zeros(VOCAB, dtype=np.float32)
        t0 = time.perf_counter()
        xl_prefill(forward, token_ids, weights, kc, vc, logits)
        xl_pre.append(time.perf_counter() - t0)

        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(input_ids=ids, use_cache=True)
            torch_pre.append(time.perf_counter() - t0)
            past = output_cache(out)
            token = int(out.logits[0, -1].argmax())
            for step in range(max(0, args.new_tokens - 1)):
                pos = len(token_ids) + step
                t0 = time.perf_counter()
                out = model(input_ids=torch.tensor([[token]], dtype=torch.long),
                            use_cache=True, **{cache_arg: past})
                elapsed = time.perf_counter() - t0
                torch_dec.append(elapsed)
                torch_by_context.setdefault((pos // 64) * 64, []).append(elapsed)
                past = output_cache(out)
                token = int(out.logits[0, -1].argmax())

        if args.new_tokens > 1:
            for step in range(args.new_tokens - 1):
                pos = len(token_ids) + step
                token = int(np.argmax(logits))
                t0 = time.perf_counter()
                xl_step(decode, token, pos, weights, kc, vc, logits)
                elapsed = time.perf_counter() - t0
                xl_dec.append(elapsed)
                xl_by_context.setdefault((pos // 64) * 64, []).append(elapsed)

    print(f"checkpoint={REPO_ID}@{REVISION}")
    print(f"prompt_tokens={len(token_ids)} generated_tokens={len(generated)}")
    print(f"context_tokens={len(token_ids) + len(generated)}")
    print(f"greedy_tokens={generated}")
    print(f"parity=max_abs:{max_abs:.7g} cosine:{cosine:.9f} argmax:PASS")
    print(f"XL prefill (batched forward):       {median_ms(xl_pre):.3f} ms")
    print(f"PyTorch prefill (batched prompt):    {median_ms(torch_pre):.3f} ms")
    if xl_dec and torch_dec:
        xl_ms, torch_ms = median_ms(xl_dec), median_ms(torch_dec)
        xl_p95 = float(np.percentile(np.asarray(xl_dec) * 1000.0, 95))
        torch_p95 = float(np.percentile(np.asarray(torch_dec) * 1000.0, 95))
        n_decode = len(xl_dec)
        print(f"XL decode median:                    {xl_ms:.3f} ms/token")
        print(f"PyTorch decode median:               {torch_ms:.3f} ms/token")
        print(f"XL decode p95:                       {xl_p95:.3f} ms/token")
        print(f"PyTorch decode p95:                  {torch_p95:.3f} ms/token")
        print(f"XL decode throughput:                {1000.0 / xl_ms:.1f} tokens/s")
        print(f"PyTorch decode throughput:           {1000.0 / torch_ms:.1f} tokens/s")
        print(f"decode speed ratio (PyTorch/XL):      {torch_ms / xl_ms:.3f}x")
        print(f"measured decode steps:               {n_decode} ({args.repeats} repeats)")
        print("decode latency by cached-context bucket (median ms/token):")
        for bucket in sorted(set(xl_by_context) | set(torch_by_context)):
            xl_bucket = median_ms(xl_by_context.get(bucket, [])) if xl_by_context.get(bucket) else float("nan")
            torch_bucket = median_ms(torch_by_context.get(bucket, [])) if torch_by_context.get(bucket) else float("nan")
            print(f"  context {bucket:3d}-{bucket + 63:3d}: XL {xl_bucket:.3f} ms | PyTorch {torch_bucket:.3f} ms")
    print("KV CACHE PARITY PASS")


if __name__ == "__main__":
    main()
