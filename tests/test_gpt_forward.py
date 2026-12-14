#!/usr/bin/env python3
"""Forward-pass parity for examples/tiny_gpt.xl against a numpy reference.

Compiles the XL GPT forward pass, runs it through the emitted C on
deterministic weights, and compares the 32 logits with a numpy implementation
of the same math (float64 reference, so the check is on the algorithm, not on
float rounding). Also checks that the argmax token agrees.

Run: python tests/test_gpt_forward.py
"""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SEQ, D, HEADS, HD, FF, VOCAB, LAYERS = 8, 32, 2, 16, 64, 32, 2
EMB = VOCAB * D
LAYER_W = D + 4 * D * D + D + 2 * D * FF + FF * D
NORM = EMB + LAYERS * LAYER_W
LM = NORM + D
WT = LM + VOCAB * D


def make_weights():
    i = np.arange(WT, dtype=np.float32)
    return np.sin(i * np.float32(0.017)) * np.float32(0.3)


def reference(w64, tokens):
    W = w64
    h = np.stack([W[tokens[s] * D:(tokens[s] + 1) * D] for s in range(SEQ)])

    def rmsnorm(x, goff):
        rs = np.sqrt((x * x).sum(axis=-1, keepdims=True) / D + 1e-6)
        return x / rs * W[goff:goff + D]

    def matvec(off, x, M, N):
        return (W[off:off + M * N].reshape(M, N) @ x.T).T

    for layer in range(LAYERS):
        b = EMB + layer * LAYER_W
        qoff, koff, voff, ooff = b + D, b + D + D * D, b + D + 2 * D * D, b + D + 3 * D * D
        r2 = ooff + D * D
        goff = r2 + D
        uoff = goff + D * FF
        doff = uoff + D * FF

        n = rmsnorm(h, b)
        q, k, v = matvec(qoff, n, D, D), matvec(koff, n, D, D), matvec(voff, n, D, D)

        a = np.zeros_like(q)
        for hh in range(HEADS):
            ho = hh * HD
            qh, kh, vh = q[:, ho:ho + HD], k[:, ho:ho + HD], v[:, ho:ho + HD]
            s = qh @ kh.T * (1.0 / HD)
            s[np.triu_indices(SEQ, 1)] = -np.inf
            s = s - s.max(axis=1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(axis=1, keepdims=True)
            a[:, ho:ho + HD] = p @ vh

        h = h + matvec(ooff, a, D, D)
        n2 = rmsnorm(h, r2)
        g = matvec(goff, n2, FF, D)
        u = matvec(uoff, n2, FF, D)
        g = g / (1.0 + np.exp(-g)) * u
        h = h + matvec(doff, g, D, FF)

    hn = rmsnorm(h, NORM)
    return matvec(LM, hn[-1], VOCAB, D)


class TestGptForward(unittest.TestCase):
    def test_logits_match_numpy(self):
        src_path = os.path.join(ROOT, "examples", "tiny_gpt.xl")
        with open(src_path, encoding="utf-8") as fh:
            code, manifest = xlc.compile_source(fh.read())
        self.assertEqual([m["name"] for m in manifest], ["forward"])
        lens = {a["name"]: a["len"] for a in manifest[0]["args"]}
        self.assertEqual(lens, {"logits": VOCAB, "tokens": SEQ, "w": WT})

        driver = r"""
#include <stdio.h>
#include <math.h>
#include "out.c"
int main(void) {
  static float w[WT];
  static size_t tokens[SEQ];
  for (int i = 0; i < WT; ++i) w[i] = sinf((float)i * 0.017f) * 0.3f;
  for (int s = 0; s < SEQ; ++s) tokens[s] = (size_t)((s * 7 + 3) % VOCAB);
  float logits[VOCAB];
  xl_forward(logits, tokens, w);
  for (int v = 0; v < VOCAB; ++v) printf("%.9g\n", logits[v]);
  return 0;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c_path = os.path.join(d, "out.c")
            drv = os.path.join(d, "drv.c")
            exe = os.path.join(d, "drv.exe" if os.name == "nt" else "drv")
            open(c_path, "w", encoding="utf-8").write(code)
            open(drv, "w", encoding="utf-8").write(driver)
            cmd = ["gcc", "-O2", "-std=c11", "-I", os.path.join(ROOT, "runtime"),
                   f"-DWT={WT}", f"-DSEQ={SEQ}", f"-DVOCAB={VOCAB}", drv, "-lm", "-o", exe]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = np.array([float(v) for v in r.stdout.split()], dtype=np.float64)

        w = make_weights()
        tokens = [(s * 7 + 3) % VOCAB for s in range(SEQ)]
        ref = reference(w.astype(np.float64), tokens)

        scale = max(1.0, float(np.abs(ref).max()))
        max_diff = float(np.abs(got - ref).max())
        self.assertLess(max_diff, 1e-3 * scale, f"max |xl - numpy| = {max_diff:.3e}")
        self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))
        self.assertFalse(np.any(np.isnan(got)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
