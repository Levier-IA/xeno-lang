#!/usr/bin/env python3
"""Batched prefill vs sequential KV-cache fill for the XL tiny1m Llama.

forward() must fill the K/V cache exactly like a sequence of decode() calls and
leave the same logits, so decode can continue from a prefilled cache.
"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

SEQ, D, FF, VOCAB, LAYERS = 256, 128, 352, 512, 4
EMB = VOCAB * D
BASE = EMB
LAYER_W = 2 * D + 4 * D * D + 2 * FF * D + D * FF
NORM = BASE + LAYERS * LAYER_W
LM = NORM + D
WT = LM + VOCAB * D

# a spread of prefix lengths: tiny, odd, power of two, and the full context
LENGTHS = [1, 2, 3, 5, 17, 64, 128, 255]

DRIVER = r"""
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "out.c"

static float max_diff(const float *a, const float *b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

int main(void) {
    static float w[WT];
    static size_t tokens[SEQ];
    static float pkc[LAYERS][SEQ][D], pvc[LAYERS][SEQ][D];
    static float dkc[LAYERS][SEQ][D], dvc[LAYERS][SEQ][D];
    static const size_t lengths[] = {LENGTHS};
    for (int i = 0; i < WT; ++i) w[i] = sinf((float)i * 0.017f) * 0.3f;
    for (int s = 0; s < SEQ; ++s) tokens[s] = (size_t)((s * 7 + 3) % VOCAB);

    for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); ++li) {
        size_t length = lengths[li];
        float prefill[VOCAB], decode[VOCAB];
        memset(pkc, 0, sizeof(pkc)); memset(pvc, 0, sizeof(pvc));
        memset(dkc, 0, sizeof(dkc)); memset(dvc, 0, sizeof(dvc));
        xl_forward(prefill, tokens, length, w, &pkc[0][0][0], &pvc[0][0][0]);
        for (size_t pos = 0; pos < length; ++pos)
            xl_decode(decode, tokens[pos], pos, w, &dkc[0][0][0], &dvc[0][0][0]);

        float dlog = max_diff(prefill, decode, VOCAB);
        float dkcache = max_diff(&pkc[0][0][0], &dkc[0][0][0], LAYERS * SEQ * D);
        float dvcache = max_diff(&pvc[0][0][0], &dvc[0][0][0], LAYERS * SEQ * D);

        float next = 0.0f;
        if (length < SEQ) {
            float np[VOCAB], nd[VOCAB];
            xl_decode(np, tokens[length], length, w, &pkc[0][0][0], &pvc[0][0][0]);
            xl_decode(nd, tokens[length], length, w, &dkc[0][0][0], &dvc[0][0][0]);
            next = max_diff(np, nd, VOCAB);
        }
        printf("%zu %.9g %.9g %.9g %.9g\n", length, dlog, dkcache, dvcache, next);
    }
    return 0;
}
"""


class TestTiny1mPrefill(unittest.TestCase):
    def test_prefill_matches_sequential_decode(self):
        src_path = os.path.join(ROOT, "examples", "llama_tiny1m_kv.xl")
        with open(src_path, encoding="utf-8") as fh:
            code, manifest = xlc.compile_source(fh.read())

        self.assertEqual([m["name"] for m in manifest], ["forward", "decode"])
        self.assertEqual([a["name"] for a in manifest[0]["args"]],
                         ["logits", "tokens", "length", "w", "k_cache", "v_cache"])

        lengths_def = ",".join(str(n) for n in LENGTHS)
        defs = (f"-DSEQ={SEQ} -DD={D} -DFF={FF} -DVOCAB={VOCAB} -DLAYERS={LAYERS} "
                f"-DWT={WT} -DLENGTHS={lengths_def}")
        with tempfile.TemporaryDirectory() as d:
            c_path = os.path.join(d, "out.c")
            drv = os.path.join(d, "drv.c")
            exe = os.path.join(d, "drv.exe" if os.name == "nt" else "drv")
            with open(c_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            with open(drv, "w", encoding="utf-8") as fh:
                fh.write(DRIVER)
            cmd = ["gcc", "-O2", "-std=c11", "-I", os.path.join(ROOT, "runtime")] + \
                defs.split() + [drv, "-lm", "-o", exe]
            built = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([exe], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)
            rows = {}
            for line in ran.stdout.splitlines():
                parts = line.split()
                rows[int(parts[0])] = [float(v) for v in parts[1:]]

        # Same arithmetic order per token in both paths, so the cache is exact
        # and the logits agree to float noise at worst.
        for length in LENGTHS:
            dlog, dkcache, dvcache, next_d = rows[length]
            self.assertLess(dlog, 1e-4, f"logits differ at prefix {length}")
            self.assertLess(dkcache, 1e-6, f"K cache differs at prefix {length}")
            self.assertLess(dvcache, 1e-6, f"V cache differs at prefix {length}")
            if length < SEQ:
                self.assertLess(next_d, 1e-4, f"continuation differs after prefix {length}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
