#!/usr/bin/env python3
"""Render the showcase charts as PNG (the SVG versions do not display on PyPI).

    python bench/showcase_png.py

Same data as bench/showcase_charts.py: docs/RESULTS_50.md, parsed by the same
function, no hand-written number. Needs matplotlib (dev-only dependency).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from showcase_charts import SHOWCASE, fmt, parse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "showcase")
COLS = ["XL", "C -O2", "C equal flags", "C++", "C native"]
BG, FG, DIM, ACCENT = "#0d1117", "#e6edf3", "#8b949e", "#58a6ff"


def main() -> int:
    rows = parse()
    for kernel, tagline in SHOWCASE:
        row = rows[kernel]
        vals = [(c, row["ns"][c]) for c in COLS if row["ns"][c] > 0]
        fig, ax = plt.subplots(figsize=(9.6, 1.2 + 0.64 * len(vals) + 0.7), dpi=150)
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        names = [n for n, _ in vals][::-1]
        vals_ns = [v for _, v in vals][::-1]
        colors = [ACCENT if n == "XL" else DIM for n in names]
        bars = ax.barh(names, vals_ns, color=colors, height=0.55)
        ax.set_xscale("log")
        for b, v in zip(bars, vals_ns):
            ax.text(v * 1.05, b.get_y() + b.get_height() / 2, fmt(v), va="center",
                    color=FG, fontsize=9, family="monospace")
        ax.set_title(f"{kernel} - XL vs the C baselines\n{tagline}", color=FG,
                     loc="left", fontsize=12, pad=12)
        ax.tick_params(colors=FG, labelsize=9)
        for s in ax.spines.values():
            s.set_color("#30363d")
        ax.grid(axis="x", color="#21262d", linewidth=0.6)
        ax.set_xlabel("ns - lower is better - log scale - median of 5 trials, min across 3 rounds",
                      color=DIM, fontsize=8, loc="left")
        p = os.path.join(OUT, kernel + ".png")
        fig.savefig(p, facecolor=BG, bbox_inches="tight")
        plt.close(fig)
        assert os.path.getsize(p) > 0
        print(f"{kernel}.png: {os.path.getsize(p) // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
