#!/usr/bin/env python3
"""Generate the README showcase assets: terminal cards (PNG) and an animated GIF.

Every line rendered here is real output: the script runs the examples and draws
what they printed. Run: python tools/make_showcase.py
Outputs (docs/assets/showcase/): autodiff.gif, xeno.png
"""
import os
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "assets", "showcase")
FONT_PATH = "C:/Windows/Fonts/consola.ttf" if os.name == "nt" else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FS = 15          # font size
LH = 20          # line height
PAD = 16         # inner padding
BAR = 30         # title bar height

BG, BAR_BG, BORDER = "#0d1117", "#161b22", "#30363d"
TXT, DIM, GREEN, BLUE = "#c9d1d9", "#8b949e", "#7ee787", "#79c0ff"


def run_example(name: str) -> list[str]:
    r = subprocess.run([sys.executable, os.path.join(ROOT, "examples", "build.py"), name],
                       cwd=ROOT, capture_output=True, text=True, check=True)
    lines = []
    for ln in r.stdout.splitlines():
        m = re.match(r"xlc: .*[\\/]examples[\\/](\S+) -> (\S+) \((\d+) exported kernels\)", ln)
        lines.append(f"xlc: {m.group(1)} -> {os.path.basename(m.group(2))} ({m.group(3)} exported kernels)"
                     if m else ln)
    return lines


def font() -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, FS)


def segments_of(lines: list[str], cmd: str) -> list[list[tuple[str, str]]]:
    """Each terminal line as (text, color) segments: the prompt line, then output."""
    segs = [[("~/xeno-lang $ ", GREEN), (cmd, TXT)]]
    for ln in lines:
        segs.append([(ln, TXT)])
    return segs


def render(segs: list[list[tuple[str, str]]], typed: int | None = None, shown: int | None = None) -> Image.Image:
    """One frame. `typed` = chars of the command revealed, `shown` = output lines revealed."""
    f = font()
    adv = f.getlength("M")
    full = [sum(len(s) for s, _ in line) for line in segs]
    cols = max(full) + 1
    # the canvas is always the full card so every GIF frame has the same size
    n_lines = len(segs)
    w = int(cols * adv) + 2 * PAD
    h = BAR + PAD + n_lines * LH + PAD

    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=BORDER)
    d.rectangle([1, 1, w - 2, BAR], fill=BAR_BG)
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([12 + i * 20, 10, 22 + i * 20, 20], fill=c)

    x, y = PAD, BAR + PAD // 2
    for li, line in enumerate(segs):
        if li > 0 and shown is not None and li > shown:
            break
        remaining = typed if li == 0 else None  # `typed` only truncates the command line
        for text, color in line:
            if remaining is not None:
                if remaining <= 0:
                    break
                text = text[:remaining]
                remaining -= len(text)
            d.text((x, y), text, font=f, fill=color)
            x += adv * len(text)
        x = PAD
        y += LH
    return img


def main() -> int:
    os.makedirs(OUT, exist_ok=True)

    # --- static card: XENO codec round trip
    xeno = render(segments_of(run_example("xeno_demo"), "python examples/build.py xeno_demo"))
    xeno.save(os.path.join(OUT, "xeno.png"))

    # --- animated GIF: typing the command, then the autodiff output streaming
    cmd = "python examples/build.py autodiff_demo"
    segs = segments_of(run_example("autodiff_demo"), cmd)
    total = sum(len(t) for t, _ in segs[0])  # the prompt counts in `typed`
    frames, durations = [], []
    for n in range(2, total + 1, 2):
        frames.append(render(segs, typed=n, shown=0))
        durations.append(40)
    for n in range(1, len(segs)):
        frames.append(render(segs, typed=total, shown=n))
        durations.append(140)
    durations[-1] = 2400  # hold the finished run before the loop
    gif = os.path.join(OUT, "autodiff.gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)

    for f in ("xeno.png", "autodiff.gif"):
        p = os.path.join(OUT, f)
        assert os.path.getsize(p) > 0, p
        print(f"{f}: {os.path.getsize(p) // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
