"""Cross-check XL's Adam (examples/train_mlp.xl) against SpearVM's Adam.

Two independent implementations, two languages, the same fixed gradient stream:
the parameter trajectories must agree up to f32 rounding. SpearVM's own Adam is
documented as equivalent to torch.optim.Adam (1e-7 after 50 steps), so this
pins the XL optimizer to a second reference.

    set SPEARVM=<path to a SpearVM checkout>   (default: ../SpearVM)
    python tools/cross_adam.py

Not part of CI: it needs an external checkout and its native kernels.
Measured on 2026-12-15: max abs diff 3.278e-06 after 50 steps (f32 on both sides).
"""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SPEAR = pathlib.Path(os.environ.get("SPEARVM", ROOT.parent / "SpearVM"))
sys.path.insert(0, str(SPEAR))

from spur_math.nn import Adam, SpearMLP  # noqa: E402

IN, H, STEPS, LR = 4, 16, 50, 0.01


def run_xl() -> np.ndarray:
    """Compile tools/cross_adam.xl with the repo's compiler and parse its output."""
    with tempfile.TemporaryDirectory(prefix="xl-cross-adam-") as tmp:
        for f in (ROOT / "lib").glob("*.xl"):
            shutil.copy2(f, tmp)
        shutil.copy2(HERE / "cross_adam.xl", tmp)
        c = os.path.join(tmp, "cross_adam.c")
        exe = os.path.join(tmp, "cross_adam.exe" if os.name == "nt" else "cross_adam")
        subprocess.run([sys.executable, str(ROOT / "xlc.py"), os.path.join(tmp, "cross_adam.xl"), "-o", c], check=True)
        subprocess.run(["gcc", "-std=c11", "-O2", "-I", str(ROOT / "runtime"), c,
                        str(ROOT / "examples" / "driver.c"), "-lm", "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split()
    return np.array([float(x) for x in out], dtype=np.float64).reshape(STEPS, IN * H)


def run_spear() -> np.ndarray:
    """The same 50 steps with SpearVM's Adam on a fixed gradient stream."""
    p = np.array([[0.5 - (i % 5) * 0.1 for i in range(IN * H)]], dtype=np.float32).reshape(IN, H)
    tgt = np.array([[0.07 * (i % 3) + 0.013 for i in range(IN * H)]], dtype=np.float32).reshape(IN, H)
    net = SpearMLP([IN, H, 1], seed=0)
    net.params[0][0][:] = p.T          # SpearVM stores W as [out, in]
    for pair in net.params[1:]:
        for a in pair:
            a[:] = 0.0
    opt = Adam(net, lr=LR)
    gW = 2.0 * (net.params[0][0] - tgt.T)   # fixed stream: no feedback, no chaos
    traj = []
    for _ in range(STEPS):
        opt.step([[gW, np.zeros_like(net.params[0][1])],
                  [np.zeros_like(net.params[1][0]), np.zeros_like(net.params[1][1])]])
        traj.append(net.params[0][0].T.reshape(-1).copy())
    return np.array(traj, dtype=np.float64)


def main() -> int:
    if not (SPEAR / "spur_math").is_dir():
        print(f"no SpearVM checkout at {SPEAR}: set SPEARVM=<path>", file=sys.stderr)
        return 2
    xl, spear = run_xl(), run_spear()
    diff = np.abs(xl - spear).max(axis=1)
    for step in (0, 1, 4, 9, 24, 49):
        print(f"step {step + 1:>2}: max abs diff {diff[step]:.3e}")
    print(f"max over the run: {diff.max():.3e}")
    if not (diff[0] < 1e-6 and diff[-1] < 1e-4):
        print("Adam cross-check: FAIL")
        return 1
    print("Adam cross-check: PASS (same trajectory, f32 rounding only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
