# Contributing to XL

XL is a small compiler; keep changes small and evidenced.

## Setup

- Python 3.10+ (the compiler is `xlc.py`, single file).
- A C compiler on `PATH` (`gcc` is what the tests and the benchmark use;
  gcc 15.2 MinGW on Windows and gcc on Linux are what CI runs).
- `pip install numpy` for the `lib/xpv4py.py` and `lib/xenopy.py` bindings.

## Build and test

Compile a module (the output is C99, then link it yourself):

```
python xlc.py tests/smoke.xl -o smoke.c --manifest smoke.json
gcc -O3 -mavx2 -mfma -std=c11 -I runtime smoke.c -lm -o smoke
```

Run the suites (this is exactly what CI does, `.github/workflows/ci.yml`):

```
python tests/test_xlc.py
for f in tests/test_generics.py tests/test_simd_codegen.py tests/test_xeno.py tests/test_xenopy.py tests/test_xpv4.py tests/test_xpv4py.py tests/test_tensor.py tests/test_autodiff.py tests/test_gpu_and_simd.py; do python "$f" || exit 1; done
python bench/verify_codex.py
python bench/run_bench.py --trials 3 --rounds 1 --no-native --report bench/build/ci_results.md
```

Also runnable: `tests/test_spear.py`, `tests/test_print.py`,
`tests/test_xenopy.py`, `python -m pytest -q`.

## Rules

- One change, one reason: fix the root cause once in the shared code, not per
  caller (see `docs/DESIGN.md`).
- A new feature comes with its test in `tests/` and, if it is a language
  feature, a section in `docs/LANGUAGE.md`.
- Numbers in docs must come from a run; never edit a measurement by hand.
- Never commit generated artifacts (`build/`, `bench/build/`, `docs/_site/`).
- Everything the compiler accepts must be compiled and executed once before
  you say it works.

## Pull requests

- CI must be green: `CI`, `XENO Synthetic Parity CI`.
- Keep `CHANGELOG.md` updated under `## [Unreleased]` (add the section if it
  does not exist).
- Describe what you verified and what you did not - residual risk included.
