# Test matrix - v1.0

Run on 2026-12-14, Windows 10, Python 3.10.4, gcc 15.2 (MinGW-w64),
i7-7660U. Full log: `%TEMP%\opencode\xl-v1\tests.log` (session machine).

## Matrix

| Suite | Command | Result | Wall time |
|---|---|---|---|
| Compiler | `python tests/test_xlc.py` | **59 tests OK** | 302 s |
| Generics | `python tests/test_generics.py` | **15 tests OK** | 12 s |
| Tensor | `python tests/test_tensor.py` | OK | - |
| Autodiff | `python tests/test_autodiff.py` | OK | - |
| XENO codec | `python tests/test_xeno.py` | OK | - |
| XENO codec binding | `python tests/test_xenopy.py` | **9 tests OK** | 0.07 s |
| XPv4 | `python tests/test_xpv4.py` | OK | - |
| XPv4 binding | `python tests/test_xpv4py.py` | **3 tests OK** | 2.3 s |
| Spear | `python tests/test_spear.py` | OK | - |
| Print | `python tests/test_print.py` | OK | - |
| GPU/SIMD targets | `python tests/test_gpu_and_simd.py` | **3 tests OK** | 3 s |
| SIMD codegen | `python tests/test_simd_codegen.py` | **11 tests OK** | 30 s |
| GPT forward vs numpy | `python tests/test_gpt_forward.py` | **OK** (logits within 1e-3 rel, argmax equal) | 4.6 s |
| Codex claims | `python bench/verify_codex.py` | exit 0 (all checks pass) | - |
| Bench parity | `python bench/run_bench.py --trials 1` | **0 parity failures**, 71/73 wins vs C -O2, geomean 6.44x | - |

## Failures

None. No test needed a fix in this audit.

## Counts vs docs

`README.md` says 59 compiler tests: matches the real `test_xlc.py` count.
`docs/goal/QUESTS.md` mentions 33 at an earlier date; that is a historical
number, not a v1.0 claim.

## Not reached

- `tests/test_runtime.c`, `tests/test_plato.c`, `tests/test_asm.c`,
  `tests/test_v04_xeno_xpv4.c` and `tests/test_xeno_synthetic_parity.c` are
  C programs wired into `test_xlc.py` / CI where applicable; they were not
  run standalone here.
- Linux/macOS was not tested locally (CI covers ubuntu-latest).
