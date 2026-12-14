# Compiler robustness probe - v1.0

Adversarial input corpus against `xlc.py` (v1.0.0, 2026-12-14).

## Method

- Corpus: 160 inputs, deterministic (`random.seed(1234)`), script
  `fuzz.py` in the session temp dir (`%TEMP%\opencode\xl-fuzz\`).
- Seeds: `tests/smoke.xl`, `lib/tensor.xl`, `lib/xpv4.xl`.
- Generators: truncation at token boundaries; token mutations (delete,
  duplicate, swap, replace with `( ) [ ] { } : , @ 0x fn let 1e999`);
  pathological inputs (empty, whitespace only, NUL byte, invalid UTF-8,
  1000-deep parentheses, 5000-element array literal, 30-digit integer,
  20 000-char identifier, CR-only line endings, duplicate function, const
  cycle, unknown type, missing array dimension, unicode identifier).
- Each input compiled with `python xlc.py <in> -o <out>` and a 10 s timeout.

## Result (after the two fixes below)

| Class | Count |
|---|---|
| Clean diagnostic (exit 1, `xlc: error: ...`) | 68 |
| Accepted (compiled) | 92 |
| Python traceback leaked | 0 |
| Hang | 0 |
| Internal error (exit 2) | 0 |

The 92 accepted inputs were triaged (`triage.py`, same temp dir): every
sampled one is whitespace-equivalent (`f32{` vs `f32 {`, `=16` vs `= 16`,
`0.0for` lexing as `0.0` then `for`, as C does). Truncations of `lib/*.xl`
that still compile end on a complete statement, which is valid syntax.

## Findings fixed

| Input | Before | After | Code |
|---|---|---|---|
| file with byte `0xFF` | `xlc: internal error: UnicodeDecodeError: ...` (exit 2) | `xlc: error: cannot decode bad.xl as UTF-8: invalid start byte at byte 17` (exit 1) | `load_modules`, `except UnicodeDecodeError` -> `XLError` |
| 1000 nested parens | `xlc: internal error: RecursionError: ...` (exit 2) | `xlc: error: input is nested too deeply to compile` (exit 1) | `main`, `except RecursionError` |

Both were re-run after the fix; the outputs above are the real ones.

## Not reached

- No grammar-aware fuzzing (the mutations are token-level, not production-level).
- Depth between 100 and 1000 was not bisected: the exact recursion limit is
  Python's default stack, not an XL constant.
- The generated C was not compiled for the accepted mutants.
