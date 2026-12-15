# CI proof - latest run of every workflow

Snapshot 2026-12-15 20:45 (local time), HEAD `088c0d6` on `main`.
Every row is a real GitHub Actions run of this repository, read from the API when this page was generated; nothing is typed by hand.
Regenerate with `python docs/ci_runs.py` (needs `gh`).

| Workflow | Result | Trigger | Commit | Elapsed | Run |
|---|---|---|---|---|---|
| XL Auto-Improve & Parity Loop | [PASS] | push | `088c0d6` | 55s | [49630747769](https://github.com/bahira/xeno-lang/actions/runs/49630747769) |
| Deploy GitHub Pages | [PASS] | push | `088c0d6` | 18s | [49630747760](https://github.com/bahira/xeno-lang/actions/runs/49630747760) |
| sanitizers | [PASS] | push | `088c0d6` | 37s | [49630747609](https://github.com/bahira/xeno-lang/actions/runs/49630747609) |
| CI | [PASS] | push | `088c0d6` | 1m31s | [49630747577](https://github.com/bahira/xeno-lang/actions/runs/49630747577) |
| Full Kernel Benchmark | [PASS] | workflow_dispatch | `2ac43d5` | 1m54s | [49541227590](https://github.com/bahira/xeno-lang/actions/runs/49541227590) |
| Hugging Face checkpoint parity | [PASS] | push | `7db0e71` | 1m37s | [49523743433](https://github.com/bahira/xeno-lang/actions/runs/49523743433) |

## Steps of the latest CI run (49630747577)

The same checkout the table above points at: every step below ran.

### `test` - success

- Set up job: success
- Run actions/checkout@v4: success
- Run actions/setup-python@v5: success
- Install numpy (xpv4py binding and GPT reference): success
- Compiler and library tests: success
- Tiny GPT incremental inference smoke: success
- Build and smoke-test the installable wheel: success
- Decoder template self-tests (XL vs the numpy reference): success
- Codex claims: success
- Bench smoke (builds every kernel, checks parity, short timing): success
- Upload CI outputs: success
- Post Run actions/setup-python@v5: success
- Post Run actions/checkout@v4: success
- Complete job: success

### `arm64-neon` - success

- Set up job: success
- Run actions/checkout@v4: success
- Run actions/setup-python@v5: success
- Compile every kernel's NEON branch on aarch64: success
- Post Run actions/setup-python@v5: success
- Post Run actions/checkout@v4: success
- Complete job: success

