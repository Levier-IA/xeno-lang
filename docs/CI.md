# CI proof - latest run of every workflow

Snapshot 2026-12-16 00:17 (local time), HEAD `c9dc85f` on `main`.
Every row is a real GitHub Actions run of this repository, read from the API when this page was generated; nothing is typed by hand.
Regenerate with `python docs/ci_runs.py` (needs `gh`).

| Workflow | Result | Trigger | Commit | Elapsed | Run |
|---|---|---|---|---|---|
| Full Kernel Benchmark | [PASS] | workflow_dispatch | `c9dc85f` | 1m16s | [49662063428](https://github.com/bahira/xeno-lang/actions/runs/49662063428) |
| CI | [PASS] | push | `c9dc85f` | 1m19s | [49662061914](https://github.com/bahira/xeno-lang/actions/runs/49662061914) |
| sanitizers | [PASS] | push | `c9dc85f` | 31s | [49662061801](https://github.com/bahira/xeno-lang/actions/runs/49662061801) |
| XL Auto-Improve & Parity Loop | [PASS] | push | `c9dc85f` | 1m03s | [49662061726](https://github.com/bahira/xeno-lang/actions/runs/49662061726) |
| Deploy GitHub Pages | [PASS] | push | `8161707` | 18s | [49660239950](https://github.com/bahira/xeno-lang/actions/runs/49660239950) |
| XENO Synthetic Parity CI | [PASS] | push | `b16c7a0` | 12s | [49650085082](https://github.com/bahira/xeno-lang/actions/runs/49650085082) |
| GPU codegen | [PASS] | push | `b16c7a0` | 1m25s | [49650084871](https://github.com/bahira/xeno-lang/actions/runs/49650084871) |

## Steps of the latest CI run (49662061914)

The same checkout the table above points at: every step below ran.

### `arm64-neon` - success

- Set up job: success
- Run actions/checkout@v4: success
- Run actions/setup-python@v5: success
- Compile every kernel's NEON branch on aarch64: success
- Post Run actions/setup-python@v5: success
- Post Run actions/checkout@v4: success
- Complete job: success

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

