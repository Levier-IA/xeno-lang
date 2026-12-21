# CI proof - latest run of every workflow

Snapshot 2026-12-21 16:51 (local time), HEAD `dbfb2c1` on `main`.
Every row is a real GitHub Actions run of this repository, read from the API when this page was generated; nothing is typed by hand.
Regenerate with `python docs/ci_runs.py` (needs `gh`).

| Workflow | Result | Trigger | Commit | Elapsed | Run |
|---|---|---|---|---|---|
| sanitizers | [PASS] | push | `dbfb2c1` | 1m03s | [50833218140](https://github.com/bahira/xeno-lang/actions/runs/50833218140) |
| CI | [PASS] | push | `dbfb2c1` | 2m00s | [50833218124](https://github.com/bahira/xeno-lang/actions/runs/50833218124) |
| XL Auto-Improve & Parity Loop | [PASS] | push | `dbfb2c1` | 1m13s | [50833218057](https://github.com/bahira/xeno-lang/actions/runs/50833218057) |
| XPv4 Bucket-Factored CI | [PASS] | push | `dbfb2c1` | 23s | [50833217892](https://github.com/bahira/xeno-lang/actions/runs/50833217892) |
| XENO Synthetic Parity CI | [PASS] | push | `c7b40ef` | 33s | [50833207279](https://github.com/bahira/xeno-lang/actions/runs/50833207279) |
| The Sentinel — Autonomous Triage & Self-Heal | [PASS] | schedule | `e842e85` | 26s | [50816864348](https://github.com/bahira/xeno-lang/actions/runs/50816864348) |
| Deploy GitHub Pages | [PASS] | push | `c8491a5` | 23s | [50798250644](https://github.com/bahira/xeno-lang/actions/runs/50798250644) |

## Steps of the latest CI run (50833218124)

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

