# CI proof - latest run of every workflow

Snapshot 2026-12-22 03:31 (local time), HEAD `1c4db0b` on `main`.
Every row is a real GitHub Actions run of this repository, read from the API when this page was generated; nothing is typed by hand.
Regenerate with `python docs/ci_runs.py` (needs `gh`).

| Workflow | Result | Trigger | Commit | Elapsed | Run |
|---|---|---|---|---|---|
| Shift-Left Gate | [PASS] | push | `7b77e49` | — | [50974692105](https://github.com/bahira/xeno-lang/actions/runs/50974692105) |
| XL Auto-Improve & Parity Loop | [PASS] | push | `7b77e49` | — | [50974691751](https://github.com/bahira/xeno-lang/actions/runs/50974691751) |
| CI | [PASS] | push | `7b77e49` | — | [50974691572](https://github.com/bahira/xeno-lang/actions/runs/50974691572) |
| sanitizers | [PASS] | push | `7b77e49` | — | [50974691608](https://github.com/bahira/xeno-lang/actions/runs/50974691608) |
| Shift-Left Gate | [PASS] | push | `c63975a` | — | [50966556151](https://github.com/bahira/xeno-lang/actions/runs/50966556151) |
| XL Auto-Improve & Parity Loop | [PASS] | push | `c63975a` | — | [50966555840](https://github.com/bahira/xeno-lang/actions/runs/50966555840) |
| CI | [PASS] | push | `c63975a` | — | [50966555781](https://github.com/bahira/xeno-lang/actions/runs/50966555781) |
| sanitizers | [PASS] | push | `c63975a` | — | [50966555821](https://github.com/bahira/xeno-lang/actions/runs/50966555821) |
| Shift-Left Gate | [PASS] | push | `1c4db0b` | 40s | [50963210629](https://github.com/bahira/xeno-lang/actions/runs/50963210629) |
| XL Auto-Improve & Parity Loop | [PASS] | push | `1c4db0b` | 1m07s | [50963210157](https://github.com/bahira/xeno-lang/actions/runs/50963210157) |
| CI | [PASS] | push | `1c4db0b` | 2m00s | [50963210131](https://github.com/bahira/xeno-lang/actions/runs/50963210131) |
| Deploy GitHub Pages | [FAIL] | push | `1c4db0b` | 34s | [50963210075](https://github.com/bahira/xeno-lang/actions/runs/50963210075) |
| sanitizers | [PASS] | push | `1c4db0b` | 35s | [50963210061](https://github.com/bahira/xeno-lang/actions/runs/50963210061) |
| XENO Synthetic Parity CI | [PASS] | push | `b89e348` | 29s | [50937168819](https://github.com/bahira/xeno-lang/actions/runs/50937168819) |
| The Sentinel — Autonomous Triage & Self-Heal | [PASS] | schedule | `0817095` | 30s | [50930317747](https://github.com/bahira/xeno-lang/actions/runs/50930317747) |
| community | [startup_failure] | pull_request_target | `f24c9c8` | 0s | [50928763748](https://github.com/bahira/xeno-lang/actions/runs/50928763748) |
| XPv4 Bucket-Factored CI | [PASS] | push | `f58e013` | 22s | [50895294279](https://github.com/bahira/xeno-lang/actions/runs/50895294279) |
| GPU codegen | [PASS] | push | `f58e013` | 1m31s | [50895294110](https://github.com/bahira/xeno-lang/actions/runs/50895294110) |

## Steps of the latest CI run (50963210131)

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

