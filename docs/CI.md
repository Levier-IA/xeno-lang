# CI proof - latest run of every workflow

Snapshot 2026-12-15 22:37 (local time), HEAD `63c621c` on `main`.
Every row is a real GitHub Actions run of this repository, read from the API when this page was generated; nothing is typed by hand.
Regenerate with `python docs/ci_runs.py` (needs `gh`).

| Workflow | Result | Trigger | Commit | Elapsed | Run |
|---|---|---|---|---|---|
| XL Auto-Improve & Parity Loop | [PASS] | push | `63c621c` | 58s | [49652475402](https://github.com/bahira/xeno-lang/actions/runs/49652475402) |
| sanitizers | [PASS] | push | `63c621c` | 30s | [49652475289](https://github.com/bahira/xeno-lang/actions/runs/49652475289) |
| CI | [PASS] | push | `63c621c` | 1m36s | [49652475260](https://github.com/bahira/xeno-lang/actions/runs/49652475260) |
| Full Kernel Benchmark | [cancelled] | workflow_dispatch | `b16c7a0` | 45s | [49650173906](https://github.com/bahira/xeno-lang/actions/runs/49650173906) |
| XENO Synthetic Parity CI | [PASS] | push | `b16c7a0` | 12s | [49650085082](https://github.com/bahira/xeno-lang/actions/runs/49650085082) |
| GPU codegen | [PASS] | push | `b16c7a0` | 1m25s | [49650084871](https://github.com/bahira/xeno-lang/actions/runs/49650084871) |
| Deploy GitHub Pages | [PASS] | push | `4a4d1ff` | 16s | [49643436028](https://github.com/bahira/xeno-lang/actions/runs/49643436028) |
| Hugging Face checkpoint parity | [PASS] | push | `7db0e71` | 1m37s | [49523743433](https://github.com/bahira/xeno-lang/actions/runs/49523743433) |

## Steps of the latest CI run (49652475260)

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

