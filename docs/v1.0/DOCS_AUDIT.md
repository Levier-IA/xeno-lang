# Docs audit - v1.0

## Claim table (spot-checked against the repo)

| Claim | Where | Verdict | Evidence |
|---|---|---|---|
| 73 benchmark kernels | README badge + dashboard | TRUE | `bench/kernels.xl`, run prints "73 exported kernels" |
| 59 compiler tests | README | TRUE | `python tests/test_xlc.py` -> `Ran 59 tests ... OK` |
| 0 parity failures, 0 special-value failures | README | TRUE | full run 2026-12-14 (`docs/RESULTS_50.md`) |
| speedup geomeans | README table | **UPDATED** | were from the 2026-12-10 run; now 6.29x / 2.37x / 2.33x / 0.93x asm (1/3) / 5.65x native, spread 37%, regenerated from the 2026-12-14 full run |
| 31/31 codex checks | dashboard | TRUE | `python bench/verify_codex.py`, 31 `[PASS]` lines |
| `v0.1` version strings | README, LANGUAGE.md, DESIGN.md, docs/index.html, lib/xl.h, xlc.py docstring | **FIXED** | bumped to v1.0 (and `XL_VERSION_*` to 1.0.0, which the libxl test enforces) |
| "not yet a production language" | README, docs/index.html | **FIXED** | removed for v1.0 |
| `docs/goal/PLAN.md` M13 "running" | goal plan | **FIXED** | `lib/xeno.xl` + `tests/test_xeno.py` exist and pass -> done |
| `docs/PLAN.md` D5 `[~]`, D7 `[ ]` | master plan | **FIXED** | 73 kernels measured and `docs/RESULTS_50.md` regenerated -> `[x]` |
| 57 tests at 0.1 | RELEASE_v0.1.md | KEPT | historical release note |

## Broken links

- `docs/goal/xl-benchmarks.md` referenced from README lives in the
  omega-inference repo (external), not here: the README already gives the
  full GitHub URL. No local broken link found in the files edited.

## Edits applied

| File | Before | After |
|---|---|---|
| README.md | "This is v0.1 ... not yet a production language" + old geomeans | "This is v1.0" + the 2026-12-14 geomeans, with a note that the 3-kernel asm subset is within the noise |
| docs/LANGUAGE.md | `# XL v0.1 - ...` | `# XL v1.0 - ...` |
| docs/DESIGN.md | "v0.1 emits portable C99", "Reference-only for v0.1" | v1.0 |
| docs/index.html | v0.1 footer + "not yet a production language" | v1.0 footer |
| lib/xl.h | `XL_VERSION_MAJOR 0`, `"0.1.0"` | `1`, `"1.0.0"` |
| xlc.py | docstring "XL v0.1" | "XL v1.0", `__version__ = "1.0.0"` |
| docs/PLAN.md, docs/goal/PLAN.md | stale statuses | updated (see table) |
| docs/site.py | RELEASE_v0.1 only | adds RELEASE_v1.0 |

## Pending measurements

- None left in the edited files: `docs/RESULTS_50.md` was regenerated from a
  real run of the same day, and every number quoted in README/dashboard comes
  from it.

## Not reached

- The `docs/materials/*.md` surveys were not re-verified against the repos
  (they are dated inventories, not claims about XL).
- The external benchmark numbers (omega-inference section of the README) were
  not re-measured: they belong to another repository's run.
