# CI audit - v1.0

Real run evidence from GitHub Actions (bahira/xeno-lang), 2026-12-14.

## Runs inspected

| Run | Workflow | Trigger | Conclusion |
|---|---|---|---|
| 49356743036 | XENO Synthetic Parity CI | workflow_dispatch | **success** |
| 49356828021 | XPv4 SIMD & Use-Case Benchmark | workflow_dispatch | **failure** |
| 49327393871 | XL Auto-Improve & Parity Loop | push | success |
| 49327393154 | XENO Synthetic Parity CI | push | success |
| 49327393114 | CI | push | success |
| 49271155861 | CI | push | failure |
| 49271152922 | CI | push | success |

## Parity artifacts (downloaded from run 49356743036)

| Configuration | Result |
|---|---|
| gcc, portable-c99 | `PASS: 60 cases (12 dims x 5 seeds) max_abs_err=2.38419e-06 (tol=0.0001)` |
| gcc, avx2-fma | `PASS: 60 cases ... max_abs_err=2.38419e-06` |
| clang, portable-c99 | `PASS: 60 cases ... max_abs_err=0` |
| clang, avx2-fma | `PASS: 60 cases ... max_abs_err=1.90735e-06` |

## XPv4 SIMD benchmark failure (run 49356828021)

Step "Compile C99 Scalar, AVX2, and Native (-march=native) Binaries" exits 1
on the ubuntu runner; the gcc error was hidden because the step redirects all
output to `bench_output.log`, which was never uploaded. The same C file
compiles locally with gcc 15.2 MinGW (exit 0).

Fixed in `.github/workflows/xpv4_simd_bench.yml`:
- the log is now printed on failure (`|| { cat bench_output.log; exit 1; }`),
- `bench_output.log` is uploaded as an artifact with `if: always()`.

The root cause is not yet known: the next run will show the gcc error.

## ci.yml changes

- `workflow_dispatch:` added (was missing: `gh workflow run ci.yml` failed
  with HTTP 422).
- Each test step tees to `ci.log`; `ci.log` and `bench/build/ci_results.md`
  are uploaded as the artifact `ci-<sha>` (14 days, `if: always()`).

## Workflows classified

| Workflow | Class | Note |
|---|---|---|
| ci.yml | real CI, must be green | ubuntu-latest, Python 3.11, numpy |
| xeno-synthetic-parity.yml | real CI, must be green | gcc/clang x portable/avx2 matrix, artifacts already uploaded |
| xpv4_simd_bench.yml | benchmark, manual | standalone C benchmark, not an XL gate |
| deploy-pages.yml, shipstatic_deploy.yml | deploy | needs secrets / Pages settings |
| auto_improve.yml, sentinel_triage.yml | bot/scheduled | not part of the CI gate |

## Not reached

- The post-push runs of the edited workflows (they need the commit on main).
- deploy-pages.yml and shipstatic_deploy.yml were not dispatched.

## Post-push verification (v1.0 commit 9d06a10)

| Run | Workflow | Conclusion |
|---|---|---|
| 49363978817 | CI | **success** - artifact `ci-9d06a10...` downloaded (ci.log + bench/build/ci_results.md) |
| 49363978661 | Deploy GitHub Pages | failure, then rerun and push 855ab5a: **success**. The failure was a transient artifact race in `actions/deploy-pages@v4` ("Found 0 artifact(s)" right after a successful `upload-pages-artifact`: "Artifact github-pages has been successfully uploaded! Final size is 156605 bytes"), not a repo defect. The site https://bahira.github.io/xeno-lang/ is deployed.
| 49363978873 | XL Auto-Improve & Parity Loop | bot workflow, not a CI gate |
