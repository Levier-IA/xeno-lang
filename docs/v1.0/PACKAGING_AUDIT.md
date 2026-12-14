# Packaging audit - v1.0

## CLI findings

- `main(argv)` parsed `argv` as required; now `argv: Optional[list[str]]` so the
  console script `xlc = "xlc:main"` works (setuptools calls it with no argument).
- No `--version` existed: added (`xlc --version` -> `xlc 1.0.0`, from
  `__version__ = "1.0.0"` in `xlc.py`, the single source of truth).
- The compiler resolves `import` relative to the importing `.xl` file and emits
  `#include "xl_runtime.h"`; it reads no data files of its own, so the package
  ships `runtime/` and `lib/` as data files under `share/xl/` for users who need
  the headers (`[tool.setuptools.data-files]`).

## Files created

| File | Content |
|---|---|
| `pyproject.toml` | PEP 621 metadata, name `xl-lang`, dynamic version from `xlc.__version__`, `requires-python >=3.10`, MIT (plus the commercial license file), console script `xlc`, optional `numpy`/`build` extras, pytest `testpaths` |
| `CHANGELOG.md` | `1.0.0` (from the repo's own docs/goal plans, RELEASE_v0.1.md, tests) and `0.1.0` |
| `CONTRIBUTING.md` | real commands (the ones in `.github/workflows/ci.yml`) |
| `SECURITY.md` | trust boundary: XL compiles, gcc builds, the result runs with the user's privileges |

## Validation

| Check | Command | Real output |
|---|---|---|
| metadata + build | `python -m pip install --dry-run --no-deps .` | `Would install xl-lang-1.0.0` (exit 1 only from pip's pre-existing invalid-distribution warnings on this machine, not from the package) |
| TOML syntax | `tomllib` is Python 3.11+; on 3.10 validated with `tomli` | loaded, `xl-lang`, `{'xlc': 'xlc:main'}` |
| version flag | `python xlc.py --version` | `xlc 1.0.0` |
| full suite after the change | `python tests/test_xlc.py` | `Ran 59 tests ... OK` |

## Path assumptions / residual risk

- The `share/xl` data files land in `sys.prefix`, not next to the module: a
  user compiles with `gcc -I"$(python -c 'import sys;print(sys.prefix)')/share/xl/runtime"`.
  No automatic resolution is done by `xlc` (it emits the include as text).
- `xlc_gpu.py` is shipped as a top-level module, not as a separate console
  script.
- No wheel was built or published; nothing was uploaded to PyPI.

## Not reached

- `python -m build` was not run (the `build` package is an optional extra and
  pip's dry-run already resolved the metadata).
- No install into a clean virtualenv was tested.
