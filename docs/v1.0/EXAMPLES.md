# Examples verification - v1.0

Real command and output on this machine (Windows, Python 3.10.4, gcc 15.2
MinGW), 2026-12-14.

## Examples shipped

| File | Purpose | Command | Output |
|---|---|---|---|
| `examples/hello.xl` | the whole surface a newcomer needs: `const`, a record passed by value, `print`/`newline`, an owned `str`, a `for` loop and a ternary | `python examples/build.py hello` | see below |

```
xlc: build\examples\hello.xl -> build\examples\hello.c (1 exported kernels)
hello, xeno
XL v1.0 is 7 bytes
mid = 3.5
0 1 2 3
not positive
```

`examples/build.py` stages the example plus a copy of `lib/*.xl` in
`build/examples/`, compiles with `xlc`, links with gcc
(`-std=c11 -O3 -mavx2 -mfma -Wall -Wextra`) and runs the binary;
`examples/driver.c` supplies `main()` because `xlc` only emits `xl_<name>`
functions.

## Not shipped

- Tensor / autodiff / xeno / xpv4 example programs: their Python bindings and
  test drivers (`tests/test_tensor.py`, `test_autodiff.py`, `test_xeno.py`,
  `test_xpv4.py`) already show the exact call patterns at fixed shapes, and
  adding an example per library without a user-facing CLI would duplicate
  them. `docs/API.md` lists the exported entry points.

## Not reached

- Only one example was compiled and executed; the flags above are the ones
  `build.py` actually passes.
