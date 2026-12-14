# XL examples

Each example is a small `.xl` program compiled and run with the repo's own
compiler and libraries:

```
python examples/build.py hello
```

`build.py` stages the example and a copy of `lib/*.xl` in `build/examples/`,
compiles with `xlc`, links with gcc and runs it.

| Example | Shows |
|---|---|
| `hello.xl` | `const`, a record passed by value, `print`, an owned `str`, a `for` loop, a ternary |
| `tensor_demo.xl` | `import tensor`: shape-generic elementwise ops, reductions, softmax and a 2-D matmul |
| `autodiff_demo.xl` | `import autodiff`: a tape, `ad_backward`, and gradient descent on `(w*x - y)^2` |
| `xeno_demo.xl` | `import xeno`: the XENO codec round trip (9 bits/weight) with the measured error |
| `tiny_gpt.xl` | a complete 2-layer GPT forward pass (RMSNorm, causal attention, SwiGLU, residuals, lm_head) checked against numpy by `tests/test_gpt_forward.py` |

`tiny_gpt.xl` exports `forward`, not `run`, so `build.py` does not run it: its driver is the parity test (`python tests/test_gpt_forward.py`).
