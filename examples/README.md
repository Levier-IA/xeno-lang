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
