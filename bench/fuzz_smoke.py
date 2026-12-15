"""Throwaway fuzz smoke: mutate valid XL programs; only XLError may escape."""
import random
import sys

sys.path.insert(0, ".")
import xlc

SEEDS = [
    open("bench/kernels.xl", encoding="utf-8").read(),
    open("lib/tensor.xl", encoding="utf-8").read(),
    open("lib/xpv4.xl", encoding="utf-8").read(),
    open("examples/tiny_gpt.xl", encoding="utf-8").read(),
    "fn f(x: f32[8]) -> f32 { let v: &f32[4] = x[0..4] for i in 0..4 { v[i] = v[i] * 2.0 } return v[0] }",
    "struct S { a: f32 b: i32 } fn g(s: &S) -> f32 { return s.a } @export fn h(x: f32) -> f32 { return x }",
]
TOKENS = ["..", "[", "]", "(", ")", "{", "}", "&", "@export", "0", "N", "let", "fn",
          "f32", "i32", "usize", ",", "=", "<", ">", "+", "restrict", "\n", " ", "for i in 0..4"]


def mutate(src: str, rng: random.Random) -> str:
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(4)
        i = rng.randrange(len(src))
        if kind == 0:
            src = src[:i] + src[i + rng.randint(1, 20):]
        elif kind == 1:
            src = src[:i] + rng.choice(TOKENS) + src[i:]
        elif kind == 2:
            j = rng.randrange(len(src))
            src = src[:i] + src[j:j + rng.randint(1, 30)] + src[i:]
        else:
            src = src[:i] + src[i:][::-1][:rng.randint(1, 50)] + src[i:]
    return src


def main() -> int:
    rng = random.Random(1234)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    bad = 0
    for k in range(n):
        src = mutate(rng.choice(SEEDS), rng)
        try:
            xlc.compile_source(src)
        except xlc.XLError:
            pass
        except Exception as ex:  # noqa: BLE001 - that is the point
            bad += 1
            print(f"--- case {k}: {type(ex).__name__}: {ex}")
            if bad >= 5:
                break
    print(f"{n} cases, {bad} non-XLError exceptions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
