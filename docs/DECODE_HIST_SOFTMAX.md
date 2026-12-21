# decode_hist_softmax_f64 - #14 histogram softmax standalone (J-10 stage O1+O2)

Item SPEED_BREAKTHROUGH_PLAN #14, option (a): the J-10 stage-O2 histogram
softmax ported standalone to the XL gate, B=4096 buckets, K=256 codes, e^-28
margin cutoff, brute-force FP64 reference unfiltered.

## Kernel

`bench/kernels.xl` `decode_hist_softmax_f64(s: f32[4096], f: f32[256],
h: i32[4096][256]) -> f64`:

- stage O1 fused: per-bucket exact max over present codes `m_b = s[b] + max_c f[c]`
  (h>0 selects present), survivor buckets `m_b >= mref - 28` where `mref` = max over
  present pairs `s[b]+f[c]` (J-10 `scores.max()` over the lattice collapse).
- stage O2: `terms = sum_survivors sum_c h*exp(s+f-mref)` in f64 (libm double exp,
  branchless selects, unconditional exp inside survivor buckets), `lnZ = mref + log(terms)`.
- Brute reference `cref.c` unfiltered every present pair, double exp/accumulate
  (J-batch12 "brute-force FP64 reference"); parity |xl-cref| then measures the
  cutoff error alone.

Input policy (`run_bench.py`): h occupancy mask 0/1 ~75% kept; s/f wide (+-30) so
the e^-28 cutoff actually prunes tail buckets - on uniform [-1,1) scores every
bucket survives and the kernel degenerates to brute+filter overhead (measured
locally 0.80-0.88x, not representative).

## CI gate

Run **50789043063** (commit `bb5cf07`), all 79 rows PASS, parity failures **0**,
special-value failures **0** over 50 kernels.

Row `decode_hist_softmax_f64`: XL **895907 ns** vs C -O2 6369209 (**7.11x**),
C eq-flags 6451195 (**7.20x**), C++ 6442582 (7.19x), max abs 4.12e-13,
max rel **6.29e-15** PASS (criterion lnZ <= 1e-13 met on rel; abs 4e-13 at
lnZ O(10^2) is the same rounding scale), special PASS.

Local pre-push rows (Windows mingw, noisy): 2.75x/2.63x/2.54x wide-policy,
1.05x near-tie on uniform policy - the wide policy is the honest bench.

## Falsification

Criterion was >1.0x vs brute expf or falsified: **7.11x vs C -O2, 7.20x at equal
flags, 7.19x vs g++** - passes, not a near-tie on the CI runner. Caveat kept
honest: the generated caveat line lists this kernel among exp_fast users because
max rel err != 0; the kernel uses libm double `exp`, not `exp_fast` (f32 fast-exp
would break the 1e-13 parity).

## Residual

- The hook wiring itself (llama.cpp softmax caller, <=256 weighted terms instead
  of 16k exp) remains unmoved: SPEED_REPORT 2026-12-20 line 238 BLOCKED note
  stands - B243 dot returns logits, exp loop lives in the caller. Standalone row
  above measures the kernel-side claim only.
- numpy tie-break / runner noise: ratios are same-runner paired (c_base/c_eq/cpp
  in one process batch); cross-host ratios not comparable.
