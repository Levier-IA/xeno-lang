# online_evict_step - XL port of the XENO online-decode eviction loop

`bench/kernels.xl` gains `online_evict_step(keep, mass, q, k)`: the whole
token x policy loop of `bench_speed_experiments.exp_online` (real-kv-validation),
one head per call, const shapes EVSEQ=2048 x HDIM=64, policies 0 spear / 1 h2o /
2 tail / 3-6 decay85/90/95/98, KEEP=128, sink 4, recent window 40, tail 64 -
softmax + A_dec/At update + top-K eviction, selection ported from numpy's
`aintroselect_double` (selection.c.src) so tie-at-cut order follows the same
partition walk as the reference harness.

## Parity vs the numpy harness (real kv_layer0.npz, 14 heads x 7 policies)

- final keep-sets: setdiff = 0 everywhere (14 heads x 7 pols, layer0).
- mass trajectory: 13/100352 points > 1e-4 (spear/h2o head7 tie cascade),
  mean retained mass diff <= 3.9e-4 on spear/h2o head7, <= 1e-7 on tail/decay.
- root cause of the residual: exact float ties at the KEEP cut are broken by
  numpy's AVX2 `ArgQSelect` dispatch (intel x86-simd-sort), not reproducible
  bit-exact by a scalar walk; cascades re-converge (final sets identical).
- XL vs cref (gate): integer outputs bit-exact, mass <= 1e-5 (tol 1e-4 set in
  run_bench TOL for online_evict_step).

## Gate

suite CI: run_bench builds every kernel, verify parity vs cref, short timing.
Residual risk: numpy-version tie-break drift on future reruns of the Python
harness; policy ranking deltas below 4e-4 mean retained mass on the affected
head/policy pair only.

Gate runs (bahira/xeno-lang CI): 50772906826 parity failures 0, row
online_evict_step XL 88.7ms / C -O2 129.3ms (1.46x) / c_eq 67.7ms (0.76x);
after perf commits 9a37f79/9ca4245 run 50775350851 parity failures 0,
max_rel 2.31e-6 PASS, row XL 70.7ms / C -O2 124.8ms (1.77x) / c_eq 56.5ms
(0.80x) - beats C -O2, tie/slightly under equal-flags C; the sweep acceleration
vs the numpy harness stays 6.3x per head locally (0.56s python ref_head vs
88ms kernel, before micro-opts).
