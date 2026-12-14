# Synergy mining - notebooks and repos of the bahira account

Purpose: find what XL can implement from the rest of the XENO/XPv4/Spear
ecosystem, with provenance for every number. Mined 2026-12-14 on the local
clones and the `gh` API; nothing was re-executed on a GPU (none on this
machine).

| File | Source | Status |
|---|---|---|
| `01_nb_photon_plato.md` | `xeno-photon/notebooks/XENOPLATO_LAST.ipynb` (12/12 code cells with outputs) | measured results + 11 XL items |
| `02_nb_xeno2765.md` | the 18 `XENO-2765/papers/notebooks/*.ipynb` | only `XENOCLEAN_T4_2026-12-04` has stored outputs (the 17 others are cleared); ~40 audited metrics, 3 XL items |
| `03_nb_other.md` | `xeno-u`, `xeno-gpu`, `xeno-papers`, `xeno-lang/notebooks` | 7 executed cells total; reject list dominates; see its `Not reached` |

## Reading rules

- A number is only quoted when it literally appears in a stored output; the
  cell index is given next to it.
- Cleared outputs are reported as cleared, never guessed.
- Single-run numbers on a shared Colab T4 are point estimates, not medians.
- `01` and `03` were written by sub-agents in this session; `02` as well.
  They were reviewed for encoding and structure, not re-executed (no GPU).

## Highest-value XL items across the files

1. 15-bit dot as two exact int8 halves (`q_hi << 7) + q_lo`) - 01, item 1.
2. Dual page bound `min(box, ball)` - the box bound prunes 0% on contiguous
   high-D pages; the ball grows like `sqrt(D)` - 01, item 2.
3. Outward-rounded quantized bounds with a test that the bound stays an upper
   bound - 01, item 4.
4. Real thread mapping in `xlc_gpu.py` (it currently emits one-thread
   kernels) - 02.
5. `bf16` storage + f32 accumulate, and packed sub-byte weights with a
   zero-copy view - 02.

The remaining files planned in this directory (`04_src_kernels.md`,
`05_xl_gaps.md`, `06_remote_repos.md`) were not produced in this session.
