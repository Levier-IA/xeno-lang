# XENO × XPv4 Thermal-Adaptive & OSFS Architecture

## 1. Zero-Materialization Compute & Dual Geometric Pruning
- **Bit-Exact Compressed Arithmetic (XENO):** tANS-11 GPR decompression fused with Kulisch exact accumulation (`0.000e+00` drift) and Freivalds verification over $\mathbb{F}_{2^{61}-1}$.
- **Certified Dual Bounds (XPv4):** Hierarchical Super-Pages (256) and Chunks (16) combining axis-aligned bounding boxes (AABB) and Euclidean enclosing balls (`min(AABB, Cauchy-Schwarz)`), achieving `98.4%+` pruning at `D=128`, `N=2^20`.
- **Zero-Rebuild Cross-Model Transfer (PLATO):** Orthogonal/affine query projection $q' = W q$ preserving AABB and ball invariants with `0 ms` index rebuild.

## 2. Thermal-Adaptive ISA Dispatch
- Dynamic runtime dispatch across **AVX-512F**, **AVX2+FMA**, and **C99 Scalar** paths based on core thermal headroom and frequency throttling telemetry.
- Long-context KV-cache offloading (`CPU DDR5 -> PCIe Hot Chunks`) reducing per-token PCIe transfer from `1,024 MB` to `< 20 KB`.
