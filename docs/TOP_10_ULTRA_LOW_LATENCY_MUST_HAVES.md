# Top 10 Ultra-Low-Latency Systems Must-Haves (XENO × XPv4)

1. **64-Byte Cache-Line Alignment:** Align `DualBound` structs (`__attribute__((aligned(64)))`) for single-cycle aligned SIMD loads (`_mm512_load_ps` / `_mm256_load_ps`).
2. **Dual FMA Accumulators:** Unroll inner loops with independent accumulators (`acc0`, `acc1`) to saturate dual FMA execution ports.
3. **Xenosort Spatial Locality:** Pre-order keys via 16-bit SimHash + Gray code + Radix sort so contiguous pages form tight clusters.
4. **Two-Level Page → Chunk Hierarchy:** Prune 256-vector Super-Pages before 16-vector Chunks to keep working sets inside L2/L3 cache.
5. **Zero-Allocation Hot Path:** Pre-allocate scratchpads and heaps (`malloc = 0` during query execution).
6. **Exact FP32 Reranking:** Use quantized `int8` summaries strictly for ordering/transport, never for final argmax decisions.
7. **PCIe Sparse KV-Cache Offloading:** Stream only pruned hot chunks + 268-byte page headers across PCIe.
8. **Zero-Rebuild Latent Alignment (PLATO):** Transform queries $q' = W q$ instead of re-indexing $N$ vectors across model upgrades.
9. **Super-Linear Dinkelbach Iteration:** Solve fractional objectives (Sharpe, Tanimoto ROCS) in 3–5 exact linear XPv4 calls.
10. **Self-Falsifying Oracle Gate:** Continuously verify every SIMD/CUDA kernel against an exact FP32 brute-force oracle in CI.
