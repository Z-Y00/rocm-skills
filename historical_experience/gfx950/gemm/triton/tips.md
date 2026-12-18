# gfx950 GEMM, Triton: tips

## 2026-12-17 — batch-invariant FP32 GEMM (ieee / bf16x6), MI355X, Triton 3.9

- **Built-in `tl.dot(..., input_precision="bf16x6")` re-splits both float32 tiles inside the K loop**
  on every iteration. Splitting operands once into BF16 hi/mid/lo planes and issuing six BF16 MFMAs
  per K tile took the dense 8192x4096x8192 case from 4936 to ~3290 us (hipBLASLt FP32: 3719 us).
- **Where to split depends on the shape.** Pre-splitting A costs 4 B read + 6 B written per element:
  amortized on dense (compute-bound) shapes, about the GEMM's own time on routers (large K, N <= 256,
  many tokens) - routers regressed up to 68%. For routers split only the weight (N x K, small; every
  M tile otherwise re-splits the same B tile) and split A in registers: large routers -10% to -27%.
  Choose the path by N (the weight's shape), never by M, or rows stop being batch invariant.
- **Accumulate the five small products apart from hi*hi** (second fp32 accumulator over the K loop,
  added once at the end). One accumulator was float32-class by the median / max bounds but flipped
  1 of 4096 DeepSeek-V3 top-8 routing decisions against exact scores; two accumulators flip none.
- **LDS for split operands**: three BF16 planes per operand need 1.5x a float32 tile's LDS times the
  stages. Cap `num_stages` by a budget of ~144 KB, not 160 KB: Triton adds layout-conversion scratch
  (a config estimated at exactly 160 KB needed 166816 B and failed to compile).
- The router tile configs picked on MI350X were already optimal on MI355X (re-sweep found nothing);
  the gap there was the in-loop re-split, not tiling.
