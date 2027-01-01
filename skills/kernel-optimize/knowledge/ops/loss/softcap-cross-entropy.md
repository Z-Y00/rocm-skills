# Soft-capped Cross Entropy (LM-head loss with a table lookup) — Optimization Directions

Soft-capped logits `z = cap * tanh(x / cap)` in bf16, then a row softmax / cross entropy over a large vocabulary
(202112 columns) and its gradient. Bitwise contract: the same bits as the existing Triton kernels. Measured on
gfx1250 (MI455X), Triton 3.9 with Gluon, Muse Spark LM head (2026-12). All times relative.

---

## 1. Bottleneck model

- The kernels look the soft-capped value up in a 65536-entry table indexed by the logit's bf16 bit pattern (exact
  and cheaper than evaluating tanh). **Neither kernel is HBM-bound**:
  - stats (row max / sum / loss): one global gather per element (64 two-byte buffer loads per 8 b128 logit loads);
    the same kernel without the gather takes 49% of the time -> the gather is the bottleneck;
  - grad: ~52 VALU per element (two IEEE divides ~22, the exp underflow rescale ~5) plus the gathers -> near
    ALU-bound.

## 2. What worked (all bit-identical)

- **Persistent programs with the table in LDS**: each program copies the table into LDS once, then gathers from
  LDS (`ds_load_u16`). Stats: 64K-entry table, 128 KiB, 2 programs per CU; -31% alone.
- **Half table from symmetry** (grad): the table is odd, so keep only the entries for logits >= +0 (64 KiB, 4 per
  CU) and fold the sign in; check oddness over every bit pattern before relying on it.
- **Exact ALU cuts** (each proved over its value range, then checked exhaustively where the domain is 65536 bf16
  values):
  - `exp(z - mx)` as `v_exp_f32((z - mx) * log2e)` without the underflow rescale, which only acts below 2^-126,
    out of reach for `|z - mx| <= 2 cap`;
  - divide by the row sum with the reciprocal / FMA steps of the IEEE division hoisted per row, minus the
    div_scale / div_fixup steps, which are no-ops for a quotient in [2^-92, 1] of a sum in [1, 2^24];
  - divide by `cap` as a product with `1/cap`: same bf16 for every bf16 numerator (checked), hence a cap limit.
- Result in the training step: stats -48%, grad -22%, step -1.3%, loss bit-identical. Grad needed the ALU cuts +
  the half table + one row per work item with prefetch; LDS alone made grad slower (+23..45%: ALU-bound, and each
  LDS gather waits).

## 3. What did not

- Computing z / tanh instead of the table: stats +31%, grad +33%.
- Grad launch-config search (splits, block, warps): best -7%. Stats `num_stages` / `waves_per_eu`: ~0 (the
  reduction geometry is pinned by the bitwise contract).
- Half table for stats (4 per CU) and prefetch in stats: no gain.

## 4. Bitwise gotchas

- **Keep the reduction layout.** Reproduce the reference's register layout exactly ([8] elements per thread x 32
  lanes x 16 warps, 32768-column block) so every sum runs in the same order. That needs a language with explicit
  layouts (Gluon, FlyDSL), not Triton's inferred ones.
- **The Triton reference only gets its [8]-per-thread layout when `n_cols % 16 == 0`**; otherwise it picks [1] and a
  different sum order. Gate the fast path on 16-aligned rows (and rows >= one block), or it cannot match.
- Triton's `tl.gather` lowers by storing the whole source to LDS and reloading it on every call: a persistent
  table in a loop re-stores it every iteration. Use an explicit shared buffer instead (Gluon
  `allocate_shared_memory` + `shared_memory_descriptor.gather`, or FlyDSL LDS). See
  [`../../backend/triton/pitfalls.md`](../../backend/triton/pitfalls.md).
- Gluon is `triton.experimental`: guard the import, keep the Triton kernels as the fallback, and expect the fast
  path to need its own torch.compile registration (a FlyDSL port as a torch custom op is the durable form).
