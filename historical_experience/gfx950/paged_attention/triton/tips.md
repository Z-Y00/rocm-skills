# Tips — batch-invariant paged GQA attention (unified attention), Triton, gfx950

Kernel: OneTensor `onetensor/kernels/attention_fwd.py`, derived from aiter's
`kernel_unified_attention_2d/3d` + `reduce_segments`, with fixed absolute KV segments and a fused
mode (2D kernel with a segment loop). Shapes below: Hq=32, Hkv=8, D=128, bf16, page 16, MI355X,
Triton 3.8. FlyDSL tips for the same op: [`../flydsl/tips.md`](../flydsl/tips.md). Baseline "aiter" = `aiter.ops.triton.attention.unified_attention.unified_attention` with
its own backend choice. Numerical rules: [`knowledge/numerics/batch-invariance.md`](../../../../skills/kernel-optimize/knowledge/numerics/batch-invariance.md).

### 2026-11-10 — first-pass defaults vs aiter
- Context: decode (q_len 1), prefill (paged, long context), training forward (varlen) with first-pass
  launch settings: TILE 64, segment 2048, decode BLOCK_M 16 / 2 warps, prefill BLOCK_M 64 / 4 warps / 1 stage.
- Signal: decode 1x4k 52 us vs aiter 47; 8x32k 258 vs 186; 32x32k 1371 vs 673. Prefill 1x2048 on 16k
  context 1594 vs 638. Training fwd 8x4096 3.06 ms vs Turbo (CK/asm fmha v3) 1.11 ms; fwd+bwd 11.6 vs 5.3 ms.
- Takeaway: correctness first, but the launch settings left 2x on the table; the training gap vs
  hand-written asm is expected for Triton.
- Applicability: baseline for later rounds.

### 2026-11-10 — prefill launch sweep (does not change bits)
- Context: sweep BLOCK_M {64,128,256} x warps {2,4,8,16} (rows-only rule) x stages {1,2} x waves {1,2}
  for each global reduce order (TILE 32/64/128, segment 1024/2048/4096).
- Signal: TILE 64 best overall. 4x(512 q on 4k ctx): 540 -> 191 us (aiter 180) at BLOCK_M 256, 8
  warps, 2 stages. 1x(2048 q on 16k): 1602 -> 711 us (aiter 638) at the same config. 8x(2048 on 2k):
  879 -> 479 us at BLOCK_M 64, 4 warps, 2 stages.
- Takeaway: for prefill, larger BLOCK_M (128-256) with 8 warps and num_stages=2 is the main lever
  (~2.2x); TILE 128 is not better than 64 here.
- Applicability: gfx950 Triton flash-attention-style forward with D=128.

### 2026-11-10 — decode launch sweep (does not change bits)
- Context: BLOCK_M 16, warps {1,2,4,8} x stages {1,2,3} x waves {1,2,4}, split and fused mode.
- Signal: 64x4k 258 -> 232 us (aiter 180); 32x32k 1372 -> 794 us (aiter 673) with split mode,
  4 warps, 3 stages; small batches gain 5-10%. Split mode wins when q_blocks x kv_heads < ~2x CUs and
  the context spans several segments; fused wins for large batches. Segment 1024 helps small-batch
  long-context slightly; 4096 hurts small batches (too few programs).
- Takeaway: launch tuning alone leaves decode at ~60% of HBM bandwidth vs aiter's ~75-80%; the
  remaining gap is in the load path, not the schedule.
- Applicability: gfx950 Triton paged decode.

### 2026-11-10 — decode load path (does not change bits) — ACCEPTED
- Context: after launch tuning, decode sat at ~60% of HBM bandwidth vs aiter's ~75-80%.
- Change: (1) 32-bit K/V offsets when the cache has < 2^31 elements (int64 `.to()` on the block
  index blocks buffer loads on AMD); (2) interior KV tiles (all keys < seq_len) load without a key
  mask, only the last tile is masked; (3) `.cg` cache modifier on K/V for decode (q_len 1).
- Signal: with retuned launches, 64x4k 232 -> 175 us (aiter 180); 256x2k 414 -> 345 (aiter 392);
  8x32k 237 -> 179 (aiter 186); 32x32k 794 -> 688 (aiter 673); 1x4k 40 -> 47 at segment 2048 but
  44 at segment 1024. All bitwise tests still pass.
- Takeaway: for memory-bound paged decode the load path (buffer loads, no per-key masks on interior
  tiles) is worth ~25%; schedule tuning alone was ~10%.
- Applicability: any gfx950 Triton kernel streaming a paged cache with a per-key block-table gather.

### 2026-11-10 — split-KV segment size and auto-mode
- Signal: segment 1024 vs 2048 (TILE 64): 1x32k 53 -> 40 us, 8x4k 50 -> 44, 32x32k 688 -> 709,
  prefill ~3% slower. With BLOCK_M 128-256 for prefill, the "few programs -> split" heuristic wrongly
  picked split for prefill (1x2048 on 16k: 3012 us split vs 879 fused).
- Takeaway: decode-leaning default is segment 1024; only choose split-KV for decode-length queries
  (q_len <= 16); for split with many programs (> 512) use fewer warps / 1 stage (32x32k: 887 -> 738 us).
- Applicability: choosing split-KV vs single pass in batch-invariant attention.

### 2026-11-18 — decode stays bandwidth-bound at any batch size
- Context: whether larger decode batches make attention compute-bound.
- Signal: batch 256 x 2k context decode ran 347 us for ~2.15 GB of K/V (256 x 2048 tokens x 8 KV
  heads x 128 dims x 2 x 2 bytes), ~6.2 TB/s, close to HBM peak, with 25-50 % MFMA row use.
- Takeaway: each sequence has its own KV, so batch adds programs, not reuse per KV tile; rows per KV
  tile stay GQA group x query tokens. Head packing (read each KV tile once per KV head) and enough
  programs matter far more than MFMA row utilization. The exception is a shared prompt (GRPO), where
  N responses reuse the prompt's KV.
- Applicability: choosing decode tiling and MFMA shape on gfx950.

### 2026-11-10 — launch layout changes bits
- Context: bitwise comparison across (BLOCK_M, num_warps).
- Signal: warps tiling both rows and columns of the score tile, e.g. (32, 4), (32, 8), (64, 8),
  gave different output bits; rows-only or columns-only launches all agreed; LSE always agreed.
- Takeaway: enforce `num_warps <= BLOCK_M / 16` when `BLOCK_M > 16` if decode and training must match.
- Applicability: any Triton attention forward that must be batch-invariant on gfx950.

### 2026-11-19 — visibility intervals, sinks, pruned backward
- Context: per-token visibility [lo, hi] in global key indices (kernel subtracts the sequence's first
  key), per-head sinks folded after all keys, Hq=32, Hkv=8, D=128, bf16, Triton 3.9.
- Signal: decode with a causal mask given as intervals: +0-5% vs the built-in causal path, once the
  paged key starts (exclusive cumsum of seq_lens) are cached on the mask. Computing them per call
  added two small launches, +14% at batch 1 x 4k (57 -> 65 us). Training fwd with intervals +25%
  vs built-in causal (8x4096: 2.57 -> 3.21 ms). Pruning the backward (per KV tile first/last query
  row for dK/dV, per query block key range for dQ) took fwd+bwd from 2.3x to 1.2x of built-in.
- Rejected: splitting the tile loop to skip the interval mask on tiles every row fully sees (exact
  identity, same bits) made the training forward about 2x slower (3.21 -> 4.93 ms), likely from
  four inlined copies of the tile body. One masked loop plus a masked last tile is faster.
- Takeaway: per-step mask metadata belongs on the mask object (one computation per step, reused by
  all layers); do not add loop variants for mask elision in Triton attention without measuring.
- Applicability: masked/varlen Triton attention on gfx950 that must stay batch invariant.

### 2026-11-20 — Primus-Turbo RL attention: schedule sweep with a bit check (does not change bits)
- Context: Primus-Turbo's port (`rl_attention_triton_impl.py`), Triton 3.9, MI355X, llama3-8b /
  qwen3-32b (D=128) and gpt-oss-120b (D=64, window 128, sinks). Swept MODE, BLOCK_M, num_warps,
  num_stages, waves_per_eu one at a time (`benchmark/ops/training/tune_rl_attention.py`), keeping only
  candidates bitwise equal to the default schedule; none was rejected for bits.
- Signal: (1) 1024+ query tokens at D=128 with 256-row blocks were 1.4-2.9x slower than 128 rows:
  training fwd 8x4096 2.56 -> 1.65 ms, prefill 2048 on 16k 2.0 -> 0.79 ms; 64 rows within ~4% of 128;
  at D=64 (gpt-oss) 256 stays fastest. (2) Sliding-window decode under MODE=auto split over every
  segment of the context, though the window reads at most two: fused was 1.7x faster (75 -> 44 us).
- Takeaway: the 2026-11-10 "BLOCK_M 128-256 for prefill" result does not carry over to this kernel
  with masks / sinks / intervals at long queries: cap at 128 for D >= 128. Count segments over the
  keys actually read (window + query length), not over the context, when choosing split-KV.
- Applicability: gfx950 Triton attention forward with windows; any split-vs-fused heuristic.

### 2026-12-03 — Triton RL forward, prefill: what the per-tile cost is, and two bit traps
- Prefill auto split (fixed segments, schedule only): pays only below one fused program per CU,
  without a window and with <= 8 query heads; the fp32 partials (Hq x segments x D per token) and
  smaller blocks lose otherwise (16 heads 1.1-1.3x, 128-key window 1.4-3x). Validate a split rule on
  every model shape: a first "< 2 per CU" rule regressed Qwen3 1.24x and windowed gpt-oss 3x.
- Skipping the causal / visibility mask on tiles every valid row sees is bit-neutral and wins on long
  walks (gpt-oss full attention prefill -9%, training 1x32768 -6%) but loses on 2-3 tile walks
  (window 128, decode: +8 .. +32%) from the extra loops and reductions: gate it on a constexpr.
- The fused prefill loop (D 128, 128 rows, 8 warps, 16x16x32) is VALU-bound: per tile and wave 32
  MFMA vs ~17 v_exp, ~38 packed fp32 ops (+34 mask ops when masked); K / V come in as direct-to-LDS
  async copies (global_load_lds_dwordx4), 256 VGPR + 128 AGPR, 16 VGPR spilled outside the loop.
- `matrix_instr_nonkdim=32` changes the bits in Triton (the score layout moves, and with it the
  lane order of the row max / row sum reductions), unlike raw MFMA chains: treat it as bit-changing.
- Side finding: changing the decode loop's structure alone moved llama3 B1 page-64 decode 49.5 ->
  32.1 us: the small-batch page-64 decode slowness is a codegen / schedule artifact.
