# MoE — Fused Dispatch / GEMM / Combine (Mega MoE)

Lessons from Primus-Turbo's Mega MoE (expert-parallel dispatch, grouped GEMMs over a pool of 256-row blocks per
expert, combine back to the tokens) with a per-expert post RMSNorm after the L2 GEMM (Muse Spark style), bf16, on
gfx950 (MI355X, FlyDSL 0.3.4.1) and gfx1250. Grouped GEMM tuning is in
[`../gemm/optimization-directions.md`](../gemm/optimization-directions.md) §11.

---

## 1. Structure That Constrains Fusion

- **A norm after the GEMM cannot take the routing weight early.** RMSNorm is scale invariant, so the weight
  cannot ride the activation (as the stock stage2 does): `y = Σ_routes p · RMSNorm((act @ w2ᵀ) ⊙ (1 + w))` applies
  `p` per route row after the norm, in the combine's fold.
- **The fused GEMM + combine is block-level, not tile-level.** Tiles go to a local staging buffer and bump a
  per-pool-block flag; combine workgroups wait for all of a block's column tiles, fold a token's routes on this
  rank (whole rows, f32 sum) and push one row home. The fold already sees complete rows, so a full-row norm fits
  there: `round(round(round(y · (1 + w)) · rstd) · p)` per route row before the sum, storing `rstd` for the
  backward (matches a separate norm kernel up to the last bit of `rstd`).
- **The backward needs the H-wide L2 row.** `dl2 = (1 + w) ⊙ (r·p·g − r³·c·s)` with `c = (p / H) g·s` needs the
  saved L2 output (or a recompute); the standard path needs none because its combine is linear. The activation can be
  recomputed bit-identically instead of saved.
- **The norm's backward needs whole rows of dy and s before any dgrad tile,** and its output feeds the dW2 GEMM,
  so it is written to memory anyway: the backward is dispatch -> norm backward -> dgrad unless the norm math moves
  into the dgrad's A load (the open "A on the fly" idea: only two per-row scalars need the whole row).

## 2. What Paid

- **Fold one present route row at a time.** Statically unrolling all top-k route slots costs the absent slots too
  (an empty buffer resource drops the traffic, not the instructions or registers). With top-8 over many experts a
  token has 1-2 routes per rank; skipping absent rows with a warp-uniform `emit_if_then` (one warp folds one token)
  and `make_rmem_tensor` accumulators cut the gfx950 post-norm stage2 forward 3x; reading each row once (kept in
  registers) and 64 combine CUs took it to within 7% of stock.
- **Spread a segment's fold under skew.** Under skewed routing a few segments held all fold rows on 2 blocks each;
  8 parts per segment cut the skewed stage2 forward 14.6 -> 10.6 ms (stock 9.4).
- **Move the cross-GPU rows with TDM** (gfx1250): the dispatch's per-warp CU copy of each token row to the peer,
  replaced by a TDM load into an LDS row and a system-scope TDM store (DeepEP v2's timed redo against queue
  evictions; `tensor_wait(0)` before the flags), cut the MoE block fwd+bwd 2.3% (overlapped post-norm stage2) and
  1.7% (separate), every shape, skewed routing most (-2 to -5%). See the gfx1250 notes §4 (per-wave units).
- **Use the tuned standalone dgrad GEMM.** Turbo's default grouped GEMM was 1.6x slower than FlyDSL's NN grouped
  kernel on the post-norm dgrad.
- **Bucket the compile-time M-tile bound** (it followed the pool's row total and recompiled every step): -32% on the
  MoE block; see [`../../backend/flydsl/pitfalls.md`](../../backend/flydsl/pitfalls.md) §1.

- **Spread each dispatch task's rows over all copy units** (gfx1250 TDM dispatch): tasks (one expert to one rank,
  ~58 rows at Muse EP4) are shorter than a rank's copy units, and handing each task out from unit 0 gave the first
  units one serial row round trip per expert (64 in a row) while the rest idled. Starting each task at the unit its
  send offset points at: dispatch-only -22%, proxy step -1.3%, bit-identical.
- **XCD-banded tile order in the fused kernels** (the grouped GEMM's `xcd_band`, over a run-time tile count): the
  gathered-A Mega tile -4%, fused dispatch + GEMM -5%, proxy step -0.5%, bit-identical. Of the shared grouped GEMM's
  persistent-multicast schedule this was the piece that paid for Mega's 256x256 per-tile launch.
- **A dispatch-only launch as copy-engine peer copies of the whole input** (gfx1250): copy this rank's rows into
  rows `rank * T_max ..` of every rank's receive buffer (the slots the dispatch kernel writes) on a side stream,
  then an epoch flag per source. With top-8 over 4 ranks a token goes to a given peer ~90% of the time, so the
  unread rows cost ~10% extra bytes, while the CU dispatch was bound by its scattered per-route row stores. MXFP8
  Mega step -1.7%, bf16 Mega (unfused dy dispatch) -0.5%, bit-identical. Applies wherever every receiver waits for
  the whole dispatch anyway (no per-expert overlap to lose).
- **Padded-pool wgrad merge: skip the padding runs, one program per row block.** The merge copied the padding rows
  into one shared scratch run and redid its 2G - 1-bound search per 256-byte column slice: -38% merge, step -0.9%.

## 3. What Did Not Pay (and why)

- **Moving the L2 GEMM into the fused GEMM + combine with the norm there** (gfx1250): removed the compiles but cost
  5-10% on shapes that never compiled, because the fused GEMM in its default config ran ~1.7x slower than the tuned
  generic one. Profile per kernel before fusing; do not put full-row reductions in a latency-bound combine.
- **Norm row reductions in FlyDSL with one warp per 4096-wide row** ran ~1.5x slower than Triton's 16 warps per row;
  give a row this wide the whole workgroup (LDS cross-warp sums).
- **Fusing the dy dispatch with the norm backward** (gfx950): experts become ready together and late, so little
  overlaps; small rows pay the barrier overhead.
- **Dispatch + norm + dgrad in one launch, roles in the grid** (gfx950): every role pays the GEMM's LDS (one
  workgroup per CU). Grouped roles start the GEMM late; per-block interleave lets spinning GEMM tiles starve the norm
  workgroups (1.3-1.9x slower).
- **Persistent comm + worker launch with task queues** (gfx950): correct and deterministic after removing every
  lane-divergent branch from the worker path (see the FlyDSL pitfalls §4) and moving to 128-row dgrad tiles to stop
  spills; it beat the separate steps on uniform routing (2.41 vs 2.74 ms) but lost on skewed routing, where the
  dgrad dominates and the 128-row tiles are slower than the standalone kernel's 256-row tiles.

- **Building the dgrad's A (dl2) on the fly** (gfx950, 256x256 NN tile, dy and L2 rows through registers, norm
  slices in the tiles, dispatch in the same launch): correct, but 1.4-2.4x slower than materializing dl2 with a
  Triton pass. Per Muse uniform ablation: the elementwise dl2 math recomputed once per N tile (16x) ~0.8 ms, the
  register-path A loader over the DMA tile ~0.76 ms, the in-tile norm slices ~0.3 ms (6 / 4.4 / 2.7 ms skewed).
  Building an operand on the fly pays only with a small recompute factor and register room in the tile.
- **A deferred operand piece must not cross into a block that reads it before a barrier.** Writing A pieces to LDS
  at flush points instead of at the DMA's issue point left chunk 1's half 0 pending until the end of iteration 0,
  but iteration 1 reads it before any barrier: wrong, nondeterministic GEMM output. Found by deferring one operand
  half at a time (`sync0` / `sync1` switches) while the immediate-write variant stayed correct.

- **A persistent tile walk for the Mega tile** (gfx1250, 256x256, one workgroup per CU, per-tile launch otherwise):
  +5-10% alone (static walk and a dynamic tile counter alike); with the next tile's k-tile 0 prefetched during the
  epilogue (C staged in buffer 1, free when the k-tile count is even) back to the per-tile launch, not below; B
  multicast clusters on top, and per-tile A / B multicast clusters, within ~1%. The hardware's dynamic workgroup
  placement already overlaps a tile's prologue with the previous tile's epilogue at 1 workgroup per CU.

- **Where the fused GEMM's gap to the tuned standalone grouped GEMM comes from** (gfx1250 bf16, Muse latent MoE
  shapes, ~512-1024 rows per expert; one-GPU micro-benchmarks, every variant bitwise equal): of the fused dispatch +
  GEMM launch's ~17% over the tuned standalone, ~9 points are the standalone's persistent-cluster stack (persistent
  tiles, store / next-tile k-tile 0 overlap at the seam, cross-k-step prefetch, TDM dealing, 2x4 multicast; multicast
  alone 2.4-5%), ~1.3 the LDS co-scheduling depth (3 vs 1), ~2 the Mega tile's own pipeline against the plain
  standalone one, 1-3 the TDM gather of A (4 with 32-bit indices), the rest the dispatch workgroups sharing the
  launch. Tile walk order, wave grid (4x2 vs 2x2), dispatch CU share and the per-expert flag waits are noise. The
  stack's members only pay together (the standalone refuses most single removals), which is why porting one of them
  at a time into the Mega tile did not pay.
- **A persistent GEMM does not survive sharing the GPU with the dispatch.** Bound for a fused launch on the tuned
  persistent grouped GEMM: the dispatch-only launch on a side stream issued first, the standalone GEMM on the main
  stream. It hid only a quarter of the dispatch and was slower than the per-tile fused Mega launch (+7% L1 fwd,
  +24% L2 dgrad): with 1 workgroup per CU, the workgroups on the CUs the dispatch holds start late and the static
  partition waits for them. Keep per-tile launches where comm shares the launch; the persistent stack fits only
  launches whose comm runs after the GEMM (GEMM + combine).
- **A fused GEMM + combine with fold-before-push keeps the combine as a tail.** A fold chunk needs every local route
  of its tokens, and those sit in pool blocks across the whole pool, so the chunk's last block finishes near the
  GEMM's end; lead combine workgroups mostly wait and take CUs from the GEMM (+7% at 64 of them).

- **The MoE under a micro-batch overlap schedule (Megatron's a2a overlap) with a CU combine** (gfx1250 MXFP8,
  dispatch on copy engines): bitwise right, but +1% step. Only ~40% of the comm stream's time overlapped compute,
  and under contention the fold-before-push combine ran ~25% slower and the other micro-batch's dense GEMMs ~40%
  slower. An overlap needs comm that leaves the CUs alone (copy engines for the combine too); fewer combine
  workgroups made it worse.

## 4. Correctness and Measurement

- **Time the Mega tile with the fused kernels' settings.** The standalone Mega tile launcher used by the tile tests
  runs `issue_first` and `lds_cosched` off, ~5% slower than the tile as the fused launches run it (both on).
- **Decompose a fused launch with ablations, not subtraction.** "fused - comm-only" suggested the GEMM + combine
  tile ran at the standalone speed; a micro-benchmark of the dense tile showed it +11-14% slower. Ablate in the
  kernel (skip a wait, drop a role) or time the tile alone.

- **dW1 race in a variable-K tile:** the pipeline prefetched gathered rows past the group and pulled stale data into
  L2; mask row indices past the group to the out-of-span sentinel.
- **Reallocating the symmetric buffer:** reuse the heap when the new layout fits and destroy collectively. Anything
  else holding symmetric memory per heap (flags of a copy-engine push) must be owned by the heap and destroyed with
  it, collectively: left in a module cache, the old one is freed by `__del__` with no barrier while peers still map
  it, and the next allocation or the workers' exit hangs.
- **Splitting the MoE into a schedule's nodes** (dispatch / experts / combine as separate autograd functions under
  Megatron's a2a overlap): (1) autograd runs a backward on its forward's stream, so run the comm pieces' forwards on
  the comm stream or their backwards race each other on the heap; (2) every tensor handed across the two streams
  needs `record_stream` on the reader; (3) the schedule frees node inputs after forward (`free_input`): pass a fresh
  carrier between nodes, and keep the combine node's input if the combine saves it; (4) a weight passed to a piece
  only for its shape adds a second autograd edge whose hooks (DDP's grad-ready) then fire with no gradient: pass
  it detached.
- **One shape per process** for symmetric-buffer suites (`hipIpcGetMemHandle: invalid argument` on re-create; one
  stalled shape aborts the rest); time the DeepEP path alongside as a drift check.
- **Data another CU writes in the same launch needs an acquire after the flag wait** (see [`../../hardware/gfx950/kernel-implementation-notes.md`](../../hardware/gfx950/kernel-implementation-notes.md) §9).
