### 2026-11-14 13:20 round-2 — ACCEPTED
- Context: gfx1250 FlyDSL bf16 variable-K wgrad (non-persistent path, accumulate=1), OUT 4096 x 4096, 32-64 experts, 512-2048 rows / expert.
- Signal: group_m 4-8 plus num_xcd 8 / xcd_band 256-512 cut the fc2 wgrad by 24-51% (bit-identical); OUT 8192 x 4096 (fc1) did not move. Small bands (16, 32) are slower than the default.
- Takeaway: on gfx1250 the tile walk order of a grouped GEMM with few hundred tiles per expert is a first-order knob; try XCD band >= 256 with group_m 4-8 before deeper changes.
- Applicability: grouped GEMMs whose per-expert tile count is a few hundred; also time candidates in a paired A/B in one process: run-to-run drift on MI455X was +-5-9%, and a sweep that clones multi-GB outputs between timings inflated the default's time by ~30%.
### 2026-11-14 13:35 round-3 — ACCEPTED
- Context: gfx1250 FlyDSL bf16 NT / NN grouped GEMM, Muse Spark shapes (N, K 4096-8192), 32 / 64 experts, 512-2048 rows / expert.
- Signal: the MiniMax-M3 persistent multicast keys transfer (fwd fc1 +5-11%, dgrad +3-9% at >= 1024 rows, paired). At 64 experts the NT set is refused ("nt_seam bit 2 needs ... tt_dec or vec_dec"): vec_dec is dropped above 32 experts, and tt_dec in its place launches and keeps the gain. At 512 rows / expert the persistent sets give nothing on dgrad.
- Takeaway: when transplanting a keyed NT set to > 32 experts, swap vec_dec for tt_dec. Validate with a paired A/B: single-op sweeps showed +20-37% for the same sets.
- Applicability: NT / NN persistent sets on gfx1250; not the variable-K path.
### 2026-11-14 13:52 round-4 — ACCEPTED
- Context: gfx1250 FlyDSL bf16 variable-K wgrad, accumulate=1 into fp32 main_grad, OUT 8192 x 4096, 512-2048 rows / expert.
- Signal: the default 256 x 256 tile runs one workgroup per CU, so each tile's main_grad read-modify-write epilogue idles the CU's compute; a 128 x 128 x 64 tile (~144 KB LDS) runs two per CU: +37% at 512 rows / expert, +11-19% at 1024-2048.
- Takeaway: for epilogue-heavy GEMMs (fp32 RMW output), trade tile size for two workgroups per CU before attempting persistent-epilogue overlap.
- Measurement: time candidates in step mode (all ops of the layer in training order, A / B alternating). One op called 20x back-to-back misreported the untuned wgrad by up to 30% vs its time inside the sequence.
### 2026-11-17 rounds 5-6 — ACCEPTED (revert + drop)
- Context: the round-4 keys and the fwd fc1 keys at 512 / 1024 rows, re-measured on a production node (the earlier rounds ran on a pre-production node).
- Signal: several keys that won on the first node lost on the second; reverting them and dropping the fwd fc1 entries at 512 / 1024 rows was a net gain.
- Takeaway: config keys tuned on one node or driver stack are hypotheses on the next; re-validate every key on the node the numbers will be reported from before stacking new work on it.
- Applicability: any keyed config table on young hardware / software stacks.
### 2026-11-17 round-7 — ROLLED BACK
- Context: persistent variable-K wgrad with the fp32 main_grad accumulate (old value through LDS), plus a C-prefetch knob.
- Signal: bit-identical and correct, but no gain over the non-persistent accumulate path with its tuned tile.
- Takeaway: once the epilogue-heavy wgrad runs two workgroups per CU, a persistent accumulate path has little left to hide; do not expect persistence to beat occupancy here.
### 2026-11-17 rounds 8-9 — ACCEPTED
- Context: fwd fc2 and dgrad fc1 / fc2 at 512-1024 rows; accumulating wgrad fc1 / fc2.
- Signal: LDS co-scheduling (`lds_cosched 3`) with `issue_first 1` won on the forward / dgrad; `lds_cosched 2` on the accumulating wgrad; all bit-identical against the keys turned off.
- Takeaway: LDS-read / WMMA co-scheduling depth is shape-family specific; sweep it per op (fwd, dgrad, wgrad) at every production row count instead of copying one op's value.
- Measurement: step mode (every op of the layer in training order, A/B alternating), an fp32 reference check and a determinism check (repeated calls give the same bits).
### 2026-11-21 round-10 — ACCEPTED
- Context: config tables keyed on exact `(N, K, avg_m)` with `avg_m = rows // experts`.
- Signal: real routing gives row counts between the tuned keys, so exact lookup silently fell back to defaults for most production batches; a log-scale nearest-key lookup within a factor of sqrt(2) of a keyed row count (scoped to one model's `(N, K)` pairs) recovered the tuned gain at the midpoints too.
- Takeaway: key tables on a runtime row count need a tolerant lookup, or most real calls miss; test midpoint row counts explicitly, and keep other models' keys exact unless they are tuned for it.
- Applicability: any per-shape config table indexed by a data-dependent dimension (rows per expert, tokens).
### 2026-11-28 Mega MoE campaign round 4 — ACCEPTED
- Context: the bf16 NT / NN grouped GEMM used on a Mega MoE pool (each expert's rows padded to whole 256-row blocks), whose total row count changes every step under real routing.
- Signal: `M_TILES` (the M-tile upper bound from the total row count) is a compile-time constant of the NT / NN kernels, so nearly every step compiled a new kernel: medians full of JIT time, and in a multi-rank job ranks compiling different variants stalled each other until an NCCL watchdog fired. Rounding `M_TILES` up to a multiple of 16 (the extra tiles decode as dead) removed it: -32% on the MoE block fwd+bwd, no shape slower, skewed routing included.
- Takeaway: grep every compile key for values derived from a per-step size (row totals, pool sizes) and bucket them before tuning anything else; a gate suite that suddenly runs several times faster is a hint that compiles dominated it.
- Applicability: any JIT kernel (FlyDSL, Triton constexpr) whose constants follow data-dependent sizes.
### 2026-11-28 Mega MoE campaign rounds 5-6
- Context: variable-K wgrad with accumulate=1 into an fp32 main_grad (OUT 8192 x 4096 and 4096 x 4096), 512-8192 rows per expert, timed inside the full MoE block step.
- Signal (rolled back): the 128 x 128 x 64 tile from round 4 above, combined with the later `lds_cosched 2` keys, is refused (level 2 needs more matrix ops per sub-step than that tile has); with `lds_cosched 1` it was +1% to +11% slower, worst at many rows per expert.
- Signal (accepted): keeping the 256 tile and `lds_cosched 2` and adding `group_m` 4 (8 for the 8192 x 4096 output at >= 4096 rows per expert) was bit-identical and +2-12% on the op, -2.3% on the block. XCD band remaps (`num_xcd 8`, `xcd_band` 128-512) helped small cases but cost up to +6.5% on the 8192 x 4096 output at many rows.
- Takeaway: tile-shape wins do not survive a later knob that the new tile cannot take; re-sweep the cheap schedule knobs (group_m first) on the current keys before changing the tile.
### 2026-12-05 correctness gate for config / key changes
- Context: keyed config sets (tiles, persistent walks, multicast clusters, tile order) of the gfx1250 bf16 grouped GEMM.
- Rule: a candidate set may round differently from the current keys or the untuned path; the gate is the fp32 reference check plus determinism (three repeated calls give identical outputs). Earlier campaigns and Turbo's key tests also required bit-identity to the untuned path, which needlessly excluded tile and accumulation-order changes; the tests now check the reference and determinism instead.
