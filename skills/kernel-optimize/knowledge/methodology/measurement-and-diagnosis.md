# Measurement, Diagnosis and Campaign Practice

Lessons that hold across GPUs, ops and backends, gathered from kernel campaigns on gfx950 (MI355X) and gfx1250
(sparse-MLA forward/backward, grouped GEMM, Mega MoE, paged attention, fused elementwise). GPU-specific measuring
notes (counters, cycle stamps, clocks) are in `hardware/<gpu>/kernel-implementation-notes.md`.

---

## 1. Timing

- **Interleave A/B in one process and take min or median.** The first kernel timed read 1.5-4% slow in an A/A
  check; small shapes swing ±15% run to run; machine drift of ±1.5% per day is larger than many real wins. Alternate
  the order (ABBA...).
- **Time inside the step, not in a tight loop.** One op called 20x back to back misreported a GEMM by up to 30%
  against its time inside the layer's op sequence. Time candidates in step mode: every op of the layer in training
  order, A / B alternating.
- **Sequential sweeps bias against candidates.** Timing the default first and each candidate after it read a
  re-timed copy of the default 0-8% slower than its first timing: a real 3-5% win showed as flat. Put the default
  in the candidate list as a control and time round-robin in rotated order over several rounds.
- **Measure the clock under load before blaming power.** Busy cycles (`GRBM_GUI_ACTIVE`) over the kernel's time
  give the clock the GEMM actually ran at; the counter sums over XCDs (divide by their count), and the dispatches
  must be filtered by kernel name (operand-setup kernels also pass a cycle threshold and misalign the chunks).
  Low-precision (MX8) GEMMs ran at the same clock as bf16 ones or higher, so their gap to a projection was
  kernel efficiency, not power.
- **Ablations and diagnostics rotate inputs too.** A "without probs" variant timed on one input set while the real
  path rotated three read 25 % faster than it was (cache-resident inputs) and suggested the data path already beat a
  reference; with rotation it was at par. Give every timed variant the same input rotation.
- **Fresh allocations.** Reusing one output buffer across timing iterations skews store-heavy kernels by 6-10%;
  a sweep that clones multi-GB outputs between timings inflated the default's time by ~30%.
- **Small ops: device time from a trace,** not CUDA events around the Python call (launch and autograd overhead
  dominate; a small fused op read ~2x its trace time).
- **Rebaseline after moving nodes, drivers or compilers.** Two nodes of the same model differed by ~2%; keys tuned on
  a pre-production node lost on the production one; a compiler bump cost ~5% with the same source. Re-validate
  every tuned key on the node the numbers will be reported from. Campaign rounds run as separate cluster jobs
  land on different nodes: long-context decode cases moved 7-14% between jobs with an unrelated change (MI355X,
  FlyDSL paged decode, 32k keys, batch 16-256). Decide each round on a same-job A/B against the accepted code.
- **Bandwidth ceilings: sweep a stream kernel with the op's exact traffic, then hold the best config.** For a
  memory-bound op, a copy of its access mix with the math removed (same streams, widths, NT hints) over packs in
  flight, block size and grid layout gives the reachable ceiling; time the best config back to back for seconds to
  rule out a cold-start number. A plain copy or read-only sum over- or under-states a mixed read / write op.
- **Cross-check a compiled baseline against the training trace.** A `torch.compile` region timed alone ran ~2x
  slower than the same kernel in the proxy trace (others matched within ~10 %): project gains from the trace's
  per-call time when they disagree, and say so.
- **Window-edge overcounts in per-step trace breakdowns.** A profiler window of N `ProfilerStep` markers can hold N+1
  launches of a once-per-step kernel (the optimizer): dividing by N overstated it 1.5x. Count per-step kernels'
  launches before dividing; per-micro-batch kernels are unaffected.
- **Host cost counts.** Per-call host work (cumsums, metadata kernels) dominated short decode kernels; measure with
  metadata recomputed per call. A cache keyed on tensor identity hides that cost and never hits in training.

- **A config sweep must launch exactly what the launcher will.** A sweep that called the kernel directly ran a
  bf16x6 tile with 2 stages (160 KB LDS) and found 0.72x; the launcher clamps that path's stages to its LDS budget
  (1 stage), and the adopted config was +5-7%. Route sweep launches through the same clamps, or read the compiled
  `num_stages` / `shared` back.
- **Noise floor for microsecond kernels.** Identical code moved 0.4-0.7 us (6-10% of a 6 us decode GEMM) between
  processes in one job; gate regressions on both a relative and an absolute threshold (here >= 5% and >= 1 us).

## 2. Correctness Gates

- **Reference accuracy plus determinism, not bit-identity to the previous config.** A candidate config (tile,
  persistent walk, accumulation order) may round differently from the current one; the gate is an fp32 (or fp64)
  reference check plus determinism (repeated calls give identical bits). Requiring bit-identity to the untuned path
  needlessly excludes tile and order changes.
- **Integer-valued operands make low-precision GEMMs exact.** Small integers with power-of-two block scales sum
  exactly in fp32, so every tile / cluster / pipeline config must match the default bitwise: one equality check
  proves correctness and determinism across configs. It does not validate a change to the shared path itself
  (every config then runs it): keep the reference tests for that.
- **Judge a rounding-order change against fp32, not another bf16 kernel.** A lazy rescale dropped SNR vs a Triton
  oracle from 57-83 to 52-62 dB but moved only 53.8 -> 53.4 dB vs fp32 (cap 55.6 dB for bf16 output): the oracle
  shared the rounding that was removed. Same for delta = rowsum(P∘dP) (dsink went 55 -> 127 dB vs fp32).
- **Replacing a `torch.compile` region: gate against the eager formula, not the compiled output.** Inductor keeps a
  fused region's bf16 intermediates in fp32, so a kernel with the eager (HF) roundings differs from it on up to a
  quarter of the elements; against an fp64 reference with those roundings it matched the eager formula's errors (see
  `ops/norm/optimization-directions.md` §3). Scale ulp errors of a cancelling sum by the terms' magnitude.
- **Replacing eager routing ops bit for bit: reproduce torch.topk's tie order, the reduce order and no FMA.** For a
  fused MoE routing kernel (sigmoid top-8 of 256): `scores.sum(-1)` over [T, 8] fp32 summed as
  `((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7))`; `torch.sigmoid` = `1/(1+exp(-x))` with OCML's `exp` (`tl.sigmoid` differed
  on 7-24 % of elements); `torch.topk(sorted=True)` = a stable merge sort then `bitonicSortKVInPlace` with 32 slots
  (k = 8), which reorders equal values — a table over the 2^(k-1) tie patterns, built by replaying the network,
  matched 18k tie-heavy rows (the order of the k ones of a 0/1 map is its all-tied entry, not ascending); and Triton's
  default FP contraction (FMA) broke the written-out backward on rare rows until `enable_fp_fusion=False`
  (ROCm torch 2.17, Triton 3.9, gfx1250, 2026-12).
- **Bit-exact against the previous round's snapshot** when the change should not touch the math: it catches races
  and indexing bugs that SNR gates miss, and confirms an untouched path (identical ISA).
- **ulp gates are ill-posed after cancellation** (RoPE outputs): use mismatch rate + SNR + max |d| <= 2 bf16 ulps
  of the row's max. Seed the gate inputs; unseeded gates flip on borderline cases.
- **Benchmark the inputs production builds.** A sparse attention bench with random indices was 99.8% valid; the
  real indexer left ~45% of slots empty (trailing -1s), and a per-token loop bound cut the backward 35%. Validate
  MoE on skewed routing, not only uniform; build masks, sort order and -1 placement the way the producer does.
- **Bitwise replacement of eager ops needs every eager rounding step** (e.g. `aten.tanh_backward` rounds `1 - t*t`
  to bf16 before the product; divisions need `div_rn`). When the reference library's rounding varies by version,
  detect the mode and check the fused path once against the path it replaces at first use.
- **A self-gated fusion can be off without a trace: confirm it runs in the real job.** A fused soft-cap + cross
  entropy that keeps the original path when its preconditions fail was off for weeks: a library upgrade made its
  enabling patch return early (TE now built the gradient itself), and the training schedule with all-to-all overlap
  (Megatron's combined 1F1B) calls the model's `_postprocess` without `forward()`, where the switch was set. Neither
  path logged a mismatch. Grep the run log for the fusion's "in use" line and the trace for its kernel names; a
  profile still showing the unfused kernels is the cue (Muse Spark LM head, gfx1250, 2026-12).

## 3. Attributing Cost Before Building

- **Ablate by deleting work, timing only.** Patched copies that drop one stream or phase (results wrong, timing
  valid) bound what each component can be worth. With buffer descriptors, `num_records = 0` keeps the instructions
  and removes the traffic. Pitfalls: removing a result store lets the compiler delete every op that fed it (store
  to an OOB offset instead); a gather where every slot reads one row is an L2 hotspot; reused fragments can make
  chains identical and merged (count matrix ops in the ablated ISA); closures built in a loop late-bind the loop
  variable (bind it as a default).
- **Warm vs cold in a graph tells memory from instruction latency.** Replay one call on the same pages (L2-hot) and
  calls on disjoint pages (cold) in HIP graphs: a small-batch paged decode read 40.8 vs 40.9 us, and pre-touching
  the pages before the kernel saved nothing, so its time was the per-tile instruction chain, not the loads.
- **Loads-only vs compute-only tells bandwidth from latency.** On a block-scaled (MX8) GEMM the loads-only copy
  (no matrix ops) took 92-97% of the real time and the compute-only copy (no global loads) 72-77%: compute was
  already hidden under the load path. Then vary the reuse: 2x2 multicast cut the load path ~19% against none,
  larger clusters did not help further, and a deeper pipeline (4 single-K stages vs 2 double-K) did: latency-
  bound, not bandwidth-bound. But "loads-only" kept the LDS fragment reads and barriers, so it did not say which
  latency: split it further before choosing a lever. A finer ladder on the same GEMM (vs the real kernel): no
  workgroup barrier 0%, no cluster barrier +7% (slower), no LDS reads -11%, no TDM refills -15%, neither (WMMA
  floor) -33%. Read the remaining times, not only the deltas: refills + barriers + WMMAs without LDS reads still
  took 89% of the real time, and refills + reads without WMMAs 98%, so the tile-load path set the pace and the
  matrix ops hid under it. Then test locality: making every load an L2 hit (all workgroups on one tile, or one K
  slice reloaded) was 13-26% slower (channel hot-spotting), so it was not DRAM latency either: the per-CU tile-load
  path itself (TDM issue / ingest) is the limit, which multicast and locality do not remove.
- **Check a schedule idea in the ISA before timing it.** For each `s_wait_dscnt N` in the steady loop, the DS
  counter retires in order, so all but the N youngest DS ops must be done: count the matrix ops between the youngest
  of those and the wait (its cover). On a FlyDSL MX8 GEMM every wait already had 12-20 WMMAs of cover, and moving the
  next stage's fragment reads in the source changed no issue position (the sched_group hints spread them 2 per
  WMMA): the timing was flat, as the static pass predicted. More cover needed registers the kernel did not have.
- **Remove half of a cost to tell latency from bandwidth.** Removing only the A (or only the B) fragment reads
  gained 2-6%, all reads ~11%: not proportional to bytes (not bandwidth) and not one operand (not its bank
  conflicts). Their cost was their interaction with the tile-load path, not their own latency: they already had
  12-20 matrix ops of cover each (see the static check above).
- **Ablate every stream, including the output store.** The "obvious" gather target was hidden and the store was
  not, more than once; an epilogue skipped in an ablation set turned out to be the largest cost.
- **Ablation savings are not additive across rounds.** After any round that changes memory traffic, re-profile
  before choosing the next lever.
- **Profile each kernel before fusing or tuning the one you assume is slow.** A fused GEMM + combine lost to a
  tuned standalone GEMM plus a cheap separate pass (its default-config GEMM was 1.7x slower); a split-decode's merge
  launch, not the streaming programs, was the slow part.
- **Count bytes and write out the register budget first.** A "near the byte floor" verdict used torch copy bandwidth
  as the roof (a tuned stream kernel reached ~2.4x more); a head re-split could not shrink accumulators that cover
  rows x columns regardless of the split.
- **Diff instruction histograms against a sibling kernel.** Comparing the hottest loop's mnemonic counts against a
  kernel that is not affected found compiler-inserted waits and register-bank switches in minutes.

## 4. Overlap and Side Streams

- **A side-stream kernel only runs where the main kernel leaves CU slots.** Beside a kernel that holds every CU,
  "overlapped" work costs about its standalone time; a chain of small torch launches is the worst case (each waits
  for a slot: six elementwise ops took 340 us vs ~20 us alone; one fused Triton kernel took 25 us).
- **A/B the end-to-end op before optimizing overlapped work,** and check in the timeline that the side chain's end
  gates something (a 6x faster side kernel moved the step 0.2%).
- **Fusing communication with compute does not hide much when consumers wait for producers that run late.**
  Rows that become ready together and late leave little to overlap; in one launch every role pays the heaviest
  role's LDS (one workgroup per CU), and spinning consumers starve producers that need a CU.

## 5. Multi-Rank and Hangs

- **Fail fast.** Give every multi-rank test a short per-case timeout (a hung collective otherwise waits the
  framework's default for minutes per case). Heap poisoning, collective buffer swaps and fail-fast timeouts are in
  the `verify-accuracy` skill.
- **Run shapes that re-create a symmetric buffer in separate processes** (a second shape in one process can fail
  with `hipIpcGetMemHandle: invalid argument`, and one stalled shape aborts the rest).
- **Locate a hang without changing the kernel.** Record an event after each launch; from a watchdog thread, query
  the events (non-blocking) and copy the kernel's queue / counter / flag tensors on a new (non-blocking) stream into
  pinned host memory. That tells which kernel is stuck and how far its work got. Instrumentation inside the kernel
  can move the timing or the register allocation enough to hide the bug.
- **Python stacks of a hung host:** `faulthandler.dump_traceback_later(t, repeat=True, file=f)` into its own file
  (an autotuner or library may have redirected fd 2).

## 6. Campaign Practice

- **Shape-specialized kernels beat tuning the general one.** The largest single jumps came from structure in the
  inputs (a fixed window, a small shared pool: load shared rows once per block, accumulate on chip, drop an
  intermediate and its sort). Ask which inputs a cheaper special case covers.
- **Match the hardware model before micro-tuning.** Rebuilding around the hardware's preferred layout (e.g. one wave
  per SIMD with more work per wave on gfx1250) was the step change after tuning the old layout plateaued.
- **Stores matter as much as loads; remove whole passes, not cycles; skip work the indices say is dead.** Small
  host-side torch epilogues add up to 3-5% of a sub-millisecond kernel; fold them into an existing launch.
- **Gate changes to the shapes they help,** and check every shape, not the geomean (a geomean gain hid a 2-4%
  regression). Keep the other path's code and ISA identical so the round is safe to accept.
- **Re-sweep after a kernel update.** A verdict like "persistent loses at small row counts" or a tile-shape win can
  be specific to the kernel version it was measured on; cheap schedule knobs first.
- **Ideas do not transfer by default.** Paired waves sharing fragments, FA3-style softmax under the matrix ops,
  thresholded lazy rescale, persistent workgroups for short ragged work and custom sort kernels all lost on the
  hardware they were tried on. Measure on the target.
- **Library primitives are often good enough** for CSR builds: `torch.searchsorted(sorted_keys, arange(n+1),
  out_int32=True)` after a stable sort builds row pointers with no host sync (`bincount` syncs); int16 keys halve
  the radix passes when the key range allows. Several inverses over slices of one map come from one sort with
  composite keys `slice * num_rows + row`.
- **A sweep harness that re-implements the launcher drifts silently.** A config sweep that prepared operands itself
  (pre-split planes, mask flags) kept doing so after the launcher changed: for four sweeps one precision's kernel read
  a bf16 plane as the fp32 operand and no K-mask flag was passed, so the tables picked from it were wrong (a SPLIT
  "losing at decode" was really 0.85x faster). Drive candidate configs through the launcher's own preparation
  code, and assert that the launcher's default config reproduces the launcher's bits before timing anything.
- **When a choice changes the result bits and its best value depends on the workload, ship it as a user setting
  plus a tuner.** For a split-K width that trades decode latency against large-batch traffic, an env var with
  tuned tables per value and a script that times the user's shapes weighted by calls per size beats any fixed
  default.
- **Compile for gfx1250 without a GPU to read layouts and ISA** (when the GPU queue is long): Triton
  `triton.compile(ASTSource(fn, signature, constexprs, attrs={(i,): [["tt.divisibility", 16]]}),
  target=GPUTarget("hip", "gfx1250", 32), options={"num_warps": w})` then `asm["ttgir" | "llir" | "amdgcn"]` (pass the
  divisibility attrs, or the layouts are unvectorized and wrong); FlyDSL with `HIP_VISIBLE_DEVICES=` `COMPILE_ONLY=1
  ARCH=gfx1250 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=...` (fake pointers via `flyc.from_c_void_p`, stream 0) dumps
  `21_llvm_ir.ll` / `22_final_isa.s`. Register counts, layouts and op sequences match the runtime compile.
