# FlyDSL — Pitfalls and Toolchain Notes

Measured failures and toolchain behavior from FlyDSL campaigns on gfx950 (MI355X) and gfx1250, mostly FlyDSL
0.3.4.1 (LLVM 24) with notes on 0.5.5. Each item says how it showed up, so it can be re-checked on a newer
release. Authoring rules that hold on every version are in [`programming-model.md`](programming-model.md) §4;
GPU-specific compiler behavior is in `hardware/<gpu>/kernel-implementation-notes.md`.

---

## 1. Compile Cache and Compile Keys

- **The disk cache can serve a stale kernel.** FlyDSL 0.3.4.1's disk cache (`~/.flydsl/cache`) keys on the jit
  function's arguments, constexprs and a globals prefix, not on the source of helper modules the kernel body calls.
  Two code versions run in one container can reuse the first one's binary: a "passing" variant was the old kernel
  (confirmed). A/B code versions with `FLYDSL_RUNTIME_ENABLE_CACHE=0` and a fresh `FLYDSL_RUNTIME_CACHE_DIR` per
  variant, or in separate containers.
  Mechanism (`_jit_function_cache_key`): the key hashes the `@flyc.jit` launcher's source plus the same-dir functions
  named in the launcher's own `co_names` / closure. A `@flyc.kernel` defined *inside* the launcher is neither, so
  everything it calls (a shared tile function, an `ep_intranode` helper) is outside the key; even the launcher
  module's other code is. Check: two trees' cache dirs with identical `<launcher>_<hash>/<args>.pkl` names will serve
  each other's binaries. Confirm what ran from `FLYDSL_DUMP_IR=1 FLYDSL_DEBUG_DUMP_ASM=1` ISA (e.g. count the
  instruction the change introduces). Over a shared cache such an A/B reads "parity" whatever the change does.
- **Compile-time constants from per-step sizes recompile every step.** A grouped GEMM's M-tile bound (from a MoE
  pool's total row count) was a constexpr, so nearly every training step compiled a new kernel; in a multi-rank job
  ranks compiling different variants stalled each other until an NCCL watchdog fired. Rounding it up to a multiple
  of 16 (extra tiles decode as dead) gave -32% on the MoE block. Grep every compile key for values derived from row
  totals, pool sizes or padded token counts and bucket them. A gate suite that runs several times faster after the
  fix is the tell. The same applies to Triton `constexpr`s.
  - **Better: make it a launch argument.** Bucketing still compiles one kernel per bucket, and a row count that
    varies per call and per rank (EP > 1) still hits many buckets: a gfx950 BF16 grouped GEMM keyed on the M-tile
    count made a Muse Spark SFT step at EP 8 take minutes. Passing `total_tiles` (and the grid size) at launch left
    one kernel per (N, K, G, tile config), with unchanged kernel time.
  - **The super-tile decode is what usually pins the count.** `group_m_tile_decode(tile, n_blocks_m, n_blocks_n,
    group_m)` reads `n_blocks_m` only to shrink `group_m` to a divisor of it. Pad the runtime tile count up to a
    multiple of `group_m` and pass `group_m` as `n_blocks_m`: the decode is then independent of the real count. The
    padding tiles must decode as empty (0 rows in the tile table, and the kernel clips each tile to its row count).
  - The tile walk order may change (no more shrunk `group_m`), which is scheduling only: bits stay the same as
    long as each output tile is still one workgroup over the full K (no split-K).
  - Dropping a compile-time parameter changes the compile / launch signature: grep every caller, including other
    frontends (a JAX wrapper kept the old signature and broke, untested, while the PyTorch path was updated).
- **`flyc.compile(launch, *args)` executes the launch once.** A wrapper that compiles and then calls runs the kernel
  twice: harmless for overwrite kernels, wrong for accumulating ones (return after compiling).

## 2. Buffer Descriptors and Masks

- **Masked buffer ops are unsafe on max-size resources.** Turbo's `buffer_store(..., mask=m)` /
  `buffer_load(..., mask=m)` redirect masked lanes to offset `0x7FFFFFFF` and rely on the resource bounds to drop
  them. On `create_buffer_resource(..., max_size=True)` (num_records `0xFFFFFFFF`) that offset is in bounds: every
  masked lane writes 2 GB past the base. Symptom: memory corruption and a silent SIGABRT minutes later with empty
  stderr. Masked ops need a bounded resource (`max_size=False` / `num_records_bytes=`), e.g. bounded to the
  program's own slot of a workspace.
- **A descriptor built from a VGPR value becomes a waterfall loop.** A raw DMA descriptor whose base came from a
  vector load produced 160 readfirstlane/saveexec waterfall loops. If the value is uniform, pin it with
  `readfirstlane` (Turbo: `_readfirstlane_i32`). It hides in derived values too: a paged decode tile's descriptor
  (page base + key count, the count from a vector-loaded sequence length) put a waterfall around each of 32 K/V DMAs
  per two tiles (128 `v_readfirstlane`, 32 `s_and_saveexec` in the hot loop); readfirstlaning base (i64) and record
  count cut small-batch decode 15% (MI355X, FlyDSL 0.3.4.1). Count `s_and_saveexec` in the hot loop.
- **`num_records = 0` is a free switch.** Loads return zeros and stores drop with no memory traffic: use it to
  cancel a speculative prefetch on the last iteration without an `scf.if`, and to ablate memory streams.

## 3. Control Flow and the AST Rewriter

- **`emit_if_then` passes positional arguments to the body.** Bind loop values through a factory
  (`lambda *_: f(v)`), not a default argument.
- **The rewriter cannot carry Python objects through dynamic loops or ifs.** A helper object built before an
  `scf.for` / `scf.if` and used inside fails to trace or is treated as reassigned. Use `emit_for` / module-level
  helpers, and pass IR values in. A `Vec` element used in scalar arithmetic needs
  `fx.arith.ArithValue(fx.as_ir_value(x))`. One `SharedAllocator` per kernel: extend the storage struct instead of
  adding a second allocator.
- **Branch arms that yield constants become per-iteration selects.** A wave-uniform `scf.if` whose then-arm yields
  constants (segment restart: reference floor, zero row sum, zero accumulator) was lowered into a `v_cndmask` of
  every yielded register after the join, every tile (92 selects per two tiles at D=128). Pass the constants
  through an empty `llvm.inline_asm` (`"=v,0"`, side effects) inside the arm: the join stays a phi (-7% on a long
  attention forward, same bits).
- **Wave-uniform branches with results:** `llvm.call_intrinsic(i32, "llvm.amdgcn.ballot.i32", [i1])`, then
  `scf.IfOp(cond, types, has_else=True)` with `scf.YieldOp` in both regions. A loop body needs a single `yield`
  (compute the state in branches, yield once).

## 4. Persistent Worker Loops (task queues)

From a gfx950 persistent dispatch + norm + GEMM launch (FlyDSL 0.3.4.1; 32 comm workgroups + one worker per
remaining CU pulling from atomic task queues).

- **No lane-divergent branch on the worker path.** Thread-0 `if`s for the queue claim, the done-count publish and
  the flag waits were dropped by the toolchain: with two `while` loops (one per queue) every worker left the first
  loop and none ever claimed from the second (the queue stayed at 0; each worker looped on a stale id, with no flag
  wait, so no watchdog print); with one loop, garbage ids faulted. The front-end MLIR was correct; the failing LLVM
  step was not isolated. What works:
  - wave 0 chosen by a scalar test, `readfirstlane(tid // 64) == 0`;
  - all 64 lanes run the atomic, adding `lane == 0 ? 1 : 0` (LLVM's atomic optimizer turns it into one atomic plus
    a broadcast; lane 0's old value is the claim), then broadcast through LDS;
  - every id, bound and expert index `readfirstlane`d, and spins on `readfirstlane`d flags (a scalar loop).
  The loop exit and the task branch then compile to `s_cmp` + `s_cbranch_scc`.
- **Do not autotune a launch that drains device-side queues.** The first trial empties the queues; later trials
  (and the real run) do no work. The Turbo/FlyDSL autotuner also points fd 1/2 at `/dev/null` on its first call,
  which hides device printf and Python stack dumps. Launch such kernels through the undecorated jit function
  (`_compiled.fn(...)`) with fixed configs. The same goes for **any cross-rank launch that only some ranks may
  call**: a rank that autotunes alone runs several trial launches (configs x rep) that each wait for peer data sent
  once, so its first call hangs (gfx950 Mega post-norm backward: only the hot rank under skew took the dispatch-only
  path; hidden in a bench that called it on every rank first, which cached the result).
- **Register budget:** a bf16 256x256 tile (512 threads, 256-VGPR cap on gfx950) inside the persistent loop spilled
  138 VGPRs; the same tile in a one-tile-per-workgroup kernel spilled none, and a 128x256 tile in the loop spilled
  none. Check `.vgpr_spill_count` of the persistent build, not of the standalone tile.

## 5. Streams and Launch

- **`fx.Stream(None)` launches on the legacy null stream.** Pass the torch stream explicitly
  (`stream=torch.cuda.current_stream()`), or side-stream overlap silently serializes.
- **Steady-state host cost of a cached launch is the key, not the AOT cache.** Through a `flyc.compile`d object a
  launch is its argument fills (one `ptr_fill` / `pack_into` per tensor) plus `hipModuleLaunchKernel`; Primus-Turbo's
  `run_launcher` adds a per-call key over every argument (~6 us for ~30 arguments, 2026-12 container CPU). A caller
  key built from what it already holds (its Constexpr values + the few dtypes / unit-stride axes that can vary) via
  `run_compiled` cut a 4-rank DeepEP dispatch by ~15% of its host time; verify such keys against `launch_key` in
  tests. The FlyDSL AOT cache (flydsl >= 0.5 + an aiter with `aot_cache`) only saves each process's first trace:
  flydsl 0.5.5 vs 0.3.4.1 gave the same per-call host time.
- **Around a host-bound launch sequence, the torch plumbing costs more than the launches.** In a DeepEP dispatch
  (3 FlyDSL launches) `torch.cuda.Event` record / wait + `record_stream` on the current stream (no-ops for ordering)
  and `with torch.cuda.stream(s)` where `s` is already current (~5 us each: `current_stream()` walks
  `_get_device_index`) were ~30% of the host time; skipping them when launch stream == current stream is bit-exact.

## 6. Reading What Was Compiled

- **Dump the IR and ISA:** `FLYDSL_DUMP_IR=1 FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<dir>` (both needed) with a
  fresh `FLYDSL_RUNTIME_CACHE_DIR`. The final ISA file is `15_final_isa.s`, `17_final_isa.s` or `22_final_isa.s`
  depending on version and pipeline. Read `.vgpr_count`, `.agpr_count`, `.vgpr_spill_count`, `.sgpr_spill_count`,
  `.private_segment_fixed_size`, `.group_segment_fixed_size` per kernel. Read registers from the compiler, never
  infer them from timings.
- **Final ISA without the target toolchain:** FlyDSL 0.5.5's wheel ships the ROCm device bitcode
  (`flydsl/_mlir/_rocm/amdgcn/bitcode`) but neither version ships `lld`; an older version can produce MLIR dumps
  locally but needs a ROCm image for the final ISA.
- **Find the hot loop:** the backward branch whose range holds the most matrix ops; print it as a letter string
  (M mfma/wmma, r ds_read, w waitcnt, c cndmask, F fma, e exp) to see the order, or use
  [`tools/isa_loop_hist.py`](../../../../../tools/isa_loop_hist.py) / [`tools/isa_seq.py`](../../../../../tools/isa_seq.py).
- **rocprofv3 kernel trace aborted** in the rocm/primus image with PyTorch loaded ("api registration ... outside of
  valid rocprofiler configuration period"); `torch.profiler` gave per-kernel GPU times there.

## 7. API Notes by Version

- 0.3.x: `Vec.from_elements`, cache policy / `aux` as optional attributes, `fx.rocdl.sched_barrier`;
  `math.tanh` lowers to `llvm.intr.tanh` and fails ("no libcall available for ftanh"). 0.5.5 lowers it to
  `__ocml_tanh_f32`; `rocdl.tanh` (`v_tanh_f32`) exists on gfx1250 only.
- No 256-bit buffer store: split into two 128-bit stores.
- `BufferCopyLDS128b` has no cache-policy field; set `aux` on `rocdl.raw_ptr_buffer_load_lds` directly.
