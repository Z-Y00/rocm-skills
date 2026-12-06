- (2026-12-03, post-norm fold) A per-token fold that statically unrolls all top-k route slots costs the absent
  slots too: an empty buffer resource drops the memory traffic but not the instructions or the registers. With
  top-8 over many experts a token has 1-2 routes per rank; skipping absent rows with a warp-uniform
  `emit_if_then` (each warp folds one token) and carrying the sums in `make_rmem_tensor` accumulators cut the
  gfx950 post-norm stage2 forward 3x (Muse shape). `emit_if_then` passes positional args to the body: bind loop
  values through a factory (`lambda *_: f(v)`), not a default argument.
- (2026-12-03, post-norm backward) A FlyDSL row-wise norm backward with one warp per 4096-wide row (64 elements per
  lane, two chained wave reductions, 8 warps x 32 rows per block) ran ~1.5x slower than the Triton kernel, which puts
  16 warps on a row. For row reductions this wide, give the row the whole workgroup (LDS cross-warp sums); do not
  expect a fused launch to win back a slower role through overlap.
- (2026-12-04, confirmed: a stale binary gave a false pass) FlyDSL 0.3.4.1's disk compile cache (`~/.flydsl/cache`) keys on the jit
  function's arguments / constexprs and a globals prefix, apparently not on the source of helper modules the kernel
  body calls (`_make_kernel`, `ep_intranode` roles). Two code versions of the same kernel run in one container can
  then reuse the first one's binary: a "passing" variant may be the old kernel. A/B different code versions with
  `FLYDSL_RUNTIME_ENABLE_CACHE=0` and a fresh `FLYDSL_RUNTIME_CACHE_DIR` per variant, or in separate containers.
- (2026-12-04, confirmed by bisect) Turbo's `buffer_store(..., mask=m)` / `buffer_load(..., mask=m)` do not skip
  masked lanes: they redirect the offset to `_MASKED_OFFSET = 0x7FFFFFFF` and rely on the resource's bounds to drop
  it. On a `create_buffer_resource(..., max_size=True)` resource (num_records 0xFFFFFFFF) that offset is in bounds:
  every masked lane writes 2 GB past the base. Symptom: the kernel corrupts memory and the process aborts minutes
  later with no message (SIGABRT, empty stderr). Masked ops need a bounded resource (`max_size=False` or
  `num_records_bytes=`).

## Persistent worker loops (round 11 of the post-norm backward campaign)
- Keep the worker path free of lane-divergent branches. A thread-0 `if` for a task-queue claim inside / between
  `while` loops was dropped on the FlyDSL 0.3.4 toolchain (hang with the second queue never claimed; with one queue, a
  memory fault from a garbage id; the front-end MLIR was correct, the failing LLVM step not isolated). Pattern
  that works: wave 0 picked by a scalar test (`readfirstlane(tid // 64) == 0`),
  all 64 lanes run the atomic adding `lane == 0 ? 1 : 0` (LLVM's atomic optimizer makes it one atomic; lane 0's old
  value is the claim), ids and loop bounds `readfirstlane`d, spins on `readfirstlane`d flags.
- A consumer reading data another CU (another XCD) wrote needs an agent-scope acquire on every thread after its flag
  wait; relaxed `ld` / `atomic_add` emit none, and stale lines give NaN that changes launch to launch.
- Never autotune a launch that drains device-side queues: later trials do nothing. The autotuner also redirects fd 1/2
  to /dev/null on its first call, which hides device printf and faulthandler output.
- A bf16 256x256 tile inside a persistent loop spilled 138 VGPRs (512 threads, 256 VGPR cap); 128x256 had none.
- Hang probe without touching the kernel: record an event after each launch, and from a watchdog thread query the
  events and copy the queue / counter tensor on a new (non-blocking) stream into pinned memory.
