# Triton on ROCm — Pitfalls

Short, measured notes. Versions: Triton 3.4 (local interpreter), Triton 3.8 (rocm/primus:v26.8, MI355X).

- **Global constants in `@triton.jit` code** must be `NAME = tl.constexpr(value)`. Triton 3.8 rejects
  the annotated form `NAME: tl.constexpr = value` at module scope with
  `NameError: Cannot access global variable ... from within @jit'ed function` (older versions accepted
  it). Annotated locals inside a kernel are fine.
- **`TRITON_INTERPRET=1` miscomputes bf16.** On the CPU interpreter (numpy has no bf16), bf16
  attention returned values around 1e8 while the same kernel in fp16 was correct. Use the
  interpreter only with fp16/fp32 for logic checks; run bf16 on the GPU.
- **AMD launch options** (`matrix_instr_nonkdim`, `waves_per_eu`, `kpack`) are not accepted by the
  interpreter; drop them when `TRITON_INTERPRET=1`.
- **int64 offsets** (`.to(tl.int64)` on indices) keep the AMD backend from emitting buffer loads.
  Use 32-bit offsets when the tensor has < 2^31 elements and select the 64-bit path with a constexpr.
- **pytest in a root container on an NFS home** leaves root-owned `.pytest_cache`; run with
  `-p no:cacheprovider`.
- **`matrix_instr_nonkdim=32` changes bits** (the score layout and the reduction lane order move), unlike raw MFMA
  chains; treat it as a bit-changing knob in batch-invariant kernels.
- **Bitwise match with eager PyTorch elementwise ops** needs every eager rounding step: `aten.tanh_backward` on
  bf16 rounds `1 - t*t` before the product (3-ulp mismatches otherwise), and divisions need `div_rn`. A loss fused
  into a cross entropy is bitwise only with the cross entropy's own reduction geometry (its block size fixes the
  fp32 order).
- **Lookup tables vs arithmetic:** a forward that reads a function of a bf16 input from a 65536-entry table indexed
  by the bit pattern paid; in an elementwise backward the gathers cost more than the arithmetic. Pack what the
  backward needs into one int32 entry (two bf16 results) and give it parallelism: the fused soft-cap + cross-entropy
  gradient (4096 x 202112 logits, one program per row) was -11 % from one packed gather alone, -11 % from splitting
  each row over 4 programs alone, and -29 % from both (gfx1250, Triton 3.9). Build the table with the kernel's own
  formula so a lookup gives the same bits.
- **Head halves instead of reshapes:** rotate-half RoPE as a swap of two halves avoids reshapes with non-constexpr
  shapes; several query groups of one token per program (4) beat one.
- **Compile keys from per-step sizes** (constexprs following row totals or padded token counts) recompile every
  step; bucket them.
- **Loop pipelining: `tl.range(num_stages=...)` vs a hand prefetch is per kernel.** In a persistent row loop (gfx1250,
  Triton 3.9) the pipeliner with 3 stages beat a register prefetch of the next row by 13 % for a light row body and
  lost by 12 % for a heavier one (2 stages: no gain). Sweep both; select per constexpr variant.
- **`waves_per_eu=2` is not a free 256-VGPR cap.** Added to fp32 router GEMM tiles that already used 217 VGPRs (64 x 64
  x 128, `ieee`) and 240-260 (bf16x6 / bf16x3), it made them 1.4-2.0x slower at M = 16384 (gfx950, Triton 3.8): the
  hint changes LLVM's scheduling target, not only the register limit. Set it per config, only where measured.
- **One more tile accumulator can cost a wave.** A split-K fold (`total` next to `acc`) took a 64 x 64 `bf16x3`
  tile from 242 to 260 VGPRs, occupancy 2 -> 1, +64% at M = 16384 (gfx950, Triton 3.8). Read `n_regs` / `n_spills`
  from the compiled kernel (`fn.device_caches[dev][0]` values) for each config before and after such a change.
- **`tl.atomic_*(sem="acq_rel"/"release", scope="gpu")` writes back L2 on gfx942/gfx950.** Agent-scope release
  lowers to `buffer_wbl2 sc1; s_waitcnt vmcnt(0)` (and acquire to `buffer_inv sc1`) because the XCDs have separate
  L2s. Once per program it cost 1.8-5x on a small split-K GEMM. For a cross-workgroup handoff, store with
  `cache_modifier=".wt"`, wait for the stores, use a relaxed atomic and read with `cache_modifier=".cv"`.
- **`tl.debug_barrier()` does not wait for other waves' global stores on gfx950.** It lowers to a bare `s_barrier`
  (no `s_waitcnt vmcnt(0)` before it), and a scalar atomic runs in one wave, so its release covers only that wave's
  stores. With `num_warps > 1`, each wave must wait first, e.g.
  `tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,0", [x], dtype=tl.int32, is_pure=False, pack=1)` before the barrier.
- **A branch-free `tl.where` on a whole accumulator tile costs a VALU pass every loop step.** A split-K fold written as
  `total = tl.where(last, total + acc, total); acc = tl.where(last, 0.0, acc)` inside the K loop compiled to ~40
  `v_cndmask` + 16 `v_add` per step next to 64 MFMAs (ieee 64 x 64 x 64, gfx950), though `last` held once per 8 steps.
  A uniform scalar `if last:` around the fold was up to 1.25x faster at large M with identical bits (1-stage loop, so
  nothing to pipeline across the branch). Also drop K masks when `K % BLOCK_K == 0` (an `EVEN_K` constexpr).
- **AMD Triton knobs that did nothing for FP32 (`input_precision="ieee"`) dots on gfx950 (Triton 3.8):** `kpack=2`
  (bit-identical, same time), `TRITON_HIP_USE_ASYNC_COPY=1` and `TRITON_HIP_USE_BLOCK_PINGPONG=1` (best configs and
  times within +-1% over 64-256 tiles, 4-8 warps, 1-3 stages). Do not spend a round on them for FP32 MFMA kernels.
- **`tl.gather` is not a persistent LDS lookup.** On AMD (Triton 3.9) it stores the whole source tensor to LDS and
  reloads it on every call, so a lookup table gathered inside a persistent loop is re-stored each iteration (a
  64K-entry bf16 table: 128 KiB of LDS writes per call). For a table that should live in LDS, use Gluon's explicit
  shared memory (`allocate_shared_memory` + `shared_memory_descriptor.gather` -> `ds_load_u16`) or FlyDSL; see
  [`../../ops/loss/softcap-cross-entropy.md`](../../ops/loss/softcap-cross-entropy.md).
- **Inferred layouts depend on alignment.** A row reduction whose `n_cols % 16 == 0` got an [8]-elements-per-thread
  blocked layout, other widths [1]: a different sum order and different bits. A bitwise re-implementation must gate
  on the alignment that gives the layout it copies.
