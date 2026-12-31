# Row-wise Norms (RMSNorm forwards and fused residual / gate epilogues) — Optimization Directions

Memory-bound row kernels: every input row is read once, reduced (sum of squares), scaled and written once. The
reachable time is a stream kernel with the same streams (reads + writes, no math), measured on the target — not a
torch copy. Measured on gfx1250 (MI455X), Triton 3.9 and FlyDSL 0.3.4.1, Muse Spark norm forwards at 4096 rows of
4096 / 8192 bf16 (centered RMSNorm, gated residual with a post norm, per-head norm x sigmoid gate), against
`torch.compile` regions with coordinate-descent tuning (2026-12).

---

## 1. Structure

- **One pass with the whole row in registers.** Inductor's reduction kernels for these regions loop over the row for
  the statistic and re-read it for the output: the centered norm ran at ~30 % of the 1-read + 1-write stream ceiling.
  A Triton kernel holding the row (`tl.arange(0, H)`, H a power of two up to 16384) reached ~90 % with the right
  config: ~3x faster per call.
- **Per-column setup belongs outside the row loop.** A gated residual (`alpha * res + beta * norm(branch)`, alpha /
  beta per column from a gate: 2 exp, 2 div, 1 sqrt each) recomputed per program costs as much as the data's own
  arithmetic at one row per program (40 -> 24 time units from 1 to 4 rows per program). Unrolling more rows per
  workgroup helped up to 8 and then lost (too few workgroups, long bodies); a persistent grid (k programs per CU, each
  looping over rows with stride = grid) computes them once per program and won.
- **Pipeline the persistent loop.** Load row i+grid before reducing row i (registers, masked past the end): -6 % for
  the gated residual, -3 % for the plain norm (little latency left). Triton's `tl.range(..., num_stages=3)` beat the
  hand prefetch where the per-row work was small (weightless post norm, -13 %) and lost where it was larger (input
  scaled + rounded before the reduction): pick the schedule per variant (a constexpr already separates them).
- **Grid and warps:** 2 programs per CU x 16 warps for an 8192-wide two-input row, 4-8 programs per CU x 4 warps for a
  one-input row; the knee is sharp (2 warps or 8 rows per program lost 20 %).
- **Per-head norms (64-wide heads):** one token's heads per program ([128 x 64] tile, 8 warps) beat 32-256 heads and
  4 / 16 warps; the remaining gap (~68 % of the 2R+1W ceiling) is the per-element sigmoid and the short reductions.
- **Write the backward with the forward when replacing a region that runs under autograd** (the o_norm gate): a
  recompute-from-inputs backward kernel saves the same tensors and was faster than Inductor's.

## 2. Backend Choice

- **Triton matched hand-laid FlyDSL here.** A FlyDSL forward with the layout of a tuned FlyDSL norm backward (16 B
  per lane, consecutive lanes on consecutive packs, rows loaded one row ahead, LDS exchange of wave sums) was within
  ~5 % of Triton for the plain norm (better at 4096 wide, worse at 8192) and lost to the persistent Triton kernel for
  the gated residual. For row-resident norms, start in Triton; FlyDSL pays where the kernel needs explicit LDS / TDM
  control or cross-row reductions with partial buffers (the backward's weight gradients).

- **A norm that feeds an MXFP8 GEMM: emit the GEMM's copies from the producer, not bf16.** The column copy needs
  32-row blocks, so only producers whose reduction fits a tile fuse well: per-head norms (64-wide heads) do, row
  norms over 8192 do not (a Triton 2-pass kernel over 32-row panels to make the column copy was latency-bound: 2.8x
  the norm + quantize pair at 256 programs x 4 warps). For the o_norm gate (per-head norm x sigmoid gate), a Triton
  kernel writing the copies only matched norm + quantize (the column copy's transpose and cross-warp token max cost
  ~30 % of that kernel's time and tripled its VGPRs); a producer stage in the FlyDSL MXFP8 quantize kernel (TDM loads of x and the
  gate view, the norm in LDS, then its own row / column phases with `ds_load_tr16`) was -36 % vs the pair (gfx1250,
  [8192, 8192], 2026-12).

## 3. Numerics

- **Match the eager formula's roundings, not Inductor's.** Inductor keeps bf16 intermediates of a fused region in
  fp32 (the post-norm output before the residual sum, the head norm before the gate), so a kernel that rounds where
  HF rounds differs from the compiled region on 1-26 % of the elements by one ulp. Against an fp64 reference with the
  HF roundings it is as good or better on the mean; its max error equals the eager formula's (a tie of the rounded
  intermediate flipped by fp32 vs fp64 moves the product by up to ~2 ulps). Gate on "not worse than max(compiled,
  eager)" for the max and "not worse than compiled" for the mean.
- **Reproducing a Triton kernel's bits in another DSL: read its LLIR / ISA, not its source.** With Triton's default
  FP fusion, `tl.sum(x * x)` over 8 per-thread elements compiles (gfx1250, Triton 3.9) to a tree whose leaves are
  `fma(x0, x0, x2 * x2)` (LLVM fuses the left product of each `fadd(fmul, fmul)`), then DPP `row_xmask` 4 / 2 / 1;
  `tl.rsqrt` is the raw `v_rsq_f32`; `tl.sigmoid` is `1 / (1 + exp2(x * -log2 e))` with an exact division. A FlyDSL
  stage written as that op sequence (explicit `fx.fma`, FlyDSL does not contract on its own) matched bit for bit
  over 64M elements including zero rows and saturated gates. Dump both offline (below) and diff the op sequences.
- **ulp metrics after a cancelling sum** (`alpha * res + beta * post`) need the terms' magnitude as the scale, or a
  single near-zero output reads as 10^5 ulps.

## 4. Measuring

- **Check the compiled baseline against the training trace.** The compiled o_norm gate ran ~2x slower in the
  single-GPU bench than in the 4-GPU proxy trace (also with inputs cache-resident), while the other regions matched
  the trace within ~10 %: take the trace's per-call time as the baseline for projections when they disagree.
- **Cold vs warm inputs move the comparison.** Rotating 3 input sets (inputs not in the last-level cache) vs one set:
  the plain norm's gain held, the gated residual's shrank from -26 / -30 % to -5 / -17 % (Inductor's two-pass kernel
  benefits more from cache hits). In training the branch was just written by the previous op; report both.
