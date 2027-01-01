# FP32 Master Weights as BF16 Parameter + 16-bit Remainder

Read this before fusing an optimizer kernel with TransformerEngine's `store_param_remainders` (Megatron
`use_precision_aware_optimizer` with bf16 params), or before promising that turning it on is bitwise. Measured on
gfx1250 (MI455X), a Primus fused Adam + grad-norm clip HIP kernel, Muse Spark 4-GPU proxy (2026-12).

## The encoding

- TE stores the FP32 master as the BF16 parameter (its top half, rounded) plus the **low 16 bits** of the master
  (`multi_tensor_adam_param_remainder`). The separate FP32 master buffer disappears: -4 bytes per parameter of
  optimizer state (about 6% of HBM on the proxy), with the BF16 parameter doubling as the model weight.
- The BF16 parameter is the master rounded to nearest with **ties away from zero**: `param = hi + (lo & 0x8000 ? 1 : 0)`.
  Join back: if the remainder's top bit is set, subtract one from the parameter bits, then `(hi << 16) | lo`.
- Split / join is a bijection on 32 bits: the **masters are exact**. An optimizer that joins, runs its usual FP32
  update and splits gives bitwise the masters of the FP32-master kernel.

## It cannot be bitwise with an FP32-master run

- The FP32-master path writes its BF16 model copy with round-to-nearest-even. A 16-bit remainder cannot encode
  "RNE-rounded BF16 + exact FP32 master": 65537 masters round to an even BF16 under RNE (pigeonhole).
- So the BF16 weights differ exactly at ties (`lo == 0x8000` with an even `hi`): about 1 in 131072 elements per
  step, by one BF16 ulp. Loss moved ~1e-5 relative; each arm stays deterministic. Do not chase this as a bug.

## Fusing it into a custom fused Adam / clip kernel

- If a framework patch replaces TE's `multi_tensor_adam` with its own fused kernel, parameters with remainders are
  still stepped by `multi_tensor_adam_param_remainder` and silently bypass (or break) the patch. Map that entry
  point too.
- Template the kernel on the mode and reuse the operand list: slot "FP32 master" becomes the BF16 parameter, slot
  "BF16 model copy" becomes the int16 remainder. Load = join (two 8-byte loads per 4 elements instead of one
  16-byte load), same update, store = split; skip the separate BF16 writeback (the parameter is the model weight).
- Bytes per element drop (4 -> 2 + 2, no extra BF16 write) but the kernel did not get faster (not byte-bound at
  ~14 TB/s); an 8-contiguous-element layout was bitwise but 1.6-2x slower. Expect no step-time change by itself.

## Checkpoints

- Megatron's distributed-optimizer checkpoint saved the int16 remainder, and for FP32 parameters (router / gates)
  TE's stale initial master copy. Save the rebuilt FP32 master instead and split FP32 -> BF16 shard + remainder on
  load: then FP32-master and remainder checkpoints load into each other (same trajectory to ~7 digits) and a resume
  matches the uninterrupted run.
- Resume tests need a fixed `--lr_decay_iters`: a cosine schedule that follows `train_iters` changes with the run
  length and looks like a resume bug.

## When to turn it on

- It buys memory, not time. Turn it on when the freed memory buys speed elsewhere (e.g. a larger expert
  weight-gradient merge or a larger micro-batch), and accept the ~1e-5 loss shift.
