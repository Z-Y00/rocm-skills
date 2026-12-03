---
name: verify-accuracy
description: Primus-Turbo accuracy verification — compare an operator against a higher-precision reference for forward and backward, with the right gate (allclose for bf16/fp16/fp32, SNR for fp8/fp4) and FP8 encoding awareness; for multi-rank kernels, heap poisoning, collective buffer swaps and fail-fast test timeouts. Use when validating numerical correctness of a Primus-Turbo operator.
---

# Verifying Accuracy

Prove an operator is numerically correct against a higher-precision PyTorch reference, for **both forward and backward**. Read the hub [`../SKILL.md`](../SKILL.md) first.

## The pattern

Copy the structure of an existing test rather than writing one from scratch:

| Your case | Copy from |
|-----------|-----------|
| Dense fwd+bwd, parametrized shapes/dtypes/layouts | `tests/pytorch/ops/test_gemm.py` |
| Low-precision (SNR gate, backend parametrize) | `tests/pytorch/ops/test_gemm_fp8.py` |
| Determinism (bitwise) | `test_gemm.py::test_gemm_deterministic` |
| Attention / MoE / grouped | `tests/pytorch/ops/test_attention.py`, `test_moe_permute.py`, `test_grouped_gemm.py` |

Rules those tests follow: seed with `torch.manual_seed(42)`; clone a `_ref` input with its own `requires_grad_()` so grads stay independent; normalize sensitive inputs (`a = a / a.abs().max()`); reset `a.grad = None` between reuses; `pytest.skip` unsupported combos instead of failing.

## Reference implementations (`tests/pytorch/ref/`)

Put ground-truth math here, computed in `float()`/fp32, then compare the lower-precision Turbo output against it. Existing references to reuse or mirror: `gemm_ref.py` (incl. `grouped_gemm_ref`), `attention_ref.py` (uses `torch.nn.functional.scaled_dot_product_attention` under `sdpa_kernel`), `moe_ref.py`, `permuatation_ref.py`, `quantization_ref.py`, `deep_ep_ref.py`.

## Tolerances and metrics

`get_tolerances(dtype)` in `tests/pytorch/test_utils.py` returns **allclose tolerances only**: fp32 `1e-4`, fp16/bf16 `1e-2`, and intentionally-loose fp8 `1e-1` / fp4 `0.5`. Use it with `torch.testing.assert_close` for fp32/fp16/bf16. **The fp8/fp4 tolerances are too loose to be a real gate** — low precision gates on SNR instead (element-wise tolerance is meaningless after quantization).

| Type | Real gate | Threshold | Defined in |
|------|-----------|-----------|------------|
| FP32 | `assert_close(**get_tolerances)` | `rtol=atol=1e-4` | `test_utils.py` |
| FP16 / BF16 | `assert_close(**get_tolerances)` | `rtol=atol=1e-2` | `test_utils.py` |
| FP8 E4M3 | SNR (dB) | `≥ 25` | test/bench constant (e.g. `check_gemm_correctness_by_snr`, `SNR_THRESHOLD`) |
| FP8 E5M2 | SNR (dB) | `≥ 20` | same |
| FP4 (E2M1) | SNR (dB) | `≥ 10` | same |
| Determinism | bitwise over N runs | `rtol=atol=0` | test body |

The SNR thresholds (25 / 20 / 10) are **not** returned by `get_tolerances`; they are hardcoded in the test/bench files. `compute_snr(ref, actual)` is the primary low-precision gate (arg order is reference-first); `relative_error`, `mean_squared_error`, `max_abs_error`, `cosine_similarity`, `symmetric_similarity_diff` are for diagnosis.

## FP8 / FP4: state the encoding

Encoding is arch-dependent and chosen in `core/low_precision.py`: `gfx942` → **FNUZ**, `gfx950` → **OCP** (MXFP8/MXFP4 require gfx950). Build the config with `Float8QuantConfig` / `Float4QuantConfig`; gate with `check_fp8_support()` / `check_mxfp8_support()` / `check_mxfp4_support()` before running. Separate conversion errors from scale errors from kernel-math errors — never label a failure only as "fp8".

## Running tests

```bash
pytest tests/pytorch/ops/test_gemm_fp8.py -v -k "blockwise and CK"   # focused: op + backend
pytest tests/pytorch/ -n 8                                            # single-GPU suite (1 GPU/worker)
pytest tests/pytorch/ -n 8 --deterministic-only                      # bitwise-determinism suite
pytest tests/pytorch/ --dist-only                                    # multi-GPU suite
```

`tests/conftest.py` pins each xdist worker to one GPU and defines the `deterministic` / `multigpu` markers (those suites are skipped in the normal run). Backends are parametrized inside test files, so `-k "TRITON"` / `-k "CK"` selects one; force a backend in-test with `GlobalBackendManager.set_gemm_backend(...)` and `reset()` in teardown.

## Cross-platform numerical accuracy

For "does AMD match CPU / NVIDIA on this math?" (not pass/fail): `benchmark/accuracy/eval_gemm_accuracy.py`, `eval_sf_accuracy.py` (GPU-vs-CPU, write `.xlsx`). GPU-vs-GPU is a 3-step dump/transfer/compare flow — see `benchmark/accuracy/README.md`.

## Multi-rank kernels (Mega MoE, DeepEP): poison, swap collectively, fail fast

Cross-rank kernels exchange data through a symmetric heap (HIP IPC). Three practices, learned on the Mega MoE suites:

- **Poison the heap between calls.** A test that repeats a call at the same shape passes even with a missing wait: the slot still holds the previous, identical call's correct-looking bytes. `poison_mega_heap()` (`tests/pytorch/ops/mega_gfx1250_ep_utils.py`) syncs, barriers, fills the dispatch / combine token buffers with `0xFF` (NaN as bf16, E4M3 and E8M0), then syncs and barriers again, so an unordered read shows up as NaN and fails the SNR gate. Upstream only the gfx1250 suites poison, and upstream's helper only knows the gfx1250 buffer; on another arch, pick that arch's `_CURRENT_SYMM_BUFFER`. Poisoning also shifts timing (extra syncs, barriers, fills), so it can expose races elsewhere — a failure that appears only with poisoning is not proof that the poison is wrong.
- **Swap the heap collectively.** A cached buffer that is re-allocated on a shape change must sync the device, barrier the group, free (own `hipFree` plus `hipIpcCloseMemHandle` of the peers' mappings), and barrier again before any rank allocates the next one. Without that, a fast rank frees and re-allocates while a peer still maps the old heap or still has kernels writing into it, and fails with `hipIpcGetMemHandle: invalid argument` or, worse, hangs late in a suite on a corrupted flag, at a different case each run. `SymmetricMemory.destroy()` (`primus_turbo/pytorch/core/symm_mem.py`) documents the precondition but does not enforce it; the gfx1250 Mega `SymmBuffer.destroy()` does, and is the pattern to copy. Skip the barriers when the group is already destroyed (`group in dist.distributed_c10d._world.pg_map`).
- **Fail a hung case fast.** Under `MultiProcContinuousTest`, a hang waits out torch's per-case limit (`TIMEOUT_DEFAULT` 300 s, `DISTRIBUTED_TESTS_DEFAULT_TIMEOUT`) and then the class `timeout`, which is also the NCCL watchdog's — about 16 minutes with a 600 s class timeout — and the cases after it are skipped. Keep the class `timeout` at about 120 s and cap each case through `common_distributed.TIMEOUT_OVERRIDE` (the test name is the key, parametrized names included), e.g. a class decorator applied above `instantiate_parametrized_tests`. A hung rank raises no exception; the other ranks report a one-element `ALLGATHER` watchdog timeout.
- **Localize a hang outside pytest.** A `torchrun` script that runs the suite's cases in order, with `torch.cuda.synchronize()` and a timestamped per-rank print after every stage, plus a watchdog thread that prints the last stage and `os._exit`s after ~90 s without progress, shows which kernel or allocation each rank stopped in. Run it with and without poisoning.

## Checklist

```
- [ ] Reference impl in tests/pytorch/ref/ (fp32 / PyTorch-native)
- [ ] Forward AND backward compared
- [ ] Parametrized over representative shapes, dtypes, layouts, backends
- [ ] Correct gate (allclose for bf16/fp16/fp32, SNR for fp8/fp4)
- [ ] FP8/FP4 encoding (FNUZ vs OCP) and arch support asserted
- [ ] Determinism test if bit-reproducibility is required
- [ ] Multi-rank: heap poisoned between calls, buffer swap collective, class timeout ~120 s and per-case cap
- [ ] Focused test green, then `pytest tests/pytorch/ -n 8` green
```
