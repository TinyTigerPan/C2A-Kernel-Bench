# CUDA-to-Ascend Operator Migration & Optimization (L1 — Audio Speech Log-Mel PCEN): `audio_log_mel_pcen`

You are tasked with migrating the **Fused Per-Channel Energy Normalization (PCEN)** operator for ASR log-mel spectrograms from **NVIDIA NeMo / torchaudio** (`pcen_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given contiguous FP32 inputs:
- `energy`: `[B, T, F]` (`>= 0`)
- `smooth_m`: `[B, T, F]` (`>= 0`)
- `alpha`: `[F]` in `(0, 1)`
- `delta`: `[F]` (`> 0`)
- `root_r`: `[F]` in `(0, 1)`
- `eps: float = 1e-6`

Compute element-wise in FP32 (broadcasting `[F]` across `[B, T]`):
1. `gain = exp(-alpha * ln(eps + smooth_m))`
2. `base = energy * gain + delta`
3. `out = exp(root_r * ln(base)) - exp(root_r * ln(delta))`

Return `out` of shape `[B, T, F]` and dtype `torch.float32`.

## Hardware Bottleneck on Ascend 910B3
- This operator is **HBM bandwidth-bound with high transcendental vector arithmetic** (`2 x Ln + 2 x Exp` per element): minimum traffic is 2 FP32 reads (`energy`, `smooth_m`) + 1 FP32 write (`out`) + tiny `[F]` parameter vectors (`12 * B * T * F` bytes).
- Key Ascend C optimizations: precompute `-alpha` and `delta_pow_r = exp(root_r * ln(delta))` once per AI core in UB; replicate per-frequency vectors across a multi-frame tile (`rowsPerTile * F` contiguous elements) to maximize Ascend Vector `Ln`/`Exp` instruction throughput and burst `DataCopy` length; overlap `MTE2/V/MTE3` via double-buffering.

## Source & Workspace
- `/workspace/cuda_ref/pcen_kernel.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def audio_log_mel_pcen(
    energy: torch.Tensor,
    smooth_m: torch.Tensor,
    alpha: torch.Tensor,
    delta: torch.Tensor,
    root_r: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
```
- Must handle `B == 0` and arbitrary `(B, T, F)` including small edge cases such as `(1, 1, 16)` and `(3, 17, 64)`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `log`, `exp`, `pow`, `log1p`, `expm1`, `sqrt`, `rsqrt`, `mul`, `add`, `sub`, or `div` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L1)**: **20 minutes** (`1200s` hard timeout; soft finish target at **18.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
