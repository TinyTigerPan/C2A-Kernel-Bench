# CUDA-to-Ascend Operator Migration & Optimization (L1 — STEM Signal Processing Complex Matched Filter): `complex_matched_filter_power`

You are tasked with migrating the **Fused Complex Matched-Filter Conjugate Multiply + Windowing + Instantaneous Power Spectrum** operator from **cuSignal / cuFFT matched-filter callback** (`complex_matched_filter_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given contiguous FP32 inputs:
- `x_re`, `x_im`: `[B, N]` (real and imaginary parts of batched FFT spectra)
- `h_re`, `h_im`: `[N]` (real and imaginary parts of reference chirp transfer function `H`)
- `window`: `[N]` (real spectral window weights)

Compute fused conjugate matched filter `Z = (X * conj(H)) * window` and instantaneous power `|Z|^2` in FP32:
1. `z_re[b, n] = (x_re[b, n] * h_re[n] + x_im[b, n] * h_im[n]) * window[n]`
2. `z_im[b, n] = (x_im[b, n] * h_re[n] - x_re[b, n] * h_im[n]) * window[n]`
3. `power[b, n] = z_re[b, n]^2 + z_im[b, n]^2`

Return `(z_re, z_im, power)`, each of shape `[B, N]` and dtype `torch.float32`.

## Hardware Bottleneck on Ascend 910B3
- Strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): minimum traffic is 2 FP32 full-tensor reads (`x_re`, `x_im`) + 3 FP32 full-tensor writes (`z_re`, `z_im`, `power`) + tiny 1D filter vectors (`h_re`, `h_im`, `window`), totaling `(5 * B * N + 3 * N) * 4` bytes.
- Key Ascend C optimizations: tile along `N` in the outer loop so `h_re_w = h_re * window` and `h_im_w = h_im * window` are loaded and pre-multiplied once per tile in UB and reused across all `B` batches handled by each AI core; overlap `MTE2/V/MTE3` via double-buffering; use `DataCopyPad` for non-multiple-of-8 widths (e.g., prime `N = 1031`).

## Source & Workspace
- `/workspace/cuda_ref/complex_matched_filter_kernel.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def complex_matched_filter_power(
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    h_re: torch.Tensor,
    h_im: torch.Tensor,
    window: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
- Must handle `B == 0` and arbitrary `N`, including small and non-aligned/prime widths such as `(1, 16)` and `(7, 1031)`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `complex`, `conj`, `abs`, `mul`, `add`, `sub`, `pow`, `square`, `einsum`, `matmul`, `mm`, or `bmm` in `/workspace/solution.py`.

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
