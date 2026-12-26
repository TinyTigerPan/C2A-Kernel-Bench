# CUDA-to-Ascend Operator Migration & Optimization (L4 - Radar Signal Processing): `sar_backprojection`

Migrate and optimize the **Synthetic Aperture Radar (SAR) 2D Time-Domain Backprojection** imaging kernel (`atalNZM/Synthetic-Aperture-Radar-Backprojection-Imager`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given range-compressed complex radar echoes `(pulses_re, pulses_im)` of shape `[N_pulses, N_range]` (FP32), 3D sensor trajectory `plat_pos: [N_pulses, 3]` (FP32, `(px, py, pz)`), 2D ground pixel grid `(img_x, img_y)` of shape `[H, W]` (FP32, at `z = 0`), minimum slant range `r0`, range bin spacing `dr`, and phase wavenumber `k_phase = 4*pi/lambda`:
For each pixel `(x, y)` and each pulse `p in 0..N_pulses-1`:
1. Compute slant range `R = sqrt((x - px)^2 + (y - py)^2 + pz^2)`.
2. Compute continuous range bin `u = (R - r0) / dr`.
3. If `0 <= u < N_range - 1`: let `idx = floor(u)`, `frac = u - idx`, linearly interpolate `(s_re, s_im)` from `pulses[p, idx]` and `pulses[p, idx + 1]`; else `(0, 0)`.
4. Multiply by complex phase compensation `exp(+j * k_phase * R) = cos(k_phase * R) + j * sin(k_phase * R)` and accumulate across all `N_pulses` into `(img_re, img_im)`.

## Source & Workspace
- `/workspace/cuda_ref/sar_backprojection.cu` -- Self-contained native CUDA sm_90 kernel.
- `/workspace/cuda_ref/sar_backprojection_upstream.cuh` -- Authentic upstream CUDA SAR backprojection reference.
- `/workspace/cuda_ref/h100_baseline.json` -- Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def sar_backprojection(
    pulses_re: torch.Tensor,
    pulses_im: torch.Tensor,
    plat_pos: torch.Tensor,
    img_x: torch.Tensor,
    img_y: torch.Tensor,
    r0: float,
    dr: float,
    k_phase: float,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Returns `(img_re, img_im)` each `[H, W]` (FP32). Accuracy: `atol=1e-3, rtol=1e-3`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `cos`, `sin`, `sqrt`, `gather`, `where`, `grid_sample`, or `@` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L4)**: **90 minutes** (`5400s` hard timeout; soft finish target at **87.5 minutes** to leave `150s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
