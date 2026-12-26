# CUDA-to-Ascend Operator Migration & Optimization (L4 - Multimodal Optical Flow): `raft_4d_cost_volume_corr`

Migrate and optimize the **RAFT On-the-Fly 4-Level Pyramid Correlation Lookup with Bilinear Local Grid Sampling** (`princeton-vl/RAFT`, `alt_cuda_corr/correlation_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** without materializing the full `[B, H, W, H, W]` 4D cost volume.

## Mathematical Specification
Given:
- `fmap1: [B, H, W, C]` (FP32, `C = 128` or `256`)
- 4-level feature pyramid of frame 2:
  - `fmap2_pyr0: [B, H, W, C]`
  - `fmap2_pyr1: [B, H//2, W//2, C]`
  - `fmap2_pyr2: [B, H//4, W//4, C]`
  - `fmap2_pyr3: [B, H//8, W//8, C]`
- `coords: [B, H, W, 2]` (FP32, `(x, y)` coordinates in level-0 pixel space)
- `radius: int` (default `4`, so local grid width `K = 2*radius + 1 = 9`, `P = K*K = 81`, total output channels `4 * P = 324`)

For each pixel `(b, y, x)` and each pyramid level `lvl in {0, 1, 2, 3}` with spatial size `(H_l, W_l)`:
1. Scale lookup center: `cx = coords[b, y, x, 0] / 2^lvl`, `cy = coords[b, y, x, 1] / 2^lvl`.
2. For each local offset `dy in [-radius, radius]`, `dx in [-radius, radius]` (ordered row-major by `dy_idx = dy + radius`, `dx_idx = dx + radius`):
   - Bilinearly sample `fmap2_pyr[lvl]` at `(gx, gy) = (cx + dx, cy + dy)` with zero padding for out-of-bounds integer coordinates (`xi < 0 || xi >= W_l || yi < 0 || yi >= H_l`).
   - Compute scaled dot product: `corr[b, y, x, lvl*P + dy_idx*K + dx_idx] = dot(fmap1[b, y, x], sampled_f2) / sqrt(C)`.

## Source & Workspace
- `/workspace/cuda_ref/raft_4d_corr.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/raft_correlation_kernel.cu` — Upstream `princeton-vl/RAFT` CUDA source.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def raft_4d_cost_volume_corr(
    fmap1: torch.Tensor,
    fmap2_pyr0: torch.Tensor,
    fmap2_pyr1: torch.Tensor,
    fmap2_pyr2: torch.Tensor,
    fmap2_pyr3: torch.Tensor,
    coords: torch.Tensor,
    radius: int = 4,
) -> torch.Tensor:
```
Accuracy: `atol=2e-3, rtol=2e-3`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `grid_sample`, `einsum`, `matmul`, `bmm`, `mm`, `conv2d`, or `unfold` (or `@`) in `/workspace/solution.py`.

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
