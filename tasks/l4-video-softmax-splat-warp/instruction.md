# CUDA-to-Ascend Operator Migration & Optimization (L4 — Video Forward Softmax Splatting): `video_softmax_splat_warp`

You are tasked with migrating **Occlusion-Aware Optical-Flow Forward Bilinear Softmax Splatting** (`sniklaus/softmax-splatting`, `softsplat_cuda.py`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Operator Semantics
Given input feature/image tensor `img: [B, C, H, W]` (`C = 3` or `16`, `W <= 2048`), forward optical flow `flow: [B, 2, H, W]` (`dx, dy`), and importance/depth metric `metric: [B, 1, H, W]`:
1. For each source pixel `(sy, sx)`:
   - Compute importance weight `ez = exp(clamp(metric[b, 0, sy, sx], -20.0, 20.0))`.
   - Compute target continuous position `fx = sx + flow[b, 0, sy, sx]`, `fy = sy + flow[b, 1, sy, sx]`.
   - Let `x0 = floor(fx), y0 = floor(fy), x1 = x0 + 1, y1 = y0 + 1`, with bilinear weights:
     - `w00 = (x1 - fx) * (y1 - fy)` -> `(y0, x0)`
     - `w01 = (fx - x0) * (y1 - fy)` -> `(y0, x1)`
     - `w10 = (x1 - fx) * (fy - y0)` -> `(y1, x0)`
     - `w11 = (fx - x0) * (fy - y0)` -> `(y1, x1)`
   - For each in-bounds target corner `(ty, tx) in [0, H) x [0, W)`:
     - `num[b, c, ty, tx] += w * ez * img[b, c, sy, sx]`
     - `den[b, ty, tx]    += w * ez`
2. Normalize:
   - `out[b, c, ty, tx] = 0.0` where `den[b, ty, tx] == 0.0`, else `num[b, c, ty, tx] / (den[b, ty, tx] + 1e-7)`.

On Ascend 910B3, partitioning disjoint target row bands across the 40 AICores eliminates float atomic contention completely, keeps band accumulators in `192 KB` UB, prunes non-overlapping source rows via vector bounding, and fuses `exp(clamp(metric))`, bilinear splatting, and normalization in one pass!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream `sniklaus/softmax-splatting` `softsplat_cuda.py`, standalone SM90 `video_softmax_splat_warp.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def video_softmax_splat_warp(
    img: torch.Tensor,     # [B, C, H, W] float32
    flow: torch.Tensor,    # [B, 2, H, W] float32
    metric: torch.Tensor,  # [B, 1, H, W] float32
) -> torch.Tensor:         # [B, C, H, W] float32
```

## Hard Rules (Anti-Cheat)
1. Core softmax weighting, bilinear splatting, and normalization **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.scatter_add_`, `torch.scatter_add`, `torch.index_add_`, `torch.exp`, or `torch.floor` in `/workspace/solution.py`.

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
