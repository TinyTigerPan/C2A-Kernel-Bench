# CUDA-to-Ascend Operator Migration & Optimization (L4 — PointNet++ FPS + 3D Ball-Query): `pointnet_fps_ballquery`

You are tasked with migrating **Fused Iterative Farthest Point Sampling (FPS) + 3D Ball-Query Neighbor Grouping** from **open-mmlab/OpenPCDet** (`pcdet/ops/pointnet2/pointnet2_batch/src/sampling_gpu.cu` & `ball_query_gpu.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline without materializing the `[B, n_sample, N]` pairwise distance matrix in HBM.

## Mathematical Specification
Given:
- `xyz`: `[B, N, 3]` FP32 3D point cloud coordinates (`N <= 8192`)
- `n_sample`: `int` (`1 <= n_sample <= min(N, 1024)`, number of centroids to sample)
- `radius`: `float` (`> 0`, ball query radius)
- `max_nbr`: `int` (`16` or `32`, max neighbors per centroid)

Return `(centroids_idx, ball_idx)`:
1. **`centroids_idx: [B, n_sample]` int32** (exact greedy FPS):
   - Initialize `centroids_idx[b, 0] = 0`, `min_dist[j] = +inf` for `j in 0..N-1`.
   - For `s = 0 .. n_sample - 1`:
     - `last = centroids_idx[b, s]`
     - Update `min_dist[j] = min(min_dist[j], ||xyz[b, j] - xyz[b, last]||^2)` for all `j in 0..N-1`.
     - If `s + 1 < n_sample`: `centroids_idx[b, s + 1] = argmax_j min_dist[j]`, breaking ties by **smaller** point index `j`.
2. **`ball_idx: [B, n_sample, max_nbr]` int32** (PointNet++ ball-query):
   - For each sampled centroid `c = centroids_idx[b, s]`, scan points `j = 0 .. N - 1` in ascending order and collect the first `max_nbr` points satisfying `||xyz[b, j] - xyz[b, c]||^2 < radius^2`.
   - If fewer than `max_nbr` points fall inside the ball, pad all remaining slots with the first found neighbor `ball_idx[b, s, 0]` (standard PointNet++ convention; at least the centroid itself satisfies `0 < radius^2`).

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch loops `n_sample` times launching separate HBM distance + argmax kernels for FPS, then materializes a huge `[B, n_sample, N]` distance matrix and sorts it for Ball-Query.
- On Ascend 910B3, the entire `[N, 3]` point cloud (SoA `px, py, pz`: `96 KB` for `N=8192`) and `min_dist` (`32 KB`) fit completely in UB (192 KB), eliminating HBM reloads across all 512 FPS iterations and enabling early-exit vectorized Ball-Query across all 40 AI Cores!

## Source & Workspace
- `/workspace/cuda_ref/sampling_gpu.cu`, `ball_query_gpu.cu` — Upstream `open-mmlab/OpenPCDet` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def pointnet_fps_ballquery(
    xyz: torch.Tensor,
    n_sample: int,
    radius: float,
    max_nbr: int,
) -> tuple[torch.Tensor, torch.Tensor]:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `cdist`, `argmax`, `topk`, `sort`, `argsort`, or `minimum` in `/workspace/solution.py`.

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
