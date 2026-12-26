# CUDA-to-Ascend Operator Migration & Optimization (L4 — Differentiable Mesh Antialiasing): `nvdiffrast_antialias_silhouette`

You are tasked with migrating **NVlabs nvdiffrast Differentiable Mesh Silhouette Antialiasing** (`NVlabs/nvdiffrast`, `csrc/common/antialias.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Operator Semantics
Given a rasterized color image `color: [B, H, W, C]` (`C = 3` or `4`), triangle ID buffer `rast_tri_id: [B, H, W]` (`int32`, `0` = background, `1..T` = 1-based triangle ID), clip-space vertex positions `pos_clip: [V, 4]`, and triangle indices `tri_idx: [T, 3]`:
1. For every adjacent pixel pair `(p0, p1)` along horizontal (`d = 0`, `p1 = (y, x+1)`) and vertical (`d = 1`, `p1 = (y+1, x)`) edges where `id0 != id1` (and at least one ID is `> 0`):
   - Select the foreground triangle `tri` and sign `ds in {+1, -1}` (`+1` if `id0` is foreground, `-1` if `id1` is foreground; if both `> 0`, select the triangle with smaller mean clip-space NDC depth `(z0/w0 + z1/w1 + z2/w2)/3`, tie-breaking to `id0`).
   - Project the 3 vertices of `tri` to screen space centered at the foreground pixel `(px + 0.5, py + 0.5)` (`xh = W/2, yh = H/2`; swap `(x, y)` for `d = 1`).
   - Across the 3 edges of `tri` straddling `y = 0` (`ya * yb <= 0` and `|dy| > 1e-12`), compute `de = ds * (xa * dy - ya * dx) / dy` and select the edge with maximum `de`.
   - If `|dy| >= |dx|` and `de in (-0.0625, 1.0625)`, clamp `dc = clamp(de, 0, 1)` and compute coverage `alpha = ds * (0.5 - dc) in [-0.5, 0.5]`.
   - If `alpha > 0`: add `alpha * (color[p1] - color[p0])` to `out[p0]`. If `alpha < 0`: add `alpha * (color[p1] - color[p0])` to `out[p1]`.
2. Notice each pixel `(b, y, x)` only receives contributions from its 4 incident pairs (right with `alpha > 0`, left with `alpha < 0`, down with `alpha > 0`, up with `alpha < 0`), enabling **100% deterministic, zero-atomic** per-pixel/per-tile execution!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream `nvdiffrast` `antialias.cu`, standalone SM90 `nvdiffrast_antialias_silhouette.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def nvdiffrast_antialias_silhouette(
    color: torch.Tensor,        # [B, H, W, C] float32 (C = 3 or 4)
    rast_tri_id: torch.Tensor,  # [B, H, W] int32
    pos_clip: torch.Tensor,     # [V, 4] float32
    tri_idx: torch.Tensor,      # [T, 3] int32
) -> torch.Tensor:              # [B, H, W, C] float32
```

## Hard Rules (Anti-Cheat)
1. Silhouette discontinuity detection, edge-intersection solving, and coverage blending **must** run inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.nonzero`, `torch.index_add_`, `torch.scatter_add_`, or `torch.where` in `/workspace/solution.py`.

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
