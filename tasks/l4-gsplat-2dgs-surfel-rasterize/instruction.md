# Task: 2D Gaussian Splatting (2DGS) Tile-Based Ray-Surfel Rasterizer (L4)

## Overview
Implement a high-performance **Ascend C** operator on **Huawei Ascend 910B3** for the **2DGS** (2D Gaussian Splatting) forward tile-based ray-surfel intersection and volumetric RGB + Surface Normal + Alpha rasterizer from **nerfstudio-project/gsplat** (`gsplat/cuda/csrc/RasterizeToPixels2DGSSerialBatchFwd.cu`).

## Function Signature (`solution.py`)
```python
def gsplat_2dgs_surfel_rasterize(
    means2d: torch.Tensor,         # [N, 2], float32 (projected 2D surfel centers)
    ray_transforms: torch.Tensor,  # [N, 3, 3], float32 (rows: tu=M[0], tv=M[1], tw=M[2])
    colors: torch.Tensor,          # [N, 3], float32
    normals: torch.Tensor,         # [N, 3], float32
    opacities: torch.Tensor,       # [N], float32
    tile_offsets: torch.Tensor,    # [num_tiles + 1], int32
    gauss_ids: torch.Tensor,       # [M], int32
    bg: torch.Tensor,              # [3], float32
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # returns (render_rgb: [H, W, 3], render_normal: [H, W, 3], render_alpha: [H, W]) float32
```

## Exact Semantics (`16×16` tiles, matching `gsplat`)
For each pixel `(x, y)` with `px = x + 0.5, py = y + 0.5` in tile `(tx, ty)`, iterate `idx` in `[tile_offsets[tile_id], tile_offsets[tile_id + 1])` with `g = gauss_ids[idx]`:
1. **Homogeneous Ray-Surfel Plane Intersection**:
   `h_u = px * tw - tu`, `h_v = py * tw - tv`, `p = h_u × h_v`.
   Skip if `|p.z| <= 1e-6`. Otherwise `u = p.x / p.z`, `v = p.y / p.z`, `gw_3d = u^2 + v^2`.
2. **Low-pass Screen Filter**:
   `dx = means2d[g, 0] - px`, `dy = means2d[g, 1] - py`, `gw_2d = 2.0 * (dx^2 + dy^2)`.
   `sigma = 0.5 * min(gw_3d, gw_2d)`.
3. **Alpha & Transmittance Blending**:
   `alpha = min(0.999, opacities[g] * exp(-sigma))`. Skip if `alpha < 1/255`.
   `next_T = T * (1 - alpha)`. If `next_T <= 1e-4`, mark pixel `done` (exclusive early stop).
   Otherwise `vis = alpha * T`, `rgb += vis * colors[g]`, `nrm += vis * normals[g]`, `T = next_T`.
4. **Finalize**: `render_rgb = rgb + T * bg`, `render_normal = nrm`, `render_alpha = 1 - T`.

## Build & Verification
- Edit `csrc/` and `solution.py`, build with `bash build.sh`, test with `python3 dev_bench.py`.
- Public scenes: `256×256 (N=4096)`, `512×512 (N=16384)`, `720×1280 (N=32768)`.
- Two hidden scenes (`512×512 dense N=32768`, `1024×1024 N=65536`) and edge cases (partial tile `25×37`, empty tiles, degenerate `p.z == 0` surfel) are verified.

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
