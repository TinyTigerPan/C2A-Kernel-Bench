# CUDA-to-Ascend Operator Migration & Optimization (L3 — Bilateral Grid Trilinear Slicing + Affine Color Transform): `hdrnet_bilateral_grid_slice`

You are tasked with migrating **HDRNet Fused 3D Bilateral Grid Slicing & Local 3x4 Affine Color Transform** (`mgharbi/hdrnet`, `hdrnet/ops/bilateral_slice.cu.cc`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Operator Semantics
Given a learned 3D bilateral grid of affine coefficients `grid: [B, 12, D_g, H_g, W_g]`, per-pixel luminance guidance map `guide: [B, H, W]` in `[0, 1]`, and RGB image `img: [B, 3, H, W]`:
1. For each pixel `(b, y, x)`:
   - Map to half-pixel-centered continuous 3D grid coordinates:
     - `gx = (x + 0.5) * W_g / W - 0.5`
     - `gy = (y + 0.5) * H_g / H - 0.5`
     - `gz = clamp(guide[b, y, x], 0.0, 1.0) * D_g - 0.5`
   - Trilinearly interpolate all 12 affine coefficients `a[0..11]` from the 8 surrounding grid voxels (clamped to `[0, D_g-1] x [0, H_g-1] x [0, W_g-1]`, matching `align_corners=False, padding_mode='border'`).
   - Immediately apply the local `3x4` affine color transform in registers/UB **without materializing `[B, 12, H, W]` to HBM**:
     `out[b, c, y, x] = a[c*4 + 0]*r + a[c*4 + 1]*g + a[c*4 + 2]*b + a[c*4 + 3]` for `c in {0, 1, 2}`.

Unfused PyTorch Eager calls `F.grid_sample`, writing a massive `[B, 12, H, W]` tensor to HBM (e.g., `~100 MB` at 1080p!) and re-reading it for the affine transform. On Ascend 910B3, consecutive output rows share the same `(y0, y1)` grid slices (`12 * D_g * W_g * 4 <= 24 KB`), fitting easily in UB for single-pass fused slicing + affine transform!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream `mgharbi/hdrnet` `bilateral_slice.cu.cc`, standalone SM90 `hdrnet_bilateral_grid_slice.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def hdrnet_bilateral_grid_slice(
    grid: torch.Tensor,   # [B, 12, D_g, H_g, W_g] float32
    guide: torch.Tensor,  # [B, H, W] float32
    img: torch.Tensor,    # [B, 3, H, W] float32
) -> torch.Tensor:        # [B, 3, H, W] float32
```

## Hard Rules (Anti-Cheat)
1. Trilinear bilateral grid slicing and 3x4 affine color transformation **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `F.grid_sample`, `torch.nn.functional.grid_sample`, `torch.einsum`, or `torch.matmul` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L3)**: **45 minutes** (`2700s` hard timeout; soft finish target at **43.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
