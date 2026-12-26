# CUDA-to-Ascend Operator Migration & Optimization (L3 — 3DGS EWA 3D-to-2D Projection): `gsplat_proj_2d_cov`

You are tasked with migrating the **3D Gaussian Splatting Fused EWA 3D-to-2D Projection** kernel from **nerfstudio-project/gsplat** (`gsplat/cuda/csrc/ProjectionEWA3DGSFused.cu` & `gsplat/cuda/include/Utils.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification (Pinhole Camera Model)
Given `means: [N, 3]`, `quats: [N, 4]` `(w, x, y, z)`, `scales: [N, 3]`, `viewmats: [C, 4, 4]` (row-major `[R | t; 0 1]`), `Ks: [C, 3, 3]` (`fx=K[0,0], fy=K[1,1], cx=K[0,2], cy=K[1,2]`), and scalars `(image_width, image_height, eps2d=0.3, near_plane=0.01, far_plane=1e10, radius_clip=0.0)`:
For each camera `c in [0, C)` and Gaussian `g in [0, N)`:
1. World-to-camera transform: `mean_c = R * mean + t`. Cull if `mean_c.z < near_plane` or `mean_c.z > far_plane`.
2. Normalize `q = (w, x, y, z)` (`inorm = rsqrt(max(w^2+x^2+y^2+z^2, 1e-12))`), construct rotation `R_q`, `M = R * R_q * diag(scales)`, and camera-space 3D covariance `cov_c = M * M^T` (symmetric 3x3).
3. EWA perspective Jacobian projection (`persp_proj` from `gsplat/Utils.cuh`):
   - `tan_fovx = 0.5*W/fx`, `tan_fovy = 0.5*H/fy`
   - `lim_xp = (W-cx)/fx + 0.3*tan_fovx`, `lim_xn = cx/fx + 0.3*tan_fovx`
   - `lim_yp = (H-cy)/fy + 0.3*tan_fovy`, `lim_yn = cy/fy + 0.3*tan_fovy`
   - `rz = 1/mean_c.z`, `tx = mean_c.z * clamp(mean_c.x * rz, -lim_xn, lim_xp)`, `ty = mean_c.z * clamp(mean_c.y * rz, -lim_yn, lim_yp)`
   - `J = [[fx*rz, 0, -fx*tx*rz^2], [0, fy*rz, -fy*ty*rz^2]]`, `cov2d = J * cov_c * J^T`
   - `mean2d = (fx * mean_c.x * rz + cx, fy * mean_c.y * rz + cy)`
4. Low-pass filter blur & anti-aliasing compensation:
   - `det_orig = c00*c11 - c01^2`, `c00 += eps2d`, `c11 += eps2d`, `det_blur = c00*c11 - c01^2`. Cull if `det_blur <= 0`.
   - `compensation = sqrt(max(0.005^2, det_orig / det_blur))`
   - Conic (2x2 inverse): `(c11/det_blur, -c01/det_blur, c00/det_blur)`
5. Bounding box & frustum culling (`GAUSSIAN_EXTEND = 3.33`):
   - `radius_x = ceil(3.33 * sqrt(c00))`, `radius_y = ceil(3.33 * sqrt(c11))`
   - Cull if `(radius_x <= radius_clip && radius_y <= radius_clip)` or `mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= W || mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= H`.
6. Output zero for all culled entries. Return `(radii, means2d, depths, conics, compensations)` with shapes `[C,N,2]` (`int32`), `[C,N,2]`, `[C,N]`, `[C,N,3]`, `[C,N]` (`float32`).

## Why This Task Is Hard on Ascend 910B3
- Fuses quaternion normalization, 3x3 matrix products, EWA Jacobian projection, 2x2 determinant/inverse, `sqrt`/`ceil`, and multi-condition frustum culling across `C * N` elements.
- Vectorizing across `TILE_N = 64..256` Gaussians in SoA form on Ascend's 64-lane FP32 Vector Unit + reusing `cov3d` across multiple cameras `C > 1` + double-buffering MTE2/V/MTE3 delivers dramatic speedups!

## Source & Workspace
- `/workspace/cuda_ref/ProjectionEWA3DGSFused.cu`, `Utils.cuh`, `Common.h` — Upstream `gsplat` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `bmm`, `mm`, `einsum`, `inv`, `inverse`, `linalg`, `sqrt`, `rsqrt`, or `ceil` in `/workspace/solution.py`.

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
