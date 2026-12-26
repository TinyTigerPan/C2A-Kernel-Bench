# CUDA-to-Ascend Operator Migration & Optimization (L4 — 3DGS Tile-Based Alpha-Blending Rasterizer): `gsplat_tile_rasterize`

You are tasked with migrating the **Tile-Based 3D Gaussian Splatting Front-to-Back Alpha-Blending Rasterizer** from **nerfstudio-project/gsplat** (`gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu` & `RasterizeToPixels3DGSDevice.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification (`16x16` Tile Rasterization)
Given projected 2D Gaussians (`means2d: [N, 2]`, `conics: [N, 3]` as `(a, b, c)`, `colors: [N, 3]`, `opacities: [N]`), CSR tile intersection list (`tile_offsets: [grid_h * grid_w + 1]` `int32`, `flatten_ids: [n_isects]` `int32` sorted front-to-back per tile), `background: [3]` (`float32`), and `(image_height, image_width)` with `grid_h = ceil(H/16), grid_w = ceil(W/16)`:
For each pixel `(py_i, px_i)` in tile `(ty, tx)` (`px = px_i + 0.5`, `py = py_i + 0.5`):
1. Initialize transmittance `T = 1.0`, accumulated RGB `rgb = (0, 0, 0)`.
2. Iterate `idx = tile_offsets[tile_id] .. tile_offsets[tile_id + 1] - 1` (`g = flatten_ids[idx]`):
   - `dx = means2d[g, 0] - px`, `dy = means2d[g, 1] - py`
   - `sigma = 0.5 * (a * dx^2 + c * dy^2) + b * dx * dy`
   - Skip if `sigma < 0.0`.
   - `alpha = min(0.99, opacities[g] * exp(-sigma))` (exact `gsplat/Common.h` `MAX_ALPHA = 0.99`).
   - Skip if `alpha < 1.0 / 255.0` (`ALPHA_THRESHOLD`).
   - `next_T = T * (1.0 - alpha)`.
   - If `next_T <= 1e-4` (`TRANSMITTANCE_THRESHOLD`): **break** (pixel saturated, exclude this Gaussian!).
   - Otherwise accumulate `rgb += colors[g] * (alpha * T)` and update `T = next_T`.
3. Final pixel outputs:
   - `render_colors[py_i, px_i] = rgb + T * background`
   - `render_alphas[py_i, px_i] = 1.0 - T`

Return `(render_colors, render_alphas)`.

## Why This Task Is Hard on Ascend 910B3
- Unlike CUDA (where 64–256 SIMT threads cooperate per `16x16` tile), Ascend 910B3 AI Cores are **wide SIMD vector processors** (64 FP32 lanes/repeat)!
- A `16x16 = 256`-pixel tile maps cleanly to **4 SIMD repeats of 64 FP32 lanes** inside Unified Buffer!
- Achieving peak HAP requires: (1) fully vectorizing conic evaluation, `Exp`, alpha clamping, **and** conditional transmittance/RGB blending via Ascend C `Compare`/`Select`/`Axpy` over all 256 pixels, (2) batch-prefetching Gaussian parameters into UB, (3) tile-wide early termination when all 256 pixels saturate, and (4) balancing variable-length tiles across 40 AI Cores!

## Source & Workspace
- `/workspace/cuda_ref/RasterizeToPixels3DGSSerialBatchFwd.cu`, `RasterizeToPixels3DGSDevice.cuh`, `Common.h` — Upstream `gsplat` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `exp`, `clamp`, `where`, `scatter`, or `index_select` in `/workspace/solution.py`.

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
