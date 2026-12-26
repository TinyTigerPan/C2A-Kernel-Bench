# CUDA-to-Ascend Operator Migration & Optimization (L3 — 3DGS Tile Binning & Radix Sort): `gsplat_tile_binning`

You are tasked with migrating the **3D Gaussian Splatting Tile Intersection Counting, Prefix Sum, 64-bit `(tile_id, depth_u32)` Key Emission & Per-Tile Radix Sorting** pipeline from **nerfstudio-project/gsplat** (`gsplat/cuda/csrc/IntersectTile.cu` & `Intersect.h`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
Given projected 2D Gaussians:
- `means2d`: `[N, 2]` (`float32`, `(x, y)` in pixel coordinates)
- `radii`: `[N]` (`int32`, Gaussians with `radii[g] <= 0` are culled)
- `depths`: `[N]` (`float32`, strictly positive `> 0`)
- `tile_width`, `tile_height`, `tile_size` (`int`, default `16`)

Let `num_tiles = tile_height * tile_width`, `inv_ts = 1.0 / tile_size`.
For each Gaussian `g in [0, N)`:
1. If `radii[g] <= 0`: `tiles_per_gauss[g] = 0`, emit no intersections.
2. Otherwise:
   - `tr = float(radii[g]) * inv_ts`, `tx = means2d[g, 0] * inv_ts`, `ty = means2d[g, 1] * inv_ts`
   - `tx_min = clamp(int(floor(tx - tr)), 0, tile_width)`
   - `ty_min = clamp(int(floor(ty - tr)), 0, tile_height)`
   - `tx_max = clamp(int(ceil(tx + tr)), 0, tile_width)`
   - `ty_max = clamp(int(ceil(ty + tr)), 0, tile_height)`
   - `tiles_per_gauss[g] = max(0, tx_max - tx_min) * max(0, ty_max - ty_min)`
3. Emit `(tile_id = y * tile_width + x, depth = depths[g], gauss_id = g)` for every `y in [ty_min, ty_max), x in [tx_min, tx_max)`.
4. Group all `M_total = sum(tiles_per_gauss)` intersections by `tile_id in [0, num_tiles)`, and sort entries inside every tile ascending by `(depths[g], g)` (IEEE-754 positive float32 bit ordering with ascending `gauss_id` tie-breaking).
5. Return `(tiles_per_gauss: [N] int32, isect_offsets: [num_tiles + 1] int32, isect_gauss_ids: [M_total] int32)` with `isect_offsets[0] == 0` and `isect_offsets[num_tiles] == M_total`.

All 3 output tensors are checked for **exact bit-for-bit integer equality**.

## Why This Task Is Hard on Ascend 910B3
- Unlike CUDA (which leans on `cub::DeviceScan` + `cub::DeviceRadixSort` over millions of 64-bit keys), Ascend 910B3 has **40 AI Cores with 192 KB UB each** and no CUB library!
- Achieving high HAP requires combining per-core private tile histograms in UB (zero atomics!), parallel prefix sums, coalesced batched scatter, and fast in-UB per-tile radix/bitonic sorting!

## Source & Workspace
- `/workspace/cuda_ref/IntersectTile.cu`, `Intersect.h` — Upstream `gsplat` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `sort`, `argsort`, `cumsum`, `searchsorted`, `bincount`, `bucketize`, `scatter`, or `topk` in `/workspace/solution.py`.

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
