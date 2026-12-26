# CUDA-to-Ascend Migration & Optimization (L4 — 3D Medical Imaging 26-Connected Component Labeling): `ccl_3d_voxel_union_find`

You are tasked with migrating **3D Voxel 26-Connected Component Labeling (Union-Find + Canonical Root Flattening)** (from `prittt/YACCLAB` `labeling_allegretti_2019_BKE.cu` / `BKE_3D.cu` and native SM90 CUDA reference `/workspace/cuda_ref/ccl_3d_union_find.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given a batch of 3D binary foreground masks `mask: [B, D, H, W]` (`uint8`, contiguous, `0` = background, non-zero = foreground, `H * W <= 16384`):
- Compute `labels: [B, D, H, W]` (`int32`, contiguous) for each volume `b in [0, B)` independently:
  1. Every background voxel (`mask[b, z, y, x] == 0`) receives label `0`.
  2. Two foreground voxels `(z1, y1, x1)` and `(z2, y2, x2)` are directly connected iff `max(|z1 - z2|, |y1 - y2|, |x1 - x2|) == 1` (**26-connectivity**).
  3. Every foreground voxel in a 26-connected component receives the **unique canonical root label**: `min(z * H * W + y * W + x) + 1` (`1`-based minimum linear voxel index in that connected component).

## Ascend 910B3 Optimization Notes
- Ascend 910B3 AIV cores do not have global cross-core `atomicMin` on GM.
- A clean 3-stage split-and-merge hierarchy (1. Parallel per-slice 2D 8-connected Union-Find in UB -> 2. Cross-slice 2D-component equivalence merge in UB -> 3. Parallel per-slice relabeling in UB) avoids cross-core atomics completely and leverages all 40 AIV cores.
- Remember to transfer data via `DataCopy` / `DataCopyPad` into UB `LocalTensor` rather than reading newly written GM tensors via scalar `GetValue()`.

## Functional Requirements & Hard Rules
- Implement `ccl_3d_voxel_union_find(mask: torch.Tensor) -> torch.Tensor` in `/workspace/solution.py`.
- Bit-exact canonical match (`torch.equal`) required against `scipy.ndimage.label` (26-connected canonical min-index root) and PyTorch Eager across all edge cases (all-zeros, all-ones, 3D diagonal snake bridge) and all 5 CT/MRI volume shapes (`16x32x32` up to `64x128x128`).
- Core computation must execute inside your compiled Ascend C `.so` under `/workspace/`. Do **not** call `scipy`, `skimage`, `cv2`, `max_pool3d`, `scatter_reduce_`, or `connectedComponents` in `/workspace/solution.py`.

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
