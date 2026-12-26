# CUDA-to-Ascend Operator Migration & Optimization (L4 — Multi-Scale Deformable Attention): `deformable_attn_msda`

You are tasked with migrating **Multi-Scale Deformable Attention (`MSDeformAttn`)** from **fundamentalvision/Deformable-DETR** (`models/ops/src/cuda/ms_deform_im2col_cuda.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
Given FP32 `value: [B, S_total, M_heads, C_dim]`, INT64 `spatial_shapes: [L, 2]` (`(H_l, W_l)`), INT64 `level_start_index: [L]`, FP32 `sampling_locations: [B, Q, M_heads, L, P, 2]` (normalized `(loc_w, loc_h)`), and FP32 `attention_weights: [B, Q, M_heads, L, P]`:
For each `(b, q, m)` and channel `c in [0, C_dim)`:
1. Initialize `acc = 0.0`.
2. For each feature level `l in [0, L)` with `(H_l, W_l) = spatial_shapes[l]`, `start = level_start_index[l]`, and each sampling point `p in [0, P)`:
   - `loc_w = sampling_locations[b, q, m, l, p, 0]`, `loc_h = sampling_locations[b, q, m, l, p, 1]`
   - `h_im = loc_h * H_l - 0.5`, `w_im = loc_w * W_l - 0.5`
   - If `h_im > -1.0 && w_im > -1.0 && h_im < H_l && w_im < W_l`:
     - `h_low = floor(h_im)`, `w_low = floor(w_im)`, `h_high = h_low + 1`, `w_high = w_low + 1`
     - `lh = h_im - h_low`, `lw = w_im - w_low`, `hh = 1 - lh`, `hw = 1 - lw`
     - Zero-padded bilinear gather of the 4 corners `(h_low, w_low)`, `(h_low, w_high)`, `(h_high, w_low)`, `(h_high, w_high)` from `value[b, start + y*W_l + x, m, c]`
     - `acc += (hh*hw*v1 + hh*lw*v2 + lh*hw*v3 + lh*lw*v4) * attention_weights[b, q, m, l, p]`
3. Write `output[b, q, m, c] = acc` (`[B, Q, M_heads, C_dim]`).

## Why This Task Is Hard on Ascend 910B3
- Combines **irregular data-dependent 2D bilinear gathers** across `L=4` pyramid scales × `P=4` points with contiguous `C_dim = 32` or `64` (`128 B` or `256 B`) channel bursts!
- High-HAP Ascend C optimizations: batch `sampling_locations` & `attention_weights` across a tile of queries, pipeline MTE2 corner gathers with Vector `Axpy` via double-buffering, and cache small upper-pyramid levels (`13x13`, `16x16`, `25x25`) directly in UB to cut HBM traffic!

## Source & Workspace
- `/workspace/cuda_ref/ms_deform_im2col_cuda.cuh` — Upstream Deformable-DETR CUDA kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `grid_sample`, `einsum`, `matmul`, `bmm`, `mm`, or `interpolate` in `/workspace/solution.py`.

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
