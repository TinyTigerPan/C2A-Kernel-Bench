# CUDA-to-Ascend Operator Migration & Optimization (L4 — 3D Submanifold Sparse Convolution): `spconv_submanifold_3d`

You are tasked with migrating **3D Point-Cloud Submanifold Sparse Convolution (`3x3x3 = 27` offsets rulebook Gather + Matmul + Scatter-Add)** from **traveller59/spconv** (`src/spconv/reordering.cu`, `indice.cu`, `spconv_ops.cc`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
Given:
- `features`: `[N_active, C_in]` BF16 active voxel features (`C_in in {64, 128}`)
- `weight`: `[27, C_in, C_out]` BF16 3×3×3 sparse convolution kernel weights (`C_out in {64, 128}`)
- `bias`: `[C_out]` BF16 bias vector
- `neighbor_idx`: `[N_active, 27]` int32 rulebook table (`neighbor_idx[i, k]` is the active input voxel index in `[0, N_active)` for kernel offset `k in 0..26`, or `-1` if that neighbor is empty)

Compute `out: [N_active, C_out]` BF16:
```
out[i] = bf16(fp32(bias) + sum_{k=0..26, neighbor_idx[i, k] >= 0} fp32(features[neighbor_idx[i, k]]) @ fp32(weight[k]))
```

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch loops over 27 offsets with boolean masking, separate host-synchronized dynamic-shape gathers, 27 small matmuls, and 27 scatter-adds to HBM.
- On Ascend 910B3, fusing the 27-offset Gather-Matmul-Accumulate eliminates intermediate HBM buffers, and grouping active voxels per offset `k` to feed **Cube `Matmul` (313 TFLOP/s BF16)** unlocks massive speedup over vector-only loops!

## Source & Workspace
- `/workspace/cuda_ref/reordering.cu`, `indice.cu`, `spconv_ops.cc` — Upstream `traveller59/spconv` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def spconv_submanifold_3d(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    neighbor_idx: torch.Tensor,
) -> torch.Tensor:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `bmm`, `mm`, `addmm`, `linear`, `einsum`, `conv3d`, or `index_add_` in `/workspace/solution.py`.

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
