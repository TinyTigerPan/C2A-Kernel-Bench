# CUDA-to-Ascend Operator Migration & Optimization (L4 — Instant-NGP 3D Hash-Grid Encoding): `hashgrid_encode`

You are tasked with migrating **Instant-NGP Multi-Resolution 3D Spatial Hash-Grid Encoding** from **NVlabs/tiny-cuda-nn** (`include/tiny-cuda-nn/encodings/grid.h`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline without materializing intermediate `[N, 8, F]` gathered corner tensors in HBM.

## Mathematical Specification
Given:
- `coords`: `[N, 3]` FP32 coordinates in `[0, 1]^3`
- `embeddings`: `[L * T_hash, F]` FP32 multi-resolution hash tables (`L = 16`, `T_hash` power of 2 in `{16384, 65536}`, `F = 2`)
- `resolutions`: `[L]` int32 grid resolutions per level (geometric progression from `16` to `512`)

Compute `out: [N, L * F]` FP32:
For each point `n in [0, N)` with `(x, y, z) = coords[n]` and each level `l in [0, L)`:
1. Scale: `px = x * (resolutions[l] - 1)`, `py = y * (resolutions[l] - 1)`, `pz = z * (resolutions[l] - 1)`.
2. Floor & fractional weights: `ix = floor(px)`, `iy = floor(py)`, `iz = floor(pz)`, `fx = px - ix`, `fy = py - iy`, `fz = pz - iz`.
3. For all 8 voxel corners `(dx, dy, dz) in {0, 1}^3`:
   - Instant-NGP prime-XOR 3D spatial hash (unsigned 32-bit arithmetic):
     `h = (((ix + dx) * 1u) ^ ((iy + dy) * 2654435761u) ^ ((iz + dz) * 805459861u)) & (T_hash - 1)`
   - Trilinear weight: `w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz)`.
   - Accumulate `w * embeddings[l * T_hash + h]` into `out[n, l*F : (l+1)*F]`.

## Why This Task Is Hard on Ascend 910B3
- Eager PyTorch performs `L * 8 = 128` separate random HBM gather + multiply-add passes over `[N, 2]`, saturating HBM bandwidth and kernel launch overhead.
- On Ascend 910B3, each AI Core has 192 KB UB — enough to stage 64–128 KB slices of the hash table directly in UB (turning random HBM gathers into local UB reads!) and fuse all 16 levels + 8 trilinear corners into a single contiguous HBM write!

## Source & Workspace
- `/workspace/cuda_ref/grid.h` — Upstream `NVlabs/tiny-cuda-nn` CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured native SM90 H100 PCIe timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def hashgrid_encode(
    coords: torch.Tensor,
    embeddings: torch.Tensor,
    resolutions: torch.Tensor,
) -> torch.Tensor:
```

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `index_select`, `gather`, `embedding`, `grid_sample`, or `take` in `/workspace/solution.py`.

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
