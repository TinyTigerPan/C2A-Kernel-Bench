# CUDA-to-Ascend Operator Migration & Optimization (L4 — 3D DDA Ray Marching + Empty-Space Skipping): `nerfacc_octree_raymarch`

You are tasked with migrating **NeRFAcc Hierarchical 3D Occupancy-Grid Bitmask DDA Ray Marching** (`nerfstudio-project/nerfacc`, `nerfacc/cuda/csrc/grid.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Operator Semantics
Given a batch of 3D rays `(rays_o, rays_d)` with near/far bounds `(t_min, t_max)`, an axis-aligned bounding box `aabb = [xmin, ymin, zmin, xmax, ymax, zmax]`, and a bit-packed 3D binary occupancy grid `occ_bitfield` of shape `[G^3 / 8]` (`uint8`, `G = 64` or `128`, bit `(vid & 7)` of byte `(vid >> 3)` for `vid = (ix * G + iy) * G + iz`):
1. Compute the ray-AABB slab intersection `[t_enter, t_exit]` clamped to `[t_min[r], t_max[r]]`.
2. Along `[t_enter, t_exit)` on the uniform step lattice `t0 = t_enter + k * step_size`, `t1 = min(t0 + step_size, t_exit)`, `tm = 0.5 * (t0 + t1)`:
   - Evaluate the voxel `(ix, iy, iz)` containing `p = o + tm * d` (clamped to `[0, G-1]`).
   - Emit `[t0, t1]` into compacted output slots `t_starts[r, slot]`, `t_ends[r, slot]` **only when the voxel's occupancy bit is 1**, stopping once `n_samples[r] == max_steps` or `t0 >= t_exit`.
   - Use **3D DDA empty-space skipping** to jump across empty voxels without evaluating intermediate empty steps!
   - Zero all unused trailing slots `[n_samples[r], max_steps)` in `t_starts` and `t_ends`.

Unfused PyTorch Eager must materialize dense `[R, K_dense, 3]` ray positions, query the bitfield, and compact valid intervals — wasting huge HBM bandwidth and compute on empty space. On Ascend 910B3, the `G = 64` bitfield (`32 KB`) fits completely inside each AICore's `192 KB` Unified Buffer (UB)!

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream `nerfacc` `grid.cu`, `utils_grid.cuh`, standalone SM90 `nerfacc_octree_raymarch.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def nerfacc_octree_raymarch(
    rays_o: torch.Tensor,        # [R, 3] float32
    rays_d: torch.Tensor,        # [R, 3] float32
    t_min: torch.Tensor,         # [R] float32
    t_max: torch.Tensor,         # [R] float32
    occ_bitfield: torch.Tensor,  # [G^3 // 8] uint8 (G = 64 or 128)
    aabb: torch.Tensor,          # [6] float32
    step_size: float,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Returns (t_starts [R, max_steps] fp32, t_ends [R, max_steps] fp32, n_samples [R] int32)
```

## Hard Rules (Anti-Cheat)
1. Core DDA ray marching, occupancy lookup, and sample compaction **must** run inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.nonzero`, `torch.cumsum`, `torch.where`, `torch.floor`, `torch.scatter`, or `torch.masked_select` in `/workspace/solution.py`.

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
