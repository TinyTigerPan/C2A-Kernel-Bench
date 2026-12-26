# CUDA-to-Ascend Operator Migration & Optimization (L4 — 3D Eikonal PDE Godunov Upwind Solver): `eikonal_redblack_3d`

You are tasked with migrating a **3D Eikonal Equation (`|grad T| = 1/c(x)`) Godunov Upwind Red-Black Checkerboard Gauss-Seidel Solver** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given initial travel-time grid `T_init: [NZ, NY, NX]` (FP32, `0.0` at Dirichlet source voxels, large finite value e.g. `1e6` elsewhere), slowness field `slowness: [NZ, NY, NX]` (FP32, `h = 1/c(x) > 0`), and `n_iters: int`:

Starting from `T = T_init.clone()`, perform `n_iters` Red-Black Checkerboard Gauss-Seidel iterations. Each iteration executes two half-sweeps:
1. **Red half-sweep (`color = 0`)**: update all voxels `(z, y, x)` with `(z + y + x) % 2 == 0` simultaneously using current neighbor values.
2. **Black half-sweep (`color = 1`)**: update all voxels `(z, y, x)` with `(z + y + x) % 2 == 1` simultaneously using the newly updated Red neighbor values.

For each updated voxel `(z, y, x)` with `h = slowness[z, y, x]`:
- Let `tx = min(T[z,y,x-1], T[z,y,x+1])`, `ty = min(T[z,y-1,x], T[z,y+1,x])`, `tz = min(T[z-1,y,x], T[z+1,y,x])` (out-of-bounds neighbors take value `1e30`).
- Sort `(tx, ty, tz)` ascending into `a <= b <= c`.
- Exact 3D Godunov upwind quadratic update:
  - **1D**: `t1 = a + h`. If `t1 <= b`, `t_cand = t1`.
  - **2D**: else `t2 = 0.5 * (a + b + sqrt(max(0, 2*h^2 - (a - b)^2)))`. If `t2 <= c`, `t_cand = t2`.
  - **3D**: else `t3 = (a + b + c + sqrt(max(0, 3*h^2 - (a-b)^2 - (b-c)^2 - (a-c)^2))) / 3.0`, `t_cand = t3`.
- Update: `T_new[z, y, x] = min(T_old[z, y, x], t_cand)`.

*(Note: writing the 3D discriminant in difference form `3*h^2 - (a-b)^2 - (b-c)^2 - (a-c)^2` is algebraically identical to `(a+b+c)^2 - 3*(a^2+b^2+c^2-h^2)` and prevents FP32 catastrophic cancellation on unreached `1e6` voxels!)*

## Source & Workspace
- `/workspace/cuda_ref/` — Standalone SM90 CUDA reference `eikonal_redblack_3d.cu` and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. The 3D Godunov upwind sorting, quadratic solver, and Red-Black sweeps **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.sqrt`, `torch.minimum`, `torch.maximum`, `torch.where`, or `F.pad` in `/workspace/solution.py`.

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
