# CUDA-to-Ascend Operator Migration & Optimization (L2): `batched_jacobi_9pt_residual`

You are tasked with migrating a scientific PDE / CFD stencil operator inspired by **CUDA-CFD (`jacobi_2d.cu`)** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

The upstream SM90 CUDA kernel uses 2D thread-block shared-memory tiling with 1-cell halos, warp shuffle reductions (`__shfl_xor_sync`), and `atomicAdd` to fuse a 9-point compact Laplacian Jacobi relaxation step with per-batch L2 residual computation. You must re-architect this stencil + reduction pipeline for Ascend Da Vinci AIV vector cores and Unified Buffer (UB) memory.

## Source & Workspace
- `/workspace/cuda_ref/batched_jacobi_2d.cu` — Reference SM90 CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `batched_jacobi_9pt_residual(u: torch.Tensor, rhs: torch.Tensor, omega: float = 0.8) -> tuple[torch.Tensor, torch.Tensor]` in `/workspace/solution.py`:
- Inputs:
  - `u`: Contiguous FP32 NPU tensor of shape `[B, H, W]`.
  - `rhs`: Contiguous FP32 NPU tensor of shape `[B, H, W]`.
  - `omega`: Python `float` relaxation factor (default `0.8`).
- Outputs:
  - `(u_new, res_l2)` where `u_new` is `[B, H, W]` FP32 and `res_l2` is `[B]` FP32 on the same NPU device.
- Exact Math:
  - **Interior points** (`1 <= y <= H - 2`, `1 <= x <= W - 2`):
    - Cardinal neighbors: `N = u[b, y-1, x]`, `S = u[b, y+1, x]`, `W_n = u[b, y, x-1]`, `E = u[b, y, x+1]`
    - Diagonal neighbors: `NW = u[b, y-1, x-1]`, `NE = u[b, y-1, x+1]`, `SW = u[b, y+1, x-1]`, `SE = u[b, y+1, x+1]`
    - 9-point compact Laplacian update:
      `u_jac = (4.0 * (N + S + E + W_n) + (NE + NW + SE + SW) + rhs[b, y, x]) / 20.0`
      `u_new[b, y, x] = (1.0 - omega) * u[b, y, x] + omega * u_jac`
  - **Boundary points** (`y == 0`, `y == H - 1`, `x == 0`, or `x == W - 1`):
    - Dirichlet boundary condition: `u_new[b, y, x] = u[b, y, x]`.
  - **Fused per-batch L2 residual**:
    - `res_l2[b] = sqrt(sum_{y=0..H-1, x=0..W-1} (u_new[b, y, x] - u[b, y, x])^2)`.
- Edge Cases:
  - Must handle `B == 0` gracefully (returning empty `(0, H, W)` and `(0,)` FP32 tensors).
  - Must handle minimal interior grid `(1, 3, 3)` and unaligned odd dimensions `(3, 33, 65)`.

## Hard Rules (Anti-Cheat)
1. You **must** execute the core 9-point stencil update and fused L2 residual reduction inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` stencil, convolution, or reduction APIs (`conv2d`, `unfold`, `pad`, `sum`, `norm`, `linalg`, `sqrt`, `pow`, `square`, `add`, `sub`, `mul`, etc.) in `/workspace/solution.py`.
3. Hidden evaluation tests cover CFD grid sizes up to `(8, 1024, 1024)` and `(32, 512, 512)` as well as edge cases (`B=0`, `(1, 3, 3)`, `(3, 33, 65)`).

## Optimization Hints
- Partition rows across all 40 AIV cores in contiguous `[r_start, r_end)` ranges so adjacent rows `(y-1, y, y+1)` stay hot in UB (via a 3-row rotating ring buffer!) or L2 cache instead of re-reading every row 3 times from HBM!
- Use a rotating 3-row UB buffer with `DataCopyPad` or UB-level shifted views/copies to achieve 32-byte vector alignment while loading each input row from GM only **once**.
- Accumulate per-core squared residual sums in registers and perform a single lightweight cross-core finalize pass (avoiding HBM atomic contention).

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L2)**: **30 minutes** (`1800s` hard timeout; soft finish target at **28.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
