# CUDA-to-Ascend Operator Migration & Optimization (L4 - Computational Mechanics High-Order FEM): `fem_hexahedral_stiffness`

Migrate and optimize the **High-Order Spectral Element Matrix-Free 3D Hexahedral Diffusion/Stiffness Operator** (`CEED/libCEED`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given per-element nodal DOFs `u_elem: [E, P, P, P]` (FP32, `P <= 6`), 1D interpolation matrix `B_1d: [Q, P]` (FP32, `Q <= 6`), 1D derivative matrix `D_1d: [Q, P]` (FP32), and symmetric 3x3 quadrature metric/Jacobian tensors `q_data: [E, Q, Q, Q, 6]` (FP32, ordered `(g00, g01, g02, g11, g12, g22)`):
For each hexahedral element `e in 0..E-1`:
1. **Forward 3D Sum-Factorized Gradient** at quadrature points `(i, j, k) in [0..Q-1]^3`:
   - `du_dr = (D_1d (x) B_1d (x) B_1d) u_elem[e]`
   - `du_ds = (B_1d (x) D_1d (x) B_1d) u_elem[e]`
   - `du_dt = (B_1d (x) B_1d (x) D_1d) u_elem[e]`
2. **Quadrature Point Symmetric 3x3 Action**:
   - `f_r = g00 * du_dr + g01 * du_ds + g02 * du_dt`
   - `f_s = g01 * du_dr + g11 * du_ds + g12 * du_dt`
   - `f_t = g02 * du_dr + g12 * du_ds + g22 * du_dt`
3. **Transposed 3D Sum-Factorized Accumulation**:
   - `v_elem[e] = (D_1d^T (x) B_1d^T (x) B_1d^T) f_r + (B_1d^T (x) D_1d^T (x) B_1d^T) f_s + (B_1d^T (x) B_1d^T (x) D_1d^T) f_t`

## Source & Workspace
- `/workspace/cuda_ref/fem_hexahedral_stiffness.cu` -- Self-contained native CUDA sm_90 kernel.
- `/workspace/cuda_ref/libceed_cuda_gen_operator_build.cpp`, `libceed_cuda_ref_basis.c`, `libceed_poisson3dapply.c` -- Authentic `CEED/libCEED` upstream references.
- `/workspace/cuda_ref/h100_baseline.json` -- Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fem_hexahedral_stiffness(
    u_elem: torch.Tensor,
    B_1d: torch.Tensor,
    D_1d: torch.Tensor,
    q_data: torch.Tensor,
) -> torch.Tensor:
```
Returns `v_elem: [E, P, P, P]` (FP32). Accuracy: `atol=1e-4, rtol=1e-4`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `tensordot`, `linear`, `addmm`, or `@` in `/workspace/solution.py`.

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
