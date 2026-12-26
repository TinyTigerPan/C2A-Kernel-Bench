# CUDA-to-Ascend Operator Migration & Optimization (L3 - CompPhysics PDE Tridiagonal Solver): `batched_thomas_tridiag`

Migrate and optimize the **Batched Tridiagonal Linear Solver (`cuSPARSE gtsv2StridedBatch` / Vectorized Thomas Algorithm)** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given strictly diagonally dominant tridiagonal systems (`|d[b, i]| > |dl[b, i]| + |du[b, i]|`, so pivoting is never required):
- `dl, d, du, rhs`: `[B, N]` FP32 contiguous tensors (`B = 1024..16384`, `N = 64..512`, `dl[:, 0]` and `du[:, N-1]` ignored / zero).
- Output `x: [B, N]` FP32 solving for each batch item `b in [0, B)`:
  - `d[b, 0]*x[b, 0] + du[b, 0]*x[b, 1] = rhs[b, 0]`
  - `dl[b, i]*x[b, i-1] + d[b, i]*x[b, i] + du[b, i]*x[b, i+1] = rhs[b, i]` (`0 < i < N-1`)
  - `dl[b, N-1]*x[b, N-2] + d[b, N-1]*x[b, N-1] = rhs[b, N-1]`

## Source & Workspace
- `/workspace/cuda_ref/batched_thomas_tridiag.cu` — Self-contained native CUDA SM90 coalesced batched Thomas solver.
- `/workspace/cuda_ref/cusparse_gtsv_strided_batch.c` — Upstream `NVIDIA/CUDALibrarySamples` cuSPARSE batched banded solver reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def batched_thomas_tridiag(
    dl: torch.Tensor,
    d: torch.Tensor,
    du: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
```
Returns `x: [B, N]` FP32. Accuracy: `atol=1e-4, rtol=1e-4`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `linalg`, `solve`, `tridiagonal`, `cholesky`, `lu`, `inv`, `matmul`, `bmm`, `mm`, `einsum`, or `@` in `/workspace/solution.py`.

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
