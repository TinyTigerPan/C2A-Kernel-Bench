# CUDA-to-Ascend Operator Migration & Optimization (L3 - Sparse Linear Algebra & GNN): `csr_spmm_balanced`

Migrate and optimize **Load-Balanced CSR Sparse-Dense Matrix Multiplication (`C = A_csr @ B_dense`)** under power-law degree skew (`dmlc/dgl` `src/array/cuda/spmm.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given a sparse matrix `A` in Compressed Sparse Row (CSR) format (`M x K`, `NNZ` nonzeros, power-law degree distribution with hub rows mixed with low-degree and empty rows) and dense matrix `B_mat: [K, N]` (`N = 64` or `128`):
- `row_ptr: [M + 1]` INT32 contiguous (`row_ptr[0] = 0`, `row_ptr[M] = NNZ`)
- `col_idx: [NNZ]` INT32 contiguous (`0 <= col_idx[e] < K`)
- `values: [NNZ]` FP32 contiguous
- `B_mat: [K, N]` FP32 contiguous
- Output `C: [M, N]` FP32 where for every row `r in [0, M)` and feature `n in [0, N)`:
  `C[r, n] = sum_{e = row_ptr[r]}^{row_ptr[r+1] - 1} values[e] * B_mat[col_idx[e], n]` (zero if `row_ptr[r] == row_ptr[r+1]`).

## Source & Workspace
- `/workspace/cuda_ref/csr_spmm_balanced.cu` — Self-contained native CUDA SM90 merge-path load-balanced CSR SpMM kernel.
- `/workspace/cuda_ref/spmm.cu`, `/workspace/cuda_ref/spmm.cuh` — Authentic upstream `dmlc/dgl` CUDA SpMM sources.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def csr_spmm_balanced(
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    values: torch.Tensor,
    B_mat: torch.Tensor,
) -> torch.Tensor:
```
Returns `C: [M, N]` FP32. Accuracy: `atol=1e-3, rtol=1e-3`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `sparse`, `spmm`, `mm`, `matmul`, `bmm`, `einsum`, `index_add`, `index_add_`, `scatter_add`, `scatter_add_`, `index_select`, `gather`, `repeat_interleave`, or `@` in `/workspace/solution.py`.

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
