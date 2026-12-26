# CUDA-to-Ascend Operator Migration & Optimization (L4 - Computational Chemistry O(3)-Equivariant Clebsch-Gordan Tensor Product): `equivariant_cg_tp`

Migrate and optimize the **O(3)-Equivariant Channelwise Clebsch-Gordan Tensor Product (`l_max = 2`: `0e + 1o + 2e` = 9 irreps) fused with Deterministic CSR Graph Convolution** (`OpenEquivariance` / `cuEquivariance` / `e3nn` / `MACE`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given node features `x: [N_nodes, C, 9]` (FP32, `C in {64, 128}`), edge real spherical harmonics `sh: [E, 9]` (FP32, `l=0,1,2`), learned per-path radial edge weights `w: [E, C, 11]` (FP32, covering all 11 parity-allowed `(l1, l2 -> l3)` paths up to `l_max=2`), edge source indices `src_idx: [E]` (INT32), and destination CSR pointer `row_ptr: [N_nodes + 1]` (INT32):
For each destination node `dst`, channel `c`, and output irrep `i3 in 0..8`:
```
out[dst, c, i3] = sum_{e = row_ptr[dst]}^{row_ptr[dst+1]-1}
                    sum_{(i1, i2, i3, p, cg) in CG_83}
                      cg * w[e, c, p] * x[src_idx[e], c, i1] * sh[e, i2]
```
The exact 83 nonzero real-spherical-harmonic Clebsch-Gordan coefficients (verified to `5e-15` SO(3) equivariance and exact O(3) parity) are provided in `/workspace/cuda_ref/equivariant_cg_tp.cu` and `/workspace/dev_bench.py`.

## Source & Workspace
- `/workspace/cuda_ref/equivariant_cg_tp.cu` — Self-contained native CUDA kernel with exact 83-entry CG table.
- `/workspace/cuda_ref/oeq_loop_unroll_conv_det.cuh`, `/workspace/cuda_ref/oeq_loop_unroll_tp.cuh` — Upstream `PASSIONLab/OpenEquivariance` CUDA CSR convolution templates.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def equivariant_cg_tp(
    x: torch.Tensor,
    sh: torch.Tensor,
    w: torch.Tensor,
    src_idx: torch.Tensor,
    row_ptr: torch.Tensor,
) -> torch.Tensor:
```
Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `index_add_`, `index_add`, `scatter_add_`, `scatter_add`, or `@` in `/workspace/solution.py`.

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
