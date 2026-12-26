# CUDA-to-Ascend Operator Migration & Optimization (L4 - MACE High-Body-Order O(3)-Equivariant Symmetric Tensor Contraction): `mace_symmetric_contraction`

Migrate and optimize the **MACE High-Body-Order ($\nu = 3$, 4-body) O(3)-Equivariant Symmetric Tensor Contraction** (`ACEsuit/mace` / `NVIDIA/cuEquivariance`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given per-node atomic basis features `node_feats: [N_nodes, C, 9]` (FP32, real spherical harmonics $l = 0, 1, 2 \Rightarrow 1 + 3 + 5 = 9$ components, $C \in \{64, 128\}$), chemical species indices `node_species: [N_nodes]` (INT32 in $0 \dots S-1$), species-dependent contraction weights:
- `w3: [S, K3, C]` (FP32, body-order $\nu = 3$)
- `w2: [S, K2, C]` (FP32, body-order $\nu = 2$)
- `w1: [S, C]` (FP32, body-order $\nu = 1$)

and sparse generalized Clebsch-Gordan contraction tables (`U_matrix`):
- `cg3_idx: [P3, 3]` (INT32, triples $(m_1, m_2, m_3) \in [0, 8]^3$), `cg3_path: [P3]` (INT32 in $0 \dots K_3-1$), `cg3_val: [P3]` (FP32)
- `cg2_idx: [P2, 2]` (INT32, pairs $(m_1, m_2) \in [0, 8]^2$), `cg2_path: [P2]` (INT32 in $0 \dots K_2-1$), `cg2_val: [P2]` (FP32)

Compute the $l_{\text{out}} = 0$ O(3)-invariant scalar output `out: [N_nodes, C]` (FP32):
```
for n in 0..N_nodes-1, c in 0..C-1:
  sp = node_species[n]
  A[m] = node_feats[n, c, m]   (m = 0..8)
  out[n, c] = w1[sp, c] * A[0]
            + sum_{q=0..P2-1} cg2_val[q] * w2[sp, cg2_path[q], c] * A[cg2_idx[q,0]] * A[cg2_idx[q,1]]
            + sum_{p=0..P3-1} cg3_val[p] * w3[sp, cg3_path[p], c] * A[cg3_idx[p,0]] * A[cg3_idx[p,1]] * A[cg3_idx[p,2]]
```

## Source & Workspace
- `/workspace/cuda_ref/mace_symmetric_contraction.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/mace_symmetric_contraction.py` — Authentic upstream `ACEsuit/mace` symmetric contraction reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def mace_symmetric_contraction(
    node_feats: torch.Tensor,
    node_species: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    cg3_idx: torch.Tensor,
    cg3_path: torch.Tensor,
    cg3_val: torch.Tensor,
    cg2_idx: torch.Tensor,
    cg2_path: torch.Tensor,
    cg2_val: torch.Tensor,
) -> torch.Tensor:
```
Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `tensordot`, `sum`, `prod`, or `@` in `/workspace/solution.py`.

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
