# CUDA-to-Ascend Operator Migration & Optimization (L4 - Molecular Dynamics Iterative Holonomic SHAKE Constraint Solver): `shake_bond_constraints`

Migrate and optimize the **Molecular Dynamics Iterative Holonomic Bond-Length Constraint Solver (SHAKE)** (`openmm/openmm` `applyShakeToPositions` / `CCMA` / `SETTLE`) on batched 4-atom molecules to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given batched 4-atom molecules (`B` molecules, `A = 4` atoms per molecule, $M_{\text{bonds}} \in \{3, 6\}$ holonomic bond-length constraints):
- `pos_old: [B, 4, 3]` (FP32, atom positions $\mathbf{r}^{\text{old}}$ at time $t$)
- `pos_unconstrained: [B, 4, 3]` (FP32, unconstrained trial positions $\tilde{\mathbf{r}}(t + \Delta t)$)
- `inv_mass: [B, 4]` (FP32, inverse atomic masses $m_a^{-1} > 0$)
- `bond_pairs: [M_bonds, 2]` (INT32, constrained atom index pairs $(a_k, b_k) \in [0, 3]^2$)
- `bond_len_sq: [B, M_bonds]` (FP32, target squared bond lengths $d_k^2$)
- `n_iters: int` (exact deterministic number of Gauss-Seidel SHAKE relaxation sweeps)

Initialize $\mathbf{r} = \text{pos\_unconstrained}$ and precompute $\mathbf{r}^{\text{old}}_k = \mathbf{r}^{\text{old}}_{a_k} - \mathbf{r}^{\text{old}}_{b_k}$.
For `iter = 0 .. n_iters - 1`:
  For `k = 0 .. M_bonds - 1` with $(a, b) = \text{bond\_pairs}[k]$:
  1. $\Delta\mathbf{r} = \mathbf{r}_a - \mathbf{r}_b$
  2. $\text{diff} = d_k^2 - \|\Delta\mathbf{r}\|^2$
  3. $\text{dot} = \max(\Delta\mathbf{r} \cdot \mathbf{r}^{\text{old}}_k, 10^{-6})$
  4. $\lambda = \dfrac{\text{diff}}{2 (m_a^{-1} + m_b^{-1}) \, \text{dot}}$
  5. In-place Gauss-Seidel update:
     $$\mathbf{r}_a \leftarrow \mathbf{r}_a + (\lambda m_a^{-1}) \mathbf{r}^{\text{old}}_k, \quad \mathbf{r}_b \leftarrow \mathbf{r}_b - (\lambda m_b^{-1}) \mathbf{r}^{\text{old}}_k$$

Return `pos_constrained: [B, 4, 3]` (FP32).

## Source & Workspace
- `/workspace/cuda_ref/shake_bond_constraints.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/openmm_integrationUtilities.cc`, `/workspace/cuda_ref/openmm_constraints.cc` — Authentic upstream `openmm/openmm` SHAKE/SETTLE/CCMA constraint kernels.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def shake_bond_constraints(
    pos_old: torch.Tensor,
    pos_unconstrained: torch.Tensor,
    inv_mass: torch.Tensor,
    bond_pairs: torch.Tensor,
    bond_len_sq: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
```
Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `linalg`, `solve`, or `@` in `/workspace/solution.py`, and do not implement the SHAKE iteration loop in Python.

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
