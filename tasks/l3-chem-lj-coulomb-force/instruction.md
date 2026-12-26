# CUDA-to-Ascend Operator Migration & Optimization (L3 - Molecular Dynamics Nonbonded Force & Energy): `lj_coulomb_force`

Migrate and optimize the **OpenMM Neighbor-List Lennard-Jones 12-6 + Shifted-Force Reaction-Field Electrostatics** kernel (`platforms/cuda/src/kernels/nonbonded.cu`) with orthorhombic Periodic Boundary Conditions (Minimum Image Convention) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `pos: [N, 3]`, `charges: [N]`, `sigma: [N]`, `epsilon: [N]` (all FP32), full neighbor list `nbr_idx: [N, MaxNbr]` (INT32, `-1` padded), orthorhombic periodic box `box: [3]` (FP32), cutoff `rcut`, reaction-field parameters `k_rf`, `c_rf`, and `coulomb_const = 138.935456`:
For each atom `i` and valid neighbor `j = nbr_idx[i, m] >= 0`:
1. Minimum image displacement: `d = pos[i] - pos[j]`, `d -= box * round(d / box)`, `r^2 = ||d||^2`.
2. If `1e-12 < r^2 < rcut^2`:
   - Lorentz-Berthelot combining: `sig_ij = 0.5*(sigma[i] + sigma[j])`, `eps_ij = sqrt(epsilon[i] * epsilon[j])`.
   - LJ 12-6: `sr6 = (sig_ij^2 / r^2)^3`, `sr12 = sr6^2`, `u_lj = 4*eps_ij*(sr12 - sr6)`, `f_lj/r = 24*eps_ij*(2*sr12 - sr6)/r^2`.
   - Reaction-Field Coulomb: `qq = coulomb_const * q_i * q_j`, `u_coul = qq * (1/r + k_rf*r^2 - c_rf)`, `f_coul/r = qq * (1/r^3 - 2*k_rf)`.
   - Accumulate `forces[i] += (f_lj/r + f_coul/r) * d`, `energy[i] += 0.5 * (u_lj + u_coul)`.

## Source & Workspace
- `/workspace/cuda_ref/lj_coulomb_force.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/openmm_nonbonded.cu` — Upstream `openmm/openmm` CUDA nonbonded kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def lj_coulomb_force(
    pos: torch.Tensor,
    charges: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    nbr_idx: torch.Tensor,
    box: torch.Tensor,
    rcut: float = 1.0,
    k_rf: float = 0.483,
    c_rf: float = 1.483,
    coulomb_const: float = 138.935456,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Accuracy: `forces`: `atol=2e-2, rtol=2e-3`; `energy`: `atol=5e-3, rtol=2e-3`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `rsqrt`, `sqrt`, `round`, `cdist`, `pow`, or `where` in `/workspace/solution.py`.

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
