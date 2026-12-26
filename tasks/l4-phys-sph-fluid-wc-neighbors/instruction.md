# CUDA-to-Ascend Operator Migration & Optimization (L4 - SPH 3D Wendland-C2 Fluid Density, Tait EOS & Momentum/Viscosity): `sph_fluid_wendland_c2`

Migrate and optimize **3D Weakly Compressible Smoothed Particle Hydrodynamics (WCSPH)** (`DualSPHysics/DualSPHysics` `JSphGpu_ker.cu`) — combining Wendland-C2 kernel density summation, Tait Equation of State pressure, and pairwise pressure-gradient + Monaghan artificial viscosity momentum acceleration — to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given $N$ fluid particles with `pos: [N, 3]` (FP32), `vel: [N, 3]` (FP32), `mass: [N]` (FP32), padded neighbor list `nbr_idx: [N, MaxNbr]` (INT32, `-1` padded), smoothing length `h > 0`, reference density `rho0`, speed of sound `c0`, Tait exponent `gamma_eos` (`7.0`), and artificial viscosity `alpha_visc` (`0.05`):

Let $\alpha_D = \frac{21}{16\pi h^3}$, $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$, $r = \|\mathbf{r}_{ij}\|$, $q = r / h$:
- **Pass 1 (Wendland-C2 Density + Tait EOS)**:
  $$\rho_i = m_i \alpha_D + \sum_{\substack{j \in \mathcal{N}(i) \\ j \ge 0,\, j \ne i,\, q < 2}} m_j \alpha_D \left(1 - \frac{q}{2}\right)^4 (2q + 1)$$
  $$P_i = \frac{\rho_0 c_0^2}{\gamma_{\text{eos}}} \left[ \max\left(\frac{\rho_i}{\rho_0}, 10^{-6}\right)^{\gamma_{\text{eos}}} - 1 \right]$$
- **Pass 2 (Pressure Gradient + Monaghan Artificial Viscosity Acceleration)**:
  For each valid neighbor $j \ge 0, j \ne i, q < 2$, let $\mathbf{v}_{ij} = \mathbf{v}_i - \mathbf{v}_j$ and $v \cdot r = \mathbf{v}_{ij} \cdot \mathbf{r}_{ij}$:
  $$\Pi_{ij} = \begin{cases} \dfrac{-\alpha_{\text{visc}} c_0 h (v \cdot r)}{(r^2 + 0.01 h^2) \cdot \frac{1}{2}(\rho_i + \rho_j)} & v \cdot r < 0 \\ 0 & v \cdot r \ge 0 \end{cases}$$
  $$\nabla_i W(\mathbf{r}_{ij}, h) = \left[-\frac{5\alpha_D}{h^2}\left(1 - \frac{q}{2}\right)^3\right] \mathbf{r}_{ij}, \qquad \mathbf{a}_i = -\sum_j m_j \left(\frac{P_i}{\rho_i^2} + \frac{P_j}{\rho_j^2} + \Pi_{ij}\right) \nabla_i W(\mathbf{r}_{ij}, h)$$

## Source & Workspace
- `/workspace/cuda_ref/sph_fluid_wendland_c2.cu` — Self-contained native CUDA 2-pass kernel.
- `/workspace/cuda_ref/dualsphysics_JSphGpu_ker.cu` — Authentic upstream `DualSPHysics` CUDA SPH kernel source.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def sph_fluid_wendland_c2(
    pos: torch.Tensor,
    vel: torch.Tensor,
    mass: torch.Tensor,
    nbr_idx: torch.Tensor,
    h: float,
    rho0: float,
    c0: float,
    gamma_eos: float,
    alpha_visc: float,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Returns `(rho: [N], accel: [N, 3])` (FP32). Accuracy: `atol=1e-3, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `sqrt`, `rsqrt`, `exp`, `log`, `pow`, `sum`, `where`, `einsum`, `matmul`, or `@` in `/workspace/solution.py`.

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
