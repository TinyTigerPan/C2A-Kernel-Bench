# CUDA-to-Ascend Operator Migration & Optimization (L4 - Quantum Chemistry DFT 4-Center Electron Repulsion Integrals): `dft_eri_rys_quadrature`

Migrate and optimize **Quantum Chemistry Hartree-Fock / DFT 4-Center Electron Repulsion Integrals `(p_a s_b | p_c s_d)`** (`pyscf/gpu4pyscf`) using the Gaussian Product Theorem, Obara-Saika / Rys-2 recursion, and 6-point Gauss-Legendre Boys quadrature to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given Gaussian shell parameters `sh_centers: [N_sh, 3]` (FP32), `sh_alpha: [N_sh]` (FP32, exponents $> 0$), `sh_coeff: [N_sh]` (FP32, normalization/contraction factors), and shell-quartet indices `quartets: [Q, 4]` (INT32, `(i, j, k, l)` in $0 \dots N_{\text{sh}}-1$):

For each quartet `(i, j, k, l)` with centers $\mathbf{A}, \mathbf{B}, \mathbf{C}, \mathbf{D}$, exponents $\alpha, \beta, \gamma, \delta$, and coefficients $c_i, c_j, c_k, c_l$:
1. Bra pair: $p = \alpha + \beta$, $\mu_{ab} = \alpha\beta/p$, $\mathbf{P} = (\alpha\mathbf{A} + \beta\mathbf{B})/p$, $R_{AB}^2 = \|\mathbf{A}-\mathbf{B}\|^2$.
2. Ket pair: $q = \gamma + \delta$, $\mu_{cd} = \gamma\delta/q$, $\mathbf{Q} = (\gamma\mathbf{C} + \delta\mathbf{D})/q$, $R_{CD}^2 = \|\mathbf{C}-\mathbf{D}\|^2$.
3. Combined quartet: $\rho = pq/(p+q)$, $\mathbf{PQ} = \mathbf{P} - \mathbf{Q}$, $T = \rho \|\mathbf{PQ}\|^2$, and prefactor
   $$\text{pref} = c_i c_j c_k c_l \frac{2 \pi^{5/2}}{pq\sqrt{p+q}} \exp(-\mu_{ab} R_{AB}^2 - \mu_{cd} R_{CD}^2).$$
4. Boys functions $F_m(T)$ ($m = 0, 1, 2$) via exact 6-point Gauss-Legendre quadrature on $[0, 1]$ (nodes $x_g^2$ and weights $w_g$ in `/workspace/cuda_ref/dft_eri_rys_quadrature.cu`):
   $$F_m(T) = \text{pref} \sum_{g=0}^5 w_g \, (x_g^2)^m \, \exp(-T x_g^2).$$
5. Exact Obara-Saika / Rys-2 recursion for `eri_psps[qid, a, c]` ($a, c \in \{0, 1, 2\}$):
   - $\mathbf{PA} = \mathbf{P} - \mathbf{A}$, $\mathbf{QC} = \mathbf{Q} - \mathbf{C}$, $\mathbf{WP} = -\frac{q}{p+q}\mathbf{PQ}$, $\mathbf{WQ} = \frac{p}{p+q}\mathbf{PQ}$
   - $(p_a s|ss)^{(0)} = \text{PA}_a F_0 + \text{WP}_a F_1$, $(p_a s|ss)^{(1)} = \text{PA}_a F_1 + \text{WP}_a F_2$
   - $(p_a s|p_c s) = \text{QC}_c (p_a s|ss)^{(0)} + \text{WQ}_c (p_a s|ss)^{(1)} + \frac{\delta_{ac}}{2(p+q)} F_1$

## Source & Workspace
- `/workspace/cuda_ref/dft_eri_rys_quadrature.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/gpu4pyscf_g2e_root2.cu`, `/workspace/cuda_ref/gpu4pyscf_gout2e.cuh` — Authentic upstream `pyscf/gpu4pyscf` 2-electron integral CUDA kernels.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dft_eri_rys_quadrature(
    sh_centers: torch.Tensor,
    sh_alpha: torch.Tensor,
    sh_coeff: torch.Tensor,
    quartets: torch.Tensor,
) -> torch.Tensor:
```
Returns `eri_psps: [Q, 3, 3]` (FP32). Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `exp`, `rsqrt`, `sqrt`, `einsum`, `matmul`, `bmm`, `mm`, or `@` in `/workspace/solution.py`.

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
