# CUDA-to-Ascend Operator Migration & Optimization (L4 - Fast Multipole Method Batched Complex Spherical Harmonic M2L Translation): `fmm_m2l_translation`

Migrate and optimize the **Fast Multipole Method (FMM) Batched Complex Spherical Harmonic Multipole-to-Local (M2L) Translation Operator** (`exafmm/exafmm-t`) for $O(N)$ 3D N-Body Gravity / Electrostatics to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given source octree box complex multipole expansions (`P_terms = 16`, padded $p = 4$ spherical harmonic basis):
- `M_re, M_im: [N_src, 16]` (FP32, real and imaginary parts of source multipole coefficients)
- `interact_src: [N_tgt, K_list]` (INT32, well-separated interaction list of source box indices in $0 \dots N_{\text{src}}-1$, padded with `-1`)
- `interact_type: [N_tgt, K_list]` (INT32, relative offset translation operator ID in $0 \dots T_{\text{ops}}-1$)
- `T_re, T_im: [T_ops, 16, 16]` (FP32, precomputed complex M2L translation matrices for each distinct relative octree offset)

For each target box $i \in [0, N_{\text{tgt}})$ and output harmonic $u \in [0, 16)$:
$$L_{\text{re}}[i, u] = \sum_{\substack{k=0 \\ s = \text{src}[i,k] \ge 0}}^{K_{\text{list}}-1} \sum_{v=0}^{15} \Big( T_{\text{re}}[t_k, u, v] M_{\text{re}}[s, v] - T_{\text{im}}[t_k, u, v] M_{\text{im}}[s, v] \Big)$$
$$L_{\text{im}}[i, u] = \sum_{\substack{k=0 \\ s = \text{src}[i,k] \ge 0}}^{K_{\text{list}}-1} \sum_{v=0}^{15} \Big( T_{\text{re}}[t_k, u, v] M_{\text{im}}[s, v] + T_{\text{im}}[t_k, u, v] M_{\text{re}}[s, v] \Big)$$
where $t_k = \text{interact\_type}[i, k]$.

## Source & Workspace
- `/workspace/cuda_ref/fmm_m2l_translation.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/exafmm_laplace.h`, `/workspace/cuda_ref/exafmm_fmm_base.h` — Authentic upstream `exafmm/exafmm-t` M2L kernel sources.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fmm_m2l_translation(
    M_re: torch.Tensor,
    M_im: torch.Tensor,
    interact_src: torch.Tensor,
    interact_type: torch.Tensor,
    T_re: torch.Tensor,
    T_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Returns `(L_re: [N_tgt, 16], L_im: [N_tgt, 16])` (FP32). Accuracy: `atol=1e-4, rtol=1e-4` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `mv`, `tensordot`, `sum`, or `@` in `/workspace/solution.py`.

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
