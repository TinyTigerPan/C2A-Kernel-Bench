# CUDA-to-Ascend Operator Migration & Optimization (L4 - Computational Biology SE(3) Invariant Point Attention): `se3_ipa`

Migrate and optimize **AlphaFold2 / OpenFold / ESMFold SE(3)-Equivariant Invariant Point Attention (`IPA`, Algorithm 22)** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given per-residue rigid frames `R: [B, N, 3, 3]`, `t: [B, N, 3]`, scalar `q_s, k_s, v_s: [B, H, N, C]`, 3D points `q_p, k_p: [B, H, N, P_qk, 3]`, `v_p: [B, H, N, P_v, 3]`, `pair_bias: [B, H, N, N]`, head weights `gamma: [H]`, and `w_L = sqrt(1/3)` (all FP32):
1. Transform points to global frame: `T_i(p) = R_i p + t_i`.
2. Attention logits (fused online without materializing `[B, H, N, N, P_qk, 3]`!):
   `a_ij = w_L * (q_s · k_s / sqrt(C) + pair_bias_ij - 0.5 * gamma_h * sum_p ||T_i(q_p) - T_j(k_p)||^2)`.
3. Online Softmax `alpha_ij = softmax_j(a_ij)`.
4. Outputs:
   - `out_s = sum_j alpha_ij * v_s_j` (`[B, H, N, C]`)
   - `out_p = T_i^{-1}(sum_j alpha_ij * T_j(v_p_j)) = R_i^T (P_glob - t_i)` (`[B, H, N, P_v, 3]`)
   - `out_p_norm = sqrt(||out_p||^2 + 1e-8)` (`[B, H, N, P_v]`)

## Source & Workspace
- `/workspace/cuda_ref/se3_ipa.cu` — Self-contained Flash-style CUDA IPA reference.
- `/workspace/cuda_ref/openfold_structure_module.py` — Upstream `aqlaboratory/openfold` IPA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def se3_ipa(
    R: torch.Tensor, t: torch.Tensor,
    q_s: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor,
    q_p: torch.Tensor, k_p: torch.Tensor, v_p: torch.Tensor,
    pair_bias: torch.Tensor, gamma: torch.Tensor,
    w_L: float = 0.5773502691896257,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
Accuracy: `atol=1e-3, rtol=1e-3` (FP32).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `softmax`, `scaled_dot_product_attention`, `npu_fusion_attention`, `matmul`, `bmm`, `mm`, `einsum`, `cdist`, `sqrt`, or `@` in `/workspace/solution.py`.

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
