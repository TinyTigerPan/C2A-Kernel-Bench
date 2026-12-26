# CUDA-to-Ascend Migration & Optimization (L4 — Non-Euclidean Poincaré-Ball Hyperbolic Attention with Einstein Midpoint): `hyperbolic_poincare_attn_forward`

You are tasked with migrating **Poincaré-Ball Hyperbolic Attention with Möbius Distance & Klein-Model Einstein Midpoint Aggregation** (non-Euclidean geometric deep learning for hierarchical trees/graphs/LLMs) from NVIDIA H100 SM90 CUDA to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given contiguous FP32 tensors `q, k, v` of shape `[B, H, N, D]` (`D in {32, 64}`) strictly inside the Poincaré ball `||x|| < 1 / sqrt(c)`, temperature `beta > 0`, and curvature `c > 0`:
1. **Poincaré-Ball Hyperbolic Geodesic Distance**:
   - `sqdist_ij = max(||q_i - k_j||^2, 0)`
   - `denom_ij = max((1 - c * ||q_i||^2) * (1 - c * ||k_j||^2), 1e-6)`
   - `u_ij = max(1 + 2 * c * sqdist_ij / denom_ij, 1 + 1e-6)`
   - `d_H(q_i, k_j) = (1 / sqrt(c)) * ln(u_ij + sqrt(u_ij^2 - 1))`
2. **Hyperbolic Distance Softmax (Fused Online — Zero `[B, H, N, N]` HBM Materialization)**:
   - `alpha_ij = softmax_j(-beta * d_H(q_i, k_j))`
3. **Klein-Model Einstein Midpoint Aggregation**:
   - Map values `v_j` to Klein coordinates: `v_K_j = 2 * v_j / (1 + c * ||v_j||^2)`
   - Lorentz factor: `gamma_j = 1 / sqrt(max(1 - c * ||v_K_j||^2, 1e-6))`
   - Weighted Einstein midpoint in Klein model: `m_K_i = (sum_j alpha_ij * gamma_j * v_K_j) / (sum_j alpha_ij * gamma_j)`
   - Map back to Poincaré ball: `out_i = m_K_i / (1 + sqrt(max(1 - c * ||m_K_i||^2, 1e-6)))`

## Workspace
- `/workspace/cuda_ref/hyperbolic_poincare_attn.cu` — Standalone H100 SM90 CUDA reference calibrated in `h100_baseline.json`.
- `/workspace/cuda_ref/geoopt_poincare_math.py` — Upstream `mil-tokyo/hyperbolic_nn_plusplus` Poincaré manifold math.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe latencies.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Requirements
- Implement `forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: float = 1.0, c: float = 1.0) -> torch.Tensor` in `/workspace/solution.py` backed by your compiled Ascend C extension (`bash build.sh`).
- Do NOT use PyTorch `matmul`/`bmm`/`mm`/`cdist`/`softmax`/`acosh`/`scaled_dot_product_attention`/`einsum` or `@` in `solution.py`.
- Accuracy: `atol=1e-4, rtol=1e-3`, and `rel_L2 <= 5e-4`.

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
