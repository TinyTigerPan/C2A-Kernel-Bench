# CUDA-to-Ascend Operator Migration & Optimization (L3 - Computational Biology Pairformer Contraction): `triangle_mul_outgoing`

Migrate and optimize the **AlphaFold3 / OpenFold / Boltz Fused Outgoing Triangle Multiplicative Update** kernel (`einsum("bikc,bjkc->bijc")` fused with input sigmoid gating, post-contraction LayerNorm, and output gating) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given BF16 pair projections `a_proj, a_gate, b_proj, b_gate, out_gate: [B, N, N, C]` (`C in {64, 128}`) and FP32 LayerNorm parameters `ln_weight, ln_bias: [C]`:
1. Gated projections: `a = fp32(a_proj) * sigmoid(fp32(a_gate))`, `b = fp32(b_proj) * sigmoid(fp32(b_gate))`.
2. Outgoing triangle contraction: `t[b, i, j, c] = sum_{k=0..N-1} a[b, i, k, c] * b[b, j, k, c]`.
3. Post-contraction LayerNorm over `C`: `t_norm = LayerNorm(t, ln_weight, ln_bias, eps)`.
4. Gated output: `out = bf16(t_norm * sigmoid(fp32(out_gate)))`.

## Why This Task Is Hard on Ascend 910B3
- PyTorch Eager materializes multiple `[B, N, N, C]` intermediates and performs channel-major transposes for the `O(B N^3 C)` contraction.
- Achieving high Roofline utilization (`HAP %`) requires eliminating intermediate HBM writes, maximizing UB reuse of `a[b,i,k,:]` and `b[b,j,k,:]` via 2D `(i, j)` tiling or Cube (AIC) matmul reformulation across channels, and pipelining MTE2/V/MTE3!

## Source & Workspace
- `/workspace/cuda_ref/triangle_mul_outgoing.cu` — Native CUDA kernel reference.
- `/workspace/cuda_ref/openfold_tri_mul.py`, `/workspace/cuda_ref/cueq_tri_mul.py` — Upstream OpenFold & NVIDIA cuEquivariance references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def triangle_mul_outgoing(
    a_proj: torch.Tensor,
    a_gate: torch.Tensor,
    b_proj: torch.Tensor,
    b_gate: torch.Tensor,
    out_gate: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
```
Accuracy: `atol=3.5e-2, rtol=3.5e-2` (BF16).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `sigmoid`, `layer_norm`, `npu_layer_norm`, `linear`, or `@` in `/workspace/solution.py`.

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
