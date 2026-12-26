# CUDA-to-Ascend Operator Migration & Optimization (L3 - Computational Biology Evoformer Pair-Biased Gated Attention): `evoformer_pair_attn`

Migrate and optimize the **AlphaFold3 / OpenFold / Boltz Fused Evoformer Pair-Biased Gated Attention** kernel to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given BF16 `q, k, v, gate: [B, H, N, D]` (`D in {32, 64}`), BF16 `pair_bias: [B, H, N, N]`, FP32 additive `mask: [B, 1, 1, N]`, and `scale = 1/sqrt(D)`:
1. `scores[b, h, i, j] = dot(fp32(q[b,h,i]), fp32(k[b,h,j])) * scale + fp32(pair_bias[b,h,i,j]) + mask[b,0,0,j]`.
2. Online FlashAttention-style softmax (WITHOUT materializing `[B, H, N, N]` probabilities to HBM!): `probs = softmax_j(scores)`.
3. `out[b, h, i, :] = bf16(sigmoid(fp32(gate[b, h, i, :])) * sum_j probs[b, h, i, j] * fp32(v[b, h, j, :]))`.

## Source & Workspace
- `/workspace/cuda_ref/evoformer_pair_attn.cu` — Native Flash-style CUDA kernel reference.
- `/workspace/cuda_ref/openfold_softmax_cuda_kernel.cu` — Upstream `aqlaboratory/openfold` CUDA softmax kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def evoformer_pair_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pair_bias: torch.Tensor,
    mask: torch.Tensor,
    gate: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
```
Accuracy: `atol=2.5e-2, rtol=2.5e-2` (BF16).

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `softmax`, `scaled_dot_product_attention`, `npu_fusion_attention`, `matmul`, `bmm`, `mm`, `einsum`, `sigmoid`, or `@` in `/workspace/solution.py`.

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
