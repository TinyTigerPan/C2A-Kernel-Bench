# CUDA-to-Ascend Operator Migration & Optimization (L1 — Qwen3 / Gemma3 Fused QK-RMSNorm + Scale): `fused_qk_rmsnorm_scale`

You are tasked with migrating the **Qwen3 / Gemma3 / FlashInfer Fused QK-RMSNorm + Attention Q-Scaling** operator (`qk_norm.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given BF16 inputs `q: [M, Hq, D]`, `k: [M, Hk, D]`, `q_weight: [D]`, `k_weight: [D]`, `scale: float`, and `eps: float = 1e-6`:
1. Per-(token, head) RMSNorm over last dimension `D` in FP32 for Q, fused with `q_weight * scale`:
   `q_rms_inv = rsqrt(mean(fp32(q)^2, dim=-1, keepdim=True) + eps)`
   `q_out = bf16(fp32(q) * q_rms_inv * (fp32(q_weight) * scale))`
2. Per-(token, head) RMSNorm over last dimension `D` in FP32 for K, fused with `k_weight`:
   `k_rms_inv = rsqrt(mean(fp32(k)^2, dim=-1, keepdim=True) + eps)`
   `k_out = bf16(fp32(k) * k_rms_inv * fp32(k_weight))`

Return `(q_out, k_out)`.

## Hardware Bottleneck on Ascend 910B3
- Strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): minimum traffic is BF16 read + BF16 write of both `q` and `k` (`4 * M * (Hq + Hk) * D + 4 * D` bytes).
- Key Ascend C optimizations: fuse both Q and K into a single kernel launch, precompute `q_weight * scale` and `k_weight` in UB once per AI Core, batch multiple heads (e.g., 16-32 heads per tile) in a single MTE2/MTE3 burst so vector instructions operate on wide contiguous tiles, and overlap `MTE2/V/MTE3` via double-buffering.

## Source & Workspace
- `/workspace/cuda_ref/qk_norm.cu` — SM90 CUDA warp-level fused QK-RMSNorm reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fused_qk_rmsnorm_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must handle `M == 0`, non-aligned `M` (e.g., `M = 1, 17`), GQA head ratios (`Hq != Hk`), and head dimensions `D` in `{64, 128, 256}` (up to `512`).

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `rms_norm`, `layer_norm`, `npu_rms_norm`, `npu_layer_norm`, `rsqrt`, `mean`, `norm`, or `normalize` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L1)**: **20 minutes** (`1200s` hard timeout; soft finish target at **18.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
