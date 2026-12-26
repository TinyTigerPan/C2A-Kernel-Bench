# CUDA-to-Ascend Operator Migration & Optimization (L1 — LLM Fused Add + RMSNorm + Dynamic Per-Row INT8 Quantization): `fused_add_rmsnorm_int8_quant`

You are tasked with migrating the **vLLM Fused Residual-Add + RMSNorm + Dynamic Per-Row Symmetric Quantization** operator (`csrc/layernorm_quant_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given BF16 inputs `x: [M, H]`, `residual: [M, H]`, `weight: [H]`, and `eps: float = 1e-6`:
1. Residual add in FP32, rounded to BF16:
   `x_res = bf16(fp32(x) + fp32(residual))`  (shape `[M, H]`, `bfloat16`)
2. Per-row RMSNorm in FP32 over the last dimension `H`:
   `rms_inv = rsqrt(mean(fp32(x_res)^2, dim=-1, keepdim=True) + eps)`
   `y = fp32(x_res) * rms_inv * fp32(weight)`
3. Dynamic per-row symmetric INT8 quantization:
   `scale = clamp(amax(|y|, dim=-1), min=1e-6) / 127.0`  (shape `[M]`, `float32`)
   `q = clamp(round(y / scale[:, None]), -127, 127).to(int8)`  (shape `[M, H]`, `int8`)

Return `(q, scale, x_res)`.

## Hardware Bottleneck on Ascend 910B3
- Strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): minimum traffic per row is 2 BF16 reads (`x`, `residual`) + 1 BF16 write (`x_res`) + 1 INT8 write (`q`) + 1 FP32 write (`scale`), plus `weight` read once (`7 * M * H + 2 * H + 4 * M` bytes).
- Key Ascend C optimizations: cache `weight` in Unified Buffer once per AI Core, keep the FP32 row resident in UB (`H <= 5120 -> 20 KB`) to avoid re-reading HBM across RMSNorm and quantization passes, vectorize FP32->INT32->FP16->INT8 rounding, and overlap `MTE2/V/MTE3` via double-buffering across rows.

## Source & Workspace
- `/workspace/cuda_ref/layernorm_quant_kernels.cu` — SM90 CUDA fused reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
- Must handle `M == 0`, non-aligned `M` (e.g., `M = 1, 17`), all-zero rows (no NaN/Inf, `scale = 1e-6 / 127.0`, `q = 0`), and `H` from `128` to `5120` (including non-power-of-2 `1536, 5120`).

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `rms_norm`, `layer_norm`, `npu_rms_norm`, `npu_add_rms_norm`, `npu_dynamic_quant`, `npu_quantize`, `rsqrt`, `mean`, `amax`, `round`, or `clamp` in `/workspace/solution.py`.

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
