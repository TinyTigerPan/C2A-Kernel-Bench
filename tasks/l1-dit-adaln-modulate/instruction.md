# CUDA-to-Ascend Operator Migration & Optimization (L1 — DiT Fused AdaLN-Zero + Gated Residual): `dit_adaln_modulate`

You are tasked with migrating the **Flux / Wan2.1 / SD3.5 Fused Adaptive LayerNorm-Zero + Shift/Scale Modulation + Gated Residual** operator from **SGLang Diffusion** (`python/sglang/kernels/ops/diffusion/modulate/scale_shift_triton.py`) and **DiT** (`facebookresearch/DiT/models.py`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given BF16 inputs `x: [B, S, D]`, `residual: [B, S, D]`, `gate_msa: [B, D]`, `scale: [B, D]`, `shift: [B, D]`, and `eps: float = 1e-6`:
1. Gated residual update in FP32:
   `res_f32[b, s, d] = fp32(residual[b, s, d]) + fp32(gate_msa[b, d]) * fp32(x[b, s, d])`
   `res_out[b, s, d] = bf16(res_f32[b, s, d])`
2. Parameter-free LayerNorm over the last dimension `D` in FP32:
   `mean = (1/D) * sum_d res_f32[b, s, d]`
   `var  = (1/D) * sum_d (res_f32[b, s, d] - mean)^2`
   `x_hat = (res_f32 - mean) * rsqrt(var + eps)`
3. AdaLN-Zero scale/shift modulation in FP32:
   `mod_out[b, s, d] = bf16(x_hat * (1.0 + fp32(scale[b, d])) + fp32(shift[b, d]))`

Return `(mod_out, res_out)`.

## Hardware Bottleneck on Ascend 910B3
- This operator is strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): minimum traffic is 2 BF16 full-tensor reads (`x`, `residual`) + 2 BF16 full-tensor writes (`mod_out`, `res_out`) + tiny per-batch vectors (`gate_msa`, `scale`, `shift`).
- Key Ascend C optimizations: keep `res_f32` row resident in Unified Buffer (`D <= 5120 -> 20 KB`), cache per-batch `gate_msa / scale / shift` vectors in UB across all `S` tokens of the same batch, use single-pass or fused variance calculation, and overlap `MTE2/V/MTE3` via double-buffering across rows.

## Source & Workspace
- `/workspace/cuda_ref/scale_shift_triton.py` & `/workspace/cuda_ref/dit_models.py` — Upstream SGLang Diffusion & DiT references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dit_adaln_modulate(
    x: torch.Tensor,
    residual: torch.Tensor,
    gate_msa: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must handle `B == 0` or `S == 0`, arbitrary `D` divisible by 16 (`64..5120`, including non-power-of-2 `D = 2432, 3072, 5120`).

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `layer_norm`, `rms_norm`, `npu_layer_norm`, `npu_rms_norm`, `mean`, `var`, `std`, or `rsqrt` in `/workspace/solution.py`.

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
