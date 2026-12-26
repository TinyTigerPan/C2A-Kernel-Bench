# CUDA-to-Ascend Operator Migration & Optimization (L1 — LLM Fused SwiGLU + Dynamic Per-Row INT8 Quantization): `swiglu_per_row_int8_quant`

You are tasked with migrating the **vLLM / SGLang Fused SwiGLU + Dynamic Per-Row Symmetric INT8 Quantization** operator (`csrc/activation_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given BF16 input `gate_up: [M, 2*D]` where `gate = gate_up[:, :D]` and `up = gate_up[:, D:]`:
1. SwiGLU activation in FP32:
   `act = (fp32(gate) * sigmoid(fp32(gate))) * fp32(up)`  (shape `[M, D]`, `float32`)
2. Dynamic per-row symmetric INT8 quantization:
   `scale = clamp(amax(|act|, dim=-1), min=1e-6) / 127.0`  (shape `[M]`, `float32`)
   `q = clamp(round(act / scale[:, None]), -127, 127).to(int8)`  (shape `[M, D]`, `int8`)

Return `(q, scale)`.

## Hardware Bottleneck on Ascend 910B3
- Strictly **HBM bandwidth-bound** (`1.6 TB/s` peak): minimum traffic is 1 BF16 read of `gate_up` (`4 * M * D` bytes) + 1 INT8 write of `q` (`M * D` bytes) + 1 FP32 write of `scale` (`4 * M` bytes) = `5 * M * D + 4 * M` bytes.
- Key Ascend C optimizations: keep the full FP32 `act` row resident in Unified Buffer (`D <= 8192 -> 32 KB`) so `gate_up` is read from HBM only once, use vectorized `Exp` / `Div` (or `Reciprocal`) for SiLU, fuse absmax reduction into Pass 1, and overlap `MTE2/V/MTE3` via double-buffering across tiles/rows.

## Source & Workspace
- `/workspace/cuda_ref/activation_kernels.cu` — SM90 CUDA fused reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def swiglu_per_row_int8_quant(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must handle `M == 0`, non-aligned `M` (e.g., `M = 1, 19`), all-zero rows (no NaN/Inf, `scale = 1e-6 / 127.0`, `q = 0`), and `D` from `64` to `8192`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `silu`, `sigmoid`, `npu_swiglu`, `npu_dynamic_quant`, `npu_quantize`, `amax`, `round`, `clamp`, or `exp` in `/workspace/solution.py`.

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
