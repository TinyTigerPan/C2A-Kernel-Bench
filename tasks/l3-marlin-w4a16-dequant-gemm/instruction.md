# CUDA-to-Ascend Operator Migration & Optimization (L3 — W4A16 Group-128 INT4 Dequant + BF16 GEMM): `marlin_w4a16_dequant_gemm`

You are tasked with migrating the **Marlin W4A16 Group-128 Symmetric INT4 Dequantization + BF16 GEMM** kernel from **vLLM** (`csrc/quantization/marlin/marlin.cu`, `dequant.h`, `marlin_template.h`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical HBM (`1.6 TB/s`) + Cube (`313 TFLOPS BF16`) roofline.

## Mathematical Specification
Given:
- `x: [M, K]` (`bfloat16`, contiguous, `K` multiple of 128)
- `w_q4: [N, K // 2]` (`uint8`, contiguous): two 4-bit unsigned codes (`0..15`) packed per byte:
  - `q[n, 2*j] = w_q4[n, j] & 0xF`
  - `q[n, 2*j + 1] = (w_q4[n, j] >> 4) & 0xF`
  - Symmetric zero-point `8` gives signed INT4 integer `q - 8 in [-8, 7]`.
- `scales: [N, K // 128]` (`bfloat16`, contiguous): per-group scale for every 128 consecutive `K` columns.

Compute:
1. $W_{\text{deq}}[n, k] = \text{bf16}\big((q[n, k] - 8) \cdot \text{fp32}(\text{scales}[n, \lfloor k / 128 \rfloor])\big)$
2. $\text{out}[m, n] = \text{bf16}\left(\sum_{k=0}^{K-1} \text{fp32}(x[m, k]) \cdot \text{fp32}(W_{\text{deq}}[n, k])\right)$

## Why This Task Is Hard on Ascend 910B3
- Ascend 910B3 uses a **decoupled Cube + Vector (20 AIC + 40 AIV) architecture** with no native INT4×BF16 Tensor Core.
- High performance requires **fast Vector SIMD nibble dequantization** (e.g. 256-entry LUT `Gather` + interleaved unpack + group-128 scaling on 40 AIV cores) coupled with **Ascend C Cube `matmul::Matmul` (`KERNEL_TYPE_AIC_ONLY`)** running at up to 313 TFLOPS BF16, or **CV-pipelined tile fusion** to keep dequantized weight tiles hot in L2 cache and minimize HBM round-trips!

## Source & Workspace
- `/workspace/cuda_ref/marlin.cu`, `dequant.h`, `marlin_template.h` — Upstream vLLM Marlin CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation (both INT4 dequantization AND matrix multiplication) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `mm`, `bmm`, `addmm`, `linear`, `einsum`, `npu_weight_quant_batchmatmul`, `npu_quant_matmul`, or `@` in `/workspace/solution.py`.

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
