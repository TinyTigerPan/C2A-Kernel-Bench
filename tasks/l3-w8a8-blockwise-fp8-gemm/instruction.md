# CUDA-to-Ascend Operator Migration & Optimization (L3 — DeepSeek-Style 1×128 × 128×128 Block-Scaled FP8-E4M3FN GEMM): `w8a8_blockwise_fp8_gemm`

You are tasked with migrating the **DeepSeek-V3 / DeepGEMM Fine-Grained Block-Scaled FP8-E4M3FN GEMM** (`1×128` activation scaling × `128×128` weight block scaling) from **vLLM** (`csrc/quantization/w8a8/fp8/per_token_group_quant.cu`, `common.cu`, `cutlass/scaled_mm_c3x_sm90.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical HBM (`1.6 TB/s`) + Cube (`313 TFLOPS BF16`) roofline.

## Mathematical Specification
Given:
- `a_q: [M, K]` (`uint8`, contiguous, `K` multiple of 128): raw IEEE **FP8-E4M3FN** bit patterns (1 sign bit, 4-bit exponent bias 7, 3-bit mantissa; finite values including subnormals `exp == 0 -> (-1)^s * man * 2^-9` and normals `exp >= 1 -> (-1)^s * (1 + man/8) * 2^(exp - 7)`).
- `b_q: [N, K]` (`uint8`, contiguous, `N` multiple of 128): raw FP8-E4M3FN bit patterns.
- `a_scale: [M, K // 128]` (`float32`, contiguous): `1×128` per-token-group activation scale.
- `b_scale: [N // 128, K // 128]` (`float32`, contiguous): `128×128` blockwise weight scale.

Compute:
$$\text{out}[m, n] = \text{bf16}\left(\sum_{kb=0}^{K/128 - 1} a\_scale[m, kb] \cdot b\_scale[\lfloor n/128 \rfloor, kb] \cdot \left(\sum_{k=128\,kb}^{128\,kb + 127} \text{fp8}(a\_q[m, k]) \cdot \text{fp8}(b\_q[n, k])\right)\right)$$

## Why This Task Is Hard on Ascend 910B3
- Unlike NVIDIA H100 SM90 (which has native FP8 Tensor Cores), **Ascend 910B3 has no native FP8 Cube instruction**.
- High performance requires **exact bit-accurate FP8-E4M3FN decoding** (normals + subnormals via 256-entry Vector LUT `Gather`) fused with `1×128` / `128×128` block scaling on the 40 Vector cores, paired with **Ascend C Cube `matmul::Matmul`** (20 Cube cores, 313 TFLOPS BF16) — or even better, **CV-pipelined block-K / block-N fusion** so scaled BF16 tiles stay resident in L2 cache instead of round-tripping through HBM!

## Source & Workspace
- `/workspace/cuda_ref/per_token_group_quant.cu`, `common.cu`, `scaled_mm_c3x_sm90.cu` — Upstream vLLM FP8 CUDA sources.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation (both FP8-E4M3FN block-scaled decode AND matrix multiplication) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `mm`, `bmm`, `addmm`, `linear`, `einsum`, `_scaled_mm`, `npu_quant_matmul`, or `@` in `/workspace/solution.py`.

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
