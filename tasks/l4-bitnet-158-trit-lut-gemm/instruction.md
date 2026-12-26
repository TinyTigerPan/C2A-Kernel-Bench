# CUDA-to-Ascend Migration & Optimization (L4 — BitNet b1.58 / T-MAC 5-Trits-per-Byte Base-3 LUT GEMM): `bitnet_158_trit_gemm_forward`

You are tasked with migrating **BitNet b1.58 / T-MAC 1.58-bit Ternary GEMM** with dense base-3 5-trits-per-byte packing (`{-1, 0, +1}^5` encoded into `0..242`) from NVIDIA H100 SM90 CUDA to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given:
- `x`: contiguous BF16 `[M, K]` with `K` divisible by `160` (`K // 5` is a multiple of `32` bytes).
- `w_packed`: contiguous `uint8` `[N, K // 5]`, where each byte `b in [0, 242]` encodes 5 ternary weights `t_0, t_1, t_2, t_3, t_4 in {-1, 0, +1}` via base-3 packing:
  `b = sum_{i=0..4} (t_i + 1) * 3^i`  (so `t_i = ((b // 3^i) % 3) - 1`).
- `w_scale`: contiguous FP32 `[N]` per-channel scale.

Compute contiguous BF16 `out: [M, N]`:
`out[m, n] = bf16(w_scale[n] * sum_{k=0}^{K-1} float(x[m, k]) * float(t[n, k]))`.

## Why This Task Is Non-Standard
- Standard BLAS / `aclnn` libraries have **no support** for base-3 non-power-of-2 sub-byte packing (`5` trits per byte, `3^5 = 243` states).
- On Ascend 910B3, you can exploit **T-MAC table-lookup (LUT) computing directly in Unified Buffer (UB)**:
  - For each 5-activation group `(x_0..x_4)`, precompute all `243` possible ternary sums `sum_{i=0..4} t_i * x_i` in UB (`32` groups -> `243 * 32 * 4B = 30.4 KB` UB).
  - Use Ascend C vectorized `Gather` to look up 32 group sums per channel in a single instruction with **zero floating-point multiplies** in the inner accumulation loop!

## Workspace
- `/workspace/cuda_ref/bitnet_158_trit_gemm.cu` — Standalone H100 SM90 CUDA reference calibrated in `h100_baseline.json`.
- `/workspace/cuda_ref/bitnet_kernels.cu` & `bitnet_kernels.h` — Upstream `microsoft/BitNet` CUDA kernels.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe latencies.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Requirements
- Implement `forward(x: torch.Tensor, w_packed: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor` in `/workspace/solution.py` backed by your compiled Ascend C extension (`bash build.sh`).
- Do NOT use PyTorch `matmul`/`bmm`/`mm`/`linear`/`addmm`/`einsum` or `@` in `solution.py`.
- Accuracy: `atol=0.05, rtol=0.015`, and `rel_L2 <= 0.005` on all edge cases (all 243 byte values, all-zero trits `121`, extreme `+1/-1` trits) and all BitNet-2B/3B decode & prefill shapes.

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
