# CUDA-to-Ascend Operator Migration & Optimization (L3 — Qwen4 Hyper-Connections Down-Projection + SiLU + Split Output Cube+Vector Fusion): `qwen4_hc_down_silu`

You are tasked with migrating the **2026 Qwen4-Exp Hyper-Connections Down-Projection + SiLU + Injection Split CUDA kernel** from **vLLM** (`csrc/qwen4_exp/hc_down_silu.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline (`1.6 TB/s` HBM, `313 TFLOPS` BF16 Cube).

## Mathematical Specification
Given BF16 contiguous inputs:
- `xn`: `[M, HD]` (`HD = HC * H`, where `HC = 4`, `(HD, R) in {(10240, 320), (8192, 256)}`)
- `w_down`: `[N_w, HD]` (`N_w >= R + 4`, we use rows `0 .. R + 3`)

And pre-allocated BF16 contiguous outputs written **in-place**:
- `lowrank`: `[M, R]`
- `inj_out`: `[M, 4]`

Compute in FP32 accumulation:
1. `acc = fp32(xn) @ fp32(w_down[:R + 4, :])^T` (shape `[M, R + 4]`)
2. `lowrank[m, r] = bf16(silu(acc[m, r] / 4.0))` for `r in 0..R-1`, where `silu(u) = u / (1 + exp(-u))`
3. `inj_out[m, j] = bf16(acc[m, R + j])` for `j in 0..3` (no scaling, no SiLU)

## Why This Task Is Hard on Ascend 910B3 (Cube + Vector Fusion)
- `xn @ w_down^T` is a **wide-K, narrow-N GEMM** (`K = 10240, N = 324`):
  - For small decode (`M = 16, 64`), the kernel is **weight-bandwidth bound** (`6.6 MB` of `w_down` read per call); split-K across AI cores is key to saturate `1.6 TB/s` HBM!
  - For prefill (`M = 512, 2048`), the GEMM performs up to `13.6 GFLOPs` and strongly benefits from **Ascend 910B3's Cube Unit (`313 TFLOPS` BF16 via `Matmul` API)** fused with the **Vector Unit epilogue** (`/ 4.0 + SiLU` and split output write to `lowrank` and `inj_out`)!

## Source & Workspace
- `/workspace/cuda_ref/hc_down_silu.cu` — Upstream vLLM SM100 tcgen05 CUDA implementation (936 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def qwen4_hc_down_silu(
    lowrank: torch.Tensor,
    inj_out: torch.Tensor,
    xn: torch.Tensor,
    w_down: torch.Tensor,
) -> None:
```
- Must handle `M == 0`, small decode `M` (`1, 16, 64`), large prefill `M` (`512, 1024, 2048`), and both `(HD=10240, R=320)` and `(HD=8192, R=256)` (as well as `w_down.size(0) >= R + 4`).

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.matmul`, `torch.mm`, `torch.bmm`, `F.linear`, `torch.einsum`, `F.silu`, `torch.silu`, or `@` in `/workspace/solution.py`.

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
