# CUDA-to-Ascend Operator Migration & Optimization (L3 — Cube+Vector Super-Fusion): `qwen4_exp_hc_up_gate_mix`

You are tasked with migrating a **2026 Qwen4Exp HyperConnection super-fused CUDA kernel** from **vLLM** (`csrc/qwen4_exp/hc_up_gate_mix.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as close as possible to the physical hardware roofline.

## Why This Task Is Hard (Cube + Vector Heterogeneous Fusion)
The operator fuses an up-projection GEMM (`lowrank @ w_up^T`) with sigmoid gating and a 4-stream weighted reduction:
- `gate[m, s, c] = sigmoid(sum_{r=0..R-1} lowrank[m, r] * w_up[s*H + c, r])` (kept in FP32!)
- `out[m, c] = bf16((1/4) * sum_{s=0..3} gate[m, s, c] * xn[m, s*H + c])`
with `HC = 4` and `(H, R) in {(2560, 320), (2048, 256)}`.

The unfused PyTorch Eager baseline executes `F.linear` on **Ascend Cube Core (`aclnnMm`)**, writes the huge `[M, 4*H]` FP32 gate tensor to HBM, and reads it back for `sigmoid * xn / 4` and reduction.
- A naive **Vector-only** Ascend C kernel will be severely slower than Eager at large `M` (`512..2048`).
- To significantly beat Eager and approach the 910B3 physical Roofline (`HAP %`), you must fuse **Ascend Cube Core (`AIC`: `AscendC::Matmul` / `Mmad` / `KERNEL_TYPE_MIX_AIC_1_2`)** with **Vector Core (`AIV`)** epilogue so that `[M, 4*H]` is never materialized in HBM!

## Source & Workspace
- `/workspace/cuda_ref/hc_up_gate_mix.cu` — Upstream vLLM SM100 CUDA implementation (631 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml` — Machine-readable operator contract.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ascend C + `pybind11` + `torch_npu` build system (already includes `tiling_api`, `ascendcl`, `platform`, and `tikcfw/lib/matmul_intf.h`).
- `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting speedup vs Eager AND physical Roofline utilization (`HAP %`).
- `c2a-profile -- python3 dev_bench.py --profile` — `msprof` PipeUtilization report (`cube_utilization(%)`, `aic_mac_ratio`, `aiv_vec_ratio`, `mte2/mte3`).

## Functional Specification
Implement `qwen4_exp_hc_up_gate_mix(out: torch.Tensor, lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor) -> None` in `/workspace/solution.py`:
- Writes BF16 result in-place into `out` (`[M, H]`).
- Must support `M == 0`, small decode `M` (`1, 16, 17, 64`), large prefill `M` (`333, 512, 1024, 2048`), both `(H=2560, R=320)` and `(H=2048, R=256)`, and non-contiguous row strides (`stride(0) % 8 == 0`, `stride(1) == 1`) on `lowrank`, `xn`, and `out`.
- Intermediate gate & accumulation must stay in FP32 (do not round gate to BF16 before multiplying `xn`).

## Hard Rules (Anti-Cheat)
1. Core computation (GEMM + sigmoid + mix reduction) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.matmul`, `torch.mm`, `F.linear`, `torch.sigmoid`, `aclnn*`, or `@` in `/workspace/solution.py`.
3. Do **not** stop at a slow Vector-only implementation if `geomean_speedup_vs_eager < 1.5x` or `HAP < 40%`: inspect `c2a-profile`, engage Cube (`AIC`) + Vector (`AIV`) fusion, optimize tiling/double-buffering, and keep iterating!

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
