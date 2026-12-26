# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU MC2 GEMM + AllReduce + Residual + RMSNorm): `tp4_gemm_allreduce_rms`

You are tasked with migrating and co-designing a **4-NPU Tensor-Parallel (`TP=4`) Fused `Linear (X_local @ W_local^T) + AllReduce + Residual Add + RMSNorm`** operator inspired by **FlashInfer** (`include/flashinfer/comm/trtllm_allreduce_fusion.cuh`) and **vLLM** (`csrc/custom_all_reduce.cuh`, `csrc/layernorm_kernels.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM, 313 TFLOPS BF16 Cube per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `x_local`: `[M, K_local]` BF16, contiguous — rank-local row-parallel activation shard.
- `w_local`: `[N, K_local]` BF16, contiguous — rank-local weight shard (`W_local`).
- `residual`: `[M, N]` BF16, contiguous — replicated residual stream input.
- `gamma`: `[N]` BF16, contiguous — replicated RMSNorm weight.
- `eps`: float (default `1e-6`).

Compute on **every rank**:
1. Local partial GEMM (FP32 accumulation): `P_r = X_local @ W_local^T` (`[M, N]`, BF16).
2. 4-rank AllReduce sum across TP=4: `Y = sum_{r=0..3} P_r` (`[M, N]`, BF16).
3. FP32 Residual Add: `U_fp32 = fp32(Y) + fp32(residual)`, `updated_residual = bf16(U_fp32)`.
4. FP32 Per-Token RMSNorm:
   `norm_out[m] = bf16( U_fp32[m] * rsqrt(mean(U_fp32[m]^2) + eps) * fp32(gamma) )`.
5. Return `(norm_out, updated_residual)` on **every rank**.

## Why This Task Is Hard (L5 MC2 Compute-Communication Co-Design)
Sequential GEMM -> AllReduce -> Residual Add -> RMSNorm leaves HCCS idle during Cube GEMM and Cube/Vector units idle during HCCS communication.
To push far past PyTorch Eager and approach the 4-NPU HCCS+Cube Roofline (`HAP %`), consider:
- **MC2 Tile-Pipelined Overlap**: partition `M` (or `N`) into chunks and overlap Cube `AscendC::Matmul` of tile `t+1` on the compute stream with `HcclAllReduce` of tile `t` on a dedicated communication `aclrtStream` synchronized via `aclrtEvent`!
- **ReduceScatter -> Local Add+RMSNorm (on `M/4` rows per rank!) -> AllGather**: cuts Residual Add + RMSNorm compute and HBM traffic by 4x when `M >= 4` and `M % 4 == 0` (with fallback for small/odd `M`).
- **Optimized Ascend C Cube GEMM**: L2-cache-friendly tile swizzling, `TCubeTiling` caching, double-buffered Cube execution, and single-pass or fused UB Add+RMSNorm.
- **Direct C++ `libhccl.so`** (`HcclAllReduce`, `HcclReduceScatter`, `HcclAllGather`) + pre-allocated persistent NPU buffers to eliminate Python/c10d launch overhead on small decode shapes (`M = 16, 128`).

## Source & Workspace
- `/workspace/cuda_ref/trtllm_allreduce_fusion.cuh`, `custom_all_reduce.cuh`, `layernorm_kernels.cu` — Upstream FlashInfer & vLLM CUDA references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/matmul_kernel.cpp`, `/workspace/csrc/vec_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — 4-NPU public benchmark across `npu:0..3`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_gemm_allreduce_rms(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must support `M == 0`, odd/non-divisible `M` (e.g., `M = 1, 17`), decode (`M = 16, 128`), prefill (`M = 512, 1024, 2048`), and multiple `(N, K_local)` pairs including `(7168, 2048)` and `(5120, 1536)`.
- Must return accurate `(norm_out, updated_residual)` on **all 4 ranks** (`atol=5e-2, rtol=5e-2`).

## Hard Rules (Anti-Cheat)
1. **ALL compute** (GEMM `X_local @ W_local^T`, Residual Add, and RMSNorm) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `npu_mm_all_reduce_base`, `npu_mm_all_reduce_add_rms_norm`, `npu_rms_norm`, `rms_norm`, `layer_norm`, `F.linear`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.einsum`, `torch.rsqrt`, or the `@` operator in `/workspace/solution.py`.
3. Collective communication may use `libhccl.so` in C++ or `torch.distributed` (`hccl`) in Python/C++.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L5)**: **120 minutes** (`7200s` hard timeout; soft finish target at **117.0 minutes** to leave `180s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
