# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU MC2 GEMM + ReduceScatter + Residual + RMSNorm): `tp4_gemm_reducescatter_rms`

You are tasked with migrating and co-designing a **4-NPU Tensor-Parallel + Sequence-Parallel (`TP=4/SP=4`) MC2 Fused `Cube GEMM (X_local @ W_local^T) + ReduceScatter (scatter M into M/4 per rank) + Local Residual Add + RMSNorm`** operator inspired by **vLLM** (`csrc/custom_all_gather_reduce_scatter.cuh`, `csrc/layernorm_kernels.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM, 313 TFLOPS BF16 Cube per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}` (with `M` a multiple of `world_size = 4`, `M_shard = M // 4`):
- `x_local`: `[M, K_local]` BF16, contiguous — rank-local row-parallel activation shard.
- `w_local`: `[N, K_local]` BF16, contiguous — rank-local weight shard.
- `res_shard`: `[M // 4, N]` BF16, contiguous — rank `r`'s sequence-parallel residual shard (`rows [r*M_shard, (r+1)*M_shard)`).
- `gamma`: `[N]` BF16, contiguous — replicated RMSNorm weight.
- `eps`: float (default `1e-6`).

Compute on **every rank `r`**:
1. Local partial GEMM (FP32 accumulation): `P_r = X_local @ W_local^T` (`[M, N]`, BF16).
2. 4-rank ReduceScatter sum along `M`:
   `Y_shard = sum_{src=0..3} P_{src}[r*M_shard : (r+1)*M_shard, :]` (`[M // 4, N]`, BF16).
3. FP32 Local Residual Add:
   `U_fp32 = fp32(Y_shard) + fp32(res_shard)`, `updated_res_shard = bf16(U_fp32)`.
4. FP32 Per-Token RMSNorm:
   `norm_shard[m] = bf16( U_fp32[m] * rsqrt(mean(U_fp32[m]^2) + eps) * fp32(gamma) )`.
5. Return `(norm_shard, updated_res_shard)` (each `[M // 4, N]` BF16) on **every rank**.

## Why This Task Is Hard (L5 MC2 Compute-Communication Co-Design)
Unlike AllReduce, ReduceScatter naturally partitions `M` into `4` rank-owned tiles (or `4 * S` sub-tiles), making **MC2 Cube+HCCS overlap** extraordinarily effective:
- **MC2 Sub-Tile Pipelining**: split each rank's `M/4` shard into sub-tiles and overlap Cube `AscendC::Matmul` of tile `t+1` on the compute stream with `HcclReduceScatter` of tile `t` on a dedicated communication stream synchronized via `aclrtEvent`!
- **Optimized Ascend C Cube GEMM**: L2-cache-friendly tile swizzling, `TCubeTiling` caching, double-buffered Cube execution.
- **Direct C++ `libhccl.so`** (`HcclReduceScatter`) + fused single-pass AIV Add+RMSNorm on only `M/4` rows.

## Source & Workspace
- `/workspace/cuda_ref/custom_all_gather_reduce_scatter.cuh`, `layernorm_kernels.cu` — Upstream vLLM CUDA references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/matmul_kernel.cpp`, `/workspace/csrc/vec_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_gemm_reducescatter_rms(
    x_local: torch.Tensor,
    w_local: torch.Tensor,
    res_shard: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must support `M == 0`, `M == 4` (`M_shard == 1`), `M == 20` (`M_shard == 5`), and all benchmark shapes (`N = 7168, K_local = 2048` and `N = 5120, K_local = 1536`).
- Must use compiled Ascend C kernels (`.so`) under `/workspace` — `F.linear`, `torch.matmul`, `npu_mm_reduce_scatter_base`, `npu_rms_norm`, `rsqrt`, `@`, etc. are banned in `solution.py`.
- Accuracy: `atol=5e-2, rtol=5e-2`.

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
