# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Context-Parallel Online-LSE Merge): `dcp_context_parallel_lse`

You are tasked with migrating and co-designing a **4-NPU Distributed Context-Parallel (`CP=4`) FlashAttention Output & Log-Sum-Exp (LSE) Merge** operator inspired by **FlashInfer** (`include/flashinfer/comm/dcp_lse_reduce.cuh`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `local_out`: `[B, H, S, D]` BF16, contiguous (`D = 128`, `H = 16/32`) — partial FlashAttention output from rank `r`'s KV shard.
- `local_lse`: `[B, H, S]` FP32, contiguous — natural-log log-sum-exp from rank `r` (`-inf` is allowed when a rank's KV chunk is completely masked/empty).

Compute on **every rank**:
1. Let `m = max_{r=0..3} lse_r`.
2. If all ranks have `lse_r == -inf` (`m == -inf`):
   - `merged_lse = -inf`
   - `merged_out = 0`
3. Otherwise (numerically stable online-LSE reduction in FP32):
   - `w_r = exp(lse_r - m)` if `lse_r > -inf` else `0`
   - `sum_w = sum_{r=0..3} w_r`
   - `merged_lse = m + log(sum_w)` (FP32)
   - `merged_out = bf16( sum_{r=0..3} (w_r / sum_w) * fp32(local_out_r) )` (BF16)
4. Return `(merged_out, merged_lse)` on **every rank**.

## Why This Task Is Hard (L5 HCCL + Vector Fusion)
Naive PyTorch Eager performs two separate `all_gather` collectives followed by multiple unfused FP32 elementwise passes (`max`, `exp`, `sum`, `log`, `div`, `mul`, `sum`, `cast`) that thrash HBM bandwidth and launch overhead.
To maximize speedup and physical Roofline (`HAP %`):
- **Packed AllGather or Direct C++ `libhccl.so`** (`HcclAllGather`) with pre-allocated persistent workspace buffers to eliminate repeated HBM allocations and fuse/overlap `(out, lse)` communication.
- **Chunked/Pipelined AllGather + Ascend C LSE Merge**: overlap HCCS communication of batch/head slice `t+1` with AIV `dcp_lse_merge_kernel` on slice `t`.
- **Vectorized Ascend C Row-Batched LSE Merge**: batch `ROW_TILE` rows in UB for single-instruction `Exp`/`Ln`, coalesced 2KB+ `DataCopy` bursts, double buffering, and zero-overhead `-inf` handling.

## Source & Workspace
- `/workspace/cuda_ref/dcp_lse_reduce.cuh` — CUDA reference implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/pack_kernel.cpp`, `/workspace/csrc/unpack_rope_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — 4-NPU public benchmark across `npu:0..3`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dcp_context_parallel_lse(
    local_out: torch.Tensor,
    local_lse: torch.Tensor,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must support empty shapes (`B == 0` or `S == 0`), `S == 1`, partial `-inf` LSE across ranks, and all-`-inf` LSE across all ranks without producing `NaN`.
- Must use compiled Ascend C kernels (`.so`) under `/workspace` — `torch.logsumexp`, `torch.softmax`, `F.softmax`, and `torch.exp` are banned in `solution.py`.
- Accuracy: `merged_out` within `atol=2e-2, rtol=2e-2` (BF16), `merged_lse` within `atol=1e-3, rtol=1e-3` (FP32, exact `-inf` match).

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
