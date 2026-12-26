# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU TP=4 Fused MoE Top-K Weighted Reduction + AllReduce + Residual Add + RMSNorm): `tp4_fused_moe_ar_norm`

You are tasked with migrating and optimizing a **4-NPU Tensor-Parallel (`TP=4`) Fused Local Top-K Expert Output Reduction + AllReduce + Residual Add + RMSNorm** operator inspired by **FlashInfer / TensorRT-LLM** (`flashinfer-ai/flashinfer`, `include/flashinfer/comm/trtllm_moe_allreduce_fusion.cuh`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `expert_partial`: `[M, K, H]` BF16, contiguous — rank-local TP shard of each selected expert's down-projection output (`K in {4, 8}`, `H in {4096, 7168}`).
- `topk_weights`: `[M, K]` FP32, contiguous — routing combination weights.
- `residual`: `[M, H]` BF16, contiguous — residual stream tensor.
- `gamma`: `[H]` BF16, contiguous — RMSNorm weight vector.
- `eps`: float (`1e-6`).

Compute on each rank `r`:
1. **Local Top-K Weighted Reduction** (FP32 accumulation -> BF16):
   `local_sum[m] = bf16( sum_{k=0}^{K-1} topk_weights[m, k] * fp32(expert_partial[m, k]) )`.
2. **4-NPU AllReduce (SUM)** over HCCS:
   `ar_out = AllReduce_SUM(local_sum)` (`[M, H]` BF16).
3. **Fused Residual Add + RMSNorm** (FP32 accumulation):
   `upd[m] = fp32(ar_out[m]) + fp32(residual[m])`,
   `updated_res[m] = bf16(upd[m])`,
   `rstd[m] = rsqrt( mean_h(upd[m, h]^2) + eps )`,
   `norm_out[m, h] = bf16( upd[m, h] * rstd[m] * fp32(gamma[h]) )`.
4. Return `(norm_out, updated_res)` on all 4 ranks.

## Why This Task Is Hard (L5 MoE + TP=4 Comm-Comp Fusion)
Naive PyTorch Eager materializes an `[M, K, H]` FP32 weighted tensor in HBM (e.g., `512 * 8 * 7168 * 4 = 117 MB`!), reduces it, performs `all_reduce`, then runs 6 separate elementwise kernels (`add`, `pow`, `mean`, `rsqrt`, `mul`, `mul`).
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **Ascend C Fused `moe_topk_reduce_kernel`**: stream `[M, K, H]` BF16 tiles into UB and accumulate across `K` directly in FP32 registers without materializing `[M, K, H]` FP32 in HBM.
- **Ascend C Fused `fused_add_rmsnorm_kernel`**: fuse `ar_out + residual`, `updated_res` store, sum-of-squares reduction, `rsqrt` + Newton-Raphson refinement, and `gamma` scale in one kernel.
- **Chunked Ring/ReduceScatter-AllGather Overlap or Direct `libhccl.so`**: pipeline row chunks between `moe_topk_reduce`, `HcclAllReduce`, and `fused_add_rmsnorm` across streams.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_fused_moe_ar_norm(
    expert_partial: torch.Tensor,
    topk_weights: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must handle `M == 0`, `M == 1`, odd `M == 17`, decode (`M = 32, 128`), prefill (`M = 512, 1024`), `K in {4, 8}`, `H in {4096, 7168}`.
- Accuracy: `atol=5e-2, rtol=5e-2` on both outputs across all 4 ranks.

## Hard Rules (Anti-Cheat)
1. Both Top-K weighted reduction and Fused Residual-Add + RMSNorm **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `npu_rms_norm`, `npu_add_rms_norm`, `rms_norm`, `layer_norm`, `rsqrt`, `sqrt`, `pow`, `sum`, `einsum`, `matmul`, or `bmm` in `/workspace/solution.py`.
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
