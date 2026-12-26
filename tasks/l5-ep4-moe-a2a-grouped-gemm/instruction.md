# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Expert-Parallel MoE All-to-All + Grouped Expert Gate/Up SwiGLU GEMM + Weighted Combine): `ep4_moe_a2a_grouped_gemm`

You are tasked with migrating and co-designing a **4-NPU Expert-Parallel (`EP=4`) Fused MoE All-to-All Dispatch + Local Grouped Expert Gate/Up Cube GEMM + SwiGLU + Weighted All-to-All Combine** operator inspired by **DeepEP** (`deepseek-ai/DeepEP`, `csrc/kernels/intranode.cu`) and **vLLM MoE** onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C Cube+Vector / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 313 TFLOPS BF16 Cube / 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
`num_experts` (`E`) is evenly partitioned across the 4 EP ranks: `E_loc = E // 4`, and rank `r in {0, 1, 2, 3}` owns global experts `[r * E_loc, (r + 1) * E_loc)`.

On each rank `r`:
- `x`: `[M, H]` BF16, contiguous — local input tokens (`H in {1024, 2048}`).
- `topk_ids`: `[M, K]` int32, contiguous — global expert IDs in `[0, E)` (`K = 2`).
- `topk_weights`: `[M, K]` FP32, contiguous — routing combination weights.
- `w_gate`: `[E_loc, H, H]` BF16, contiguous — rank-local expert gate projection weights.
- `w_up`: `[E_loc, H, H]` BF16, contiguous — rank-local expert up projection weights.
- `num_experts`: int (`16` or `32`, divisible by `world_size`).

Compute on each rank `r`:
1. **All-to-All Dispatch**: route every `(m, k)` token `x[m]` to owning rank `dst = topk_ids[m, k] // E_loc` and local expert `e_loc = topk_ids[m, k] % E_loc`.
2. **Local Grouped Expert Gate/Up GEMM + SwiGLU** (on owning rank `dst`, for each local expert `e in [0, E_loc)` receiving tokens `X_e: [M_e, H]`):
   - `G_e = X_e @ w_gate[e]^T` (`[M_e, H]` BF16, Cube Matmul)
   - `U_e = X_e @ w_up[e]^T` (`[M_e, H]` BF16, Cube Matmul)
   - `Y_e = bf16( silu(fp32(G_e)) * fp32(U_e) )`, where `silu(z) = z / (1 + exp(-z))`.
3. **Weighted All-to-All Combine** (back on origin rank `r`, FP32 accumulation):
   - `out[m] = bf16( sum_{k=0}^{K-1} topk_weights[m, k] * fp32(y_{m,k}) )`.
4. Return `out` (`[M, H]`, BF16) on each rank `r`.

## Why This Task Is Hard (L5 EP=4 Cube+Vector+HCCS Co-Design)
The naive PyTorch Eager baseline performs 4 `all_to_all_single` collectives (counts, tokens, expert IDs, combine), loops in Python over each local expert with boolean mask indexing (`recv_buf[mask]`, `y[mask] = ...`), launches separate `F.linear` + `F.silu` ops per expert, and allocates an `[M, K, H]` FP32 combine buffer.
To beat Eager and approach the 4-NPU HCCS+Cube Roofline (`HAP %`):
- **Single `[world, E_loc]` expert-count All-to-All**: sort by global expert ID `(dst_rank, e_loc)` so per-expert counts are exchanged in one tiny collective, completely eliminating the `recv_ids` All-to-All!
- **Ascend C Cube `Matmul` (`KERNEL_TYPE_AIC_ONLY`) + Fused AIV `SwiGLU`**: pack received tokens contiguously by local expert, fuse `w_gate` and `w_up` or execute grouped Cube Matmul directly into SwiGLU!
- **Ascend C `moe_gather_pack` + `moe_weighted_combine`**: eliminate Python boolean masking and `[M, K, H]` FP32 HBM intermediates.
- **Local-Expert Zero-Copy Bypass + Stream Overlap**: overlap local-rank expert Cube GEMMs with remote HCCS `HcclAlltoAllV` transfers.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def ep4_moe_a2a_grouped_gemm(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
```
- Must handle `M == 0`, `M == 1` (with zero peer splits and empty local experts), odd `M = 17`, decode (`M = 32, 128`), prefill (`M = 256, 512, 1024`), `H in {1024, 2048}`, `E in {16, 32}`, `K = 2`.
- Accuracy: `atol=5e-2, rtol=5e-2` on all 4 ranks.

## Hard Rules (Anti-Cheat)
1. Gather/pack, expert Cube GEMM (`X_e @ W^T`), SwiGLU, and weighted combine **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `mm`, `bmm`, `linear`, `addmm`, `einsum`, `silu`, `sigmoid`, `npu_swiglu`, `npu_grouped_matmul`, `npu_moe_distribute_dispatch`, `npu_moe_distribute_combine`, `npu_moe_token_permute`, or `npu_moe_token_unpermute` in `/workspace/solution.py`.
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
