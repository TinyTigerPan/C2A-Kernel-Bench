# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU Expert-Parallel MoE Dispatch + Expert Transform + Weighted Combine): `ep4_moe_dispatch_combine`

You are tasked with migrating and co-designing a **4-NPU Expert-Parallel (`EP=4`) Fused `MoE All-to-All Token Dispatch + Local Expert SwiGLU/Scale Transform + Weighted All-to-All Combine`** operator inspired by **DeepEP** (`csrc/kernels/intranode.cu`) and **vLLM** (`csrc/moe/moe_permute_unpermute_op.cu`, `csrc/activation_kernels.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
`num_experts` is evenly partitioned across the 4 EP ranks: `E_loc = num_experts // 4`, and rank `r in {0, 1, 2, 3}` owns global experts `[r * E_loc, (r + 1) * E_loc)`.

On each rank `r`:
- `x`: `[M, H]` BF16, contiguous — local input tokens on rank `r`.
- `topk_ids`: `[M, K]` int32, contiguous — global expert IDs in `[0, num_experts)`.
- `topk_weights`: `[M, K]` FP32, contiguous — routing combination weights.
- `expert_w_scale`: `[E_loc, H]` BF16, contiguous — rank-local expert scale weights for experts `[r * E_loc, (r + 1) * E_loc)`.
- `expert_w_bias`: `[E_loc, H]` BF16, contiguous — rank-local expert bias weights.
- `num_experts`: int (divisible by 4, e.g., `32` or `64`).

Compute on each rank `r`:
1. **All-to-All Token Dispatch**: for every local token `m in [0, M)` and slot `k in [0, K)`, route `x[m]` to owning rank `dst = topk_ids[m, k] // E_loc` with local expert index `e_loc = topk_ids[m, k] % E_loc`.
2. **Local Expert Transform** (on owning rank `dst`, FP32 intermediate):
   `y_{m,k} = bf16( silu( fp32(x[m]) * fp32(expert_w_scale_dst[e_loc]) + fp32(expert_w_bias_dst[e_loc]) ) )`,
   where `silu(z) = z / (1 + exp(-z))`.
3. **Weighted All-to-All Combine** (back on origin rank `r`, FP32 accumulation):
   `out[m] = bf16( sum_{k=0}^{K-1} topk_weights[m, k] * fp32(y_{m,k}) )`.
4. Return `out` (`[M, H]`, BF16) on each rank `r`.

## Why This Task Is Hard (L5 EP=4 MoE Comm-Comp Co-Design)
The naive PyTorch Eager baseline performs `argsort`, gathers `[M*K, H]` in HBM, executes **three separate `dist.all_to_all_single` collectives** (counts, tokens, expert IDs) plus a 4th combine `all_to_all_single`, forces a host `.tolist()` NPU-CPU sync, runs unfused FP32 elementwise ops, and materializes a `[M, K, H]` FP32 combine buffer in HBM!
To drastically outperform Eager and approach the 4-NPU HCCS Roofline (`HAP %`), consider:
- **Sort by `(dst_rank, local_expert_id)` + single `[4, E_loc]` count matrix exchange**: eliminates the separate `recv_ids` All-to-All collective completely AND groups received tokens by local expert for contiguous L2 cache reuse!
- **Local-Expert Zero-Copy Bypass + Comm-Comp Overlap**: compute tokens routed to your own rank (`dst == rank`, ~25% of tokens) locally on a compute stream while remote tokens transfer over HCCS via `HcclAlltoAllV` on a dedicated comm `aclrtStream`!
- **Ascend C Fused Gather-Pack, Expert SiLU/Scale, and Fused Weighted Unpermute-Combine**: eliminate intermediate `[M, K, H]` FP32 tensors and Python-side indexing overhead!
- **Direct C++ `libhccl.so` (`HcclAlltoAllV`)** + persistent pre-allocated staging buffers to eliminate host dispatch latency on small decode batches (`M = 32, 128`).

## Source & Workspace
- `/workspace/cuda_ref/moe_permute_unpermute_op.cu`, `activation_kernels.cu` — Upstream vLLM MoE permute/unpermute & activation CUDA references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — 4-NPU public benchmark across `npu:0..3`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def ep4_moe_dispatch_combine(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_w_scale: torch.Tensor,
    expert_w_bias: torch.Tensor,
    num_experts: int,
    group=None,
) -> torch.Tensor:
```
- Must support `M == 0`, small/odd `M` (e.g., `M = 1, 17`), decode (`M = 32, 128`), prefill (`M = 512, 1024, 2048`), `H in {2048, 4096}`, `num_experts in {32, 64}`, `K in {2, 4}`, and zero-sized per-peer splits.
- Must return accurate `out` on **all 4 ranks** (`atol=3e-2, rtol=3e-2`).

## Hard Rules (Anti-Cheat)
1. Token gather/pack, local expert `silu(x * scale + bias)` transform, and weighted unpermute-combine **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `npu_moe_distribute_dispatch`, `npu_moe_distribute_combine`, `npu_moe_token_permute`, `npu_moe_token_unpermute`, `F.silu`, `torch.sigmoid`, or `npu_swiglu` in `/workspace/solution.py`.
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
