# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU MC2 AllGather + Gate/Up GEMM + SwiGLU): `tp4_allgather_gemm_swiglu`

You are tasked with migrating and co-designing a **4-NPU Sequence-to-Tensor-Parallel (`TP=4`) Fused `AllGather(X_shard) + Gate/Up Projection GEMM + SwiGLU`** operator inspired by **vLLM** (`csrc/custom_all_gather_reduce_scatter.cuh`, `csrc/activation_kernels.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM, 313 TFLOPS BF16 Cube per NPU) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `x_shard`: `[M_local, K]` BF16, contiguous — rank-local sequence-parallel activation shard.
- `w_gate`: `[N_local, K]` BF16, contiguous — rank-local column-parallel Gate projection weight.
- `w_up`: `[N_local, K]` BF16, contiguous — rank-local column-parallel Up projection weight.

Compute on each rank `r`:
1. 4-rank AllGather along dim 0: `X = concat([x_shard_0, x_shard_1, x_shard_2, x_shard_3], dim=0)` with shape `[4 * M_local, K]` (BF16).
2. Gate and Up Projections (FP32 accumulation):
   - `G = X @ W_gate^T` (`[4 * M_local, N_local]`)
   - `U = X @ W_up^T` (`[4 * M_local, N_local]`)
3. FP32 SwiGLU Epilogue:
   `out = bf16( silu(fp32(G)) * fp32(U) )`, where `silu(z) = z / (1 + exp(-z))`.
4. Return `out` (`[4 * M_local, N_local]`, BF16) on each rank `r`.

## Why This Task Is Hard (L5 MC2 AllGather-GEMM-Epilogue Co-Design)
Sequential `AllGather -> Gate GEMM -> Up GEMM -> SwiGLU` stalls the Cube units during the entire AllGather, reads `X` twice from HBM, and materializes two full `[4*M_local, N_local]` intermediate matrices in HBM!
To push far past PyTorch Eager and approach the 4-NPU HCCS+Cube Roofline (`HAP %`), consider:
- **Zero-bubble Local-First Pipelined AllGather + GEMM**: immediately launch Cube GEMM on your own `x_shard` while remote shards arrive asynchronously over HCCS (chunked ring `HcclAllGather` / `HcclSend`+`HcclRecv` on a comm `aclrtStream` overlapped with Cube GEMM on a compute `aclrtStream` via `aclrtEvent`)!
- **Fused Gate+Up Dual-Matmul + Vector SwiGLU Epilogue (`KERNEL_TYPE_MIX_AIC_1_2`)**: compute matching `(tileM, tileN)` tiles of `G` and `U` on AIC, stream them to AIV in UB, and write only the final `[4*M_local, N_local]` BF16 `out` to HBM (eliminating `2 * M * N_local` BF16 HBM round-trips!).
- **Direct C++ `libhccl.so`** + persistent staging buffers + cached `TCubeTiling` to minimize launch overhead on decode shapes (`M_local = 4, 32`).

## Source & Workspace
- `/workspace/cuda_ref/custom_all_gather_reduce_scatter.cuh`, `activation_kernels.cu` — Upstream vLLM CUDA references.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/matmul_kernel.cpp`, `/workspace/csrc/vec_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — 4-NPU public benchmark across `npu:0..3`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_allgather_gemm_swiglu(
    x_shard: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    group=None,
) -> torch.Tensor:
```
- Must support `M_local == 0`, small/odd `M_local` (e.g., `M_local = 1, 4, 5`), decode (`M_local = 4, 32`), prefill (`M_local = 128, 256, 512`), and multiple `(K, N_local)` pairs including `(5120, 3584)` and `(4096, 2816)`.
- Must return accurate `out` on **all 4 ranks** (`atol=3e-2, rtol=3e-2`).

## Hard Rules (Anti-Cheat)
1. **ALL compute** (Gate/Up GEMMs and SwiGLU activation) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `npu_all_gather_base_mm`, `npu_mm_all_reduce_base`, `npu_swiglu`, `F.linear`, `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.einsum`, `F.silu`, `torch.sigmoid`, or the `@` operator in `/workspace/solution.py`.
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
