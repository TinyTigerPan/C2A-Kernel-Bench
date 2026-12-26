# CUDA-to-Ascend Operator Migration & Optimization (L2 — MoE Token-to-Expert Histogram + Prefix-Sum + Block Alignment): `moe_align_block_size`

You are tasked with migrating the **vLLM MoE `moe_align_block_size` CUDA kernel** (`csrc/moe/moe_align_sum_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical HBM roofline.

## Mathematical & Algorithmic Specification
Given contiguous `int32` input `topk_ids: [M, topk]` (`numel = M * topk`), `num_experts: int` (`1 <= num_experts <= 512`), `block_size: int` (`block_size > 0`), and pre-allocated contiguous `int32` output tensors:
- `sorted_token_ids: [max_num_tokens_padded]`
- `expert_ids: [max_num_m_blocks]` (`max_num_m_blocks = max_num_tokens_padded // block_size`)
- `num_tokens_post_pad: [1]`

Compute **in-place**:
1. **Histogram**: For each expert `e in 0..num_experts-1`, count `counts[e]` = number of flat positions `i in 0..numel-1` where `topk_ids.view(-1)[i] == e`. Entries `< 0` or `>= num_experts` are ignored.
2. **Block-Aligned Exclusive Prefix Sum**:
   - `padded[e] = ceil(counts[e] / block_size) * block_size`
   - `cumsum[0] = 0`, `cumsum[e + 1] = cumsum[e] + padded[e]`
   - `num_tokens_post_pad[0] = cumsum[num_experts]`
3. **Block-to-Expert Mapping (`expert_ids`)**:
   - For each `e in 0..num_experts-1`, for every block `b in [cumsum[e] // block_size, cumsum[e+1] // block_size)`: `expert_ids[b] = e`.
   - For all trailing blocks `b in [cumsum[num_experts] // block_size, max_num_m_blocks)`: `expert_ids[b] = -1`.
4. **Aligned Token Scatter (`sorted_token_ids`)**:
   - Initialize all entries in `0..max_num_tokens_padded-1` to sentinel `numel`.
   - For each valid flat index `i in 0..numel-1` with expert `e = topk_ids.view(-1)[i]`, place `i` into a unique slot in `[cumsum[e], cumsum[e] + counts[e])`. (Any permutation within an expert's valid range is valid, matching CUDA atomic scatter semantics.)
   - Padding slots `[cumsum[e] + counts[e], cumsum[e + 1])` and trailing slots `[cumsum[num_experts], max_num_tokens_padded)` must remain `numel`.

## Why This Task Is Interesting on Ascend 910B3
- Combines **irregular data-dependent histogram**, **block-aligned exclusive prefix-sum**, and **variable-length bucketed scatter** — patterns where PyTorch Eager launches 10+ fragmented kernels (`bincount`, `argsort`, `repeat_interleave`, index scatter) taking >1000 us, while a well-designed Ascend C implementation can parallelize histograms across all 40 AI cores, use vectorized UB filtering/bucketing, and cut latency by >10x!

## Source & Workspace
- `/workspace/cuda_ref/moe_align_sum_kernels.cu` — Upstream vLLM CUDA implementation (1115 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured native H100 PCIe CUDA timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
```
- Must handle `M == 0`, `M == 1`, skewed routing (all tokens to one expert), invalid/negative expert IDs (`-1`, `>= num_experts`), and non-multiples of 40 cores.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.bincount`, `torch.argsort`, `torch.sort`, `torch.cumsum`, `torch.repeat_interleave`, or `torch.scatter` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L2)**: **30 minutes** (`1800s` hard timeout; soft finish target at **28.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
