# CUDA-to-Ascend Operator Migration & Optimization (L2): `topk_nucleus_sampling_filter`

You are tasked with migrating a fused LLM decoding sampling operator inspired by **FlashInfer** (`include/flashinfer/sampling.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

The upstream SM90 CUDA kernel relies on warp-level shuffles (`__shfl_xor_sync`), ballot intrinsics (`__ballot_sync`, `__popc`), shared-memory candidate queues, and `atomicAdd`, none of which exist natively on Ascend Da Vinci AIV cores. You must preserve the exact softmax + top-K + nucleus (top-p) filtering semantics and deliver a fast Ascend C NPU kernel.

## Source & Workspace
- `/workspace/cuda_ref/topk_nucleus_sampling.cu` — Reference SM90 CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `topk_nucleus_sampling_filter(logits: torch.Tensor, top_k: int = 32, top_p: float = 0.9, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]` in `/workspace/solution.py`:
- Inputs:
  - `logits`: Contiguous FP32 NPU tensor of shape `[B, V]`.
  - `top_k`: Python `int` (`1 <= top_k <= min(64, V)`).
  - `top_p`: Python `float` in `(0.0, 1.0]`.
  - `temperature`: Python `float` (`> 0.0`).
- Outputs:
  - `(topk_indices, topk_probs)` where `topk_indices` is `[B, K]` `torch.int32` and `topk_probs` is `[B, K]` `torch.float32` on the same NPU device.
- Exact Math (for each batch row `b`):
  1. Compute exact softmax probabilities: `p = softmax(logits[b] / temperature)`.
  2. Extract the top-`K` largest probabilities (equivalently top-`K` largest scaled logits) in strictly descending order (breaking any ties by lowest vocabulary index first).
  3. Compute inclusive cumulative sum over the sorted top-`K` probabilities: `c_j = sum_{i=0..j} p_i`.
  4. Apply standard HuggingFace/vLLM nucleus (top-p) filtering: keep rank `j` iff `j == 0` OR `c_{j-1} < top_p` (always keeping at least top-1, plus every token whose exclusive cumsum is strictly `< top_p`).
  5. Zero out dropped entries among the top-`K` and renormalize: `p_filt = p_kept / sum(p_kept)`.
- Edge Cases:
  - Must handle `B == 0` gracefully (returning empty `(0, K)` int32 and `(0, K)` fp32 tensors).
  - Must handle small vocabularies (e.g. `B=1, V=64, K=16`), extreme `top_p=0.01` (keeping only top-1), and `top_p=1.0` (keeping all top-K).

## Hard Rules (Anti-Cheat)
1. You **must** execute the core fused softmax + top-K + nucleus filtering math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` selection/reduction/softmax APIs (`softmax`, `log_softmax`, `topk`, `sort`, `argsort`, `cumsum`, `exp`, `max`, `sum`, `where`, etc.) in `/workspace/solution.py`.
3. Hidden evaluation tests cover decoding batches across vocabulary sizes `32000` to `152064`, `K=32` and `K=64`, and edge cases (`B=0`, `top_p=0.01`, `top_p=1.0`).

## Optimization Hints
- Fuse online softmax `(m, d)` and streaming top-K selection in a **single pass** over `logits[b]` in UB tiles (e.g., `4096` floats per tile with double buffering).
- Use `ReduceMax(..., calIndex=true)` to prune entire tiles whenever `tile_max < current_kth_val`, skipping ~98% of tiles after the first chunk.
- For small batch sizes (`B < 40`, e.g., `B=8` or `B=32`), consider splitting vocabulary chunks across multiple AIV cores (split-V reduction) to saturate all 40 AIV cores on Ascend 910B3.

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
