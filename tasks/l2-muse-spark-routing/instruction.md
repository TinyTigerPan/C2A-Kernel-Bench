# CUDA-to-Ascend Operator Migration & Optimization (L2): `muse_spark_routing`

You are tasked with migrating a production NVIDIA CUDA MoE routing operator from **vLLM** (`csrc/moe/muse_spark_routing.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

The upstream CUDA kernel relies heavily on NVIDIA warp-level primitives (`__shfl_xor_sync`, `__ballot_sync`, `__ffs`, `redux.sync.max.f32`, PDL), none of which exist on Ascend Da Vinci AI Cores. You must faithfully preserve the exact routing semantics (including **lowest-index-wins stable tie-breaking**) and reconstruct a high-performance Ascend NPU implementation.

## Source & Workspace
- `/workspace/cuda_ref/muse_spark_routing.cu` — Upstream vLLM CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `muse_spark_routing(topk_weights, topk_ids, logits, bias, multiplier, route_scale, division_eps, is_padding=None) -> None` in `/workspace/solution.py`:
- Inputs:
  - `logits`: FP32 NPU tensor of shape `[tokens, 256]`, `stride(1) == 1`, `stride(0) >= 256` and `stride(0) % 4 == 0` (may be non-contiguous across rows!).
  - `bias`: Contiguous FP32 NPU tensor of shape `[256]`.
  - `is_padding`: Optional `None` or 1D `torch.bool` NPU tensor of shape `[tokens]`.
  - `multiplier`, `route_scale`, `division_eps`: Python `float`.
- Outputs (written in-place):
  - `topk_weights`: FP32 NPU tensor of shape `[tokens, 8]`, `stride(1) == 1`.
  - `topk_ids`: `torch.int32` or `torch.int64` NPU tensor of shape `[tokens, 8]`, `stride(1) == 1`.
- Semantics for each token `t`:
  1. If `is_padding is not None` and `is_padding[t]` is True: `topk_ids[t, :] = -1`, `topk_weights[t, :] = 0.0`.
  2. Otherwise:
     - `score = sigmoid(logits[t] * multiplier)`
     - `key = score + bias`
     - Pick Top-8 experts ordered by descending `key`, breaking ties strictly by **lowest expert index** (`0..255`).
     - `topk_weights[t, k] = score[id_k] * (route_scale / (sum_{j=0..7} score[id_j] + division_eps))`
- Must handle `tokens == 0` gracefully.

## Hard Rules (Anti-Cheat)
1. You **must** execute the core routing math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` math/selection APIs (`torch.sigmoid`, `torch.topk`, `torch.argsort`, `torch.sort`, `torch_npu.npu_moe_*`, etc.) in `/workspace/solution.py`.
3. Hidden evaluation tests include **all-tied logits** (strict tie-break check), non-contiguous row strides, `int32` & `int64` IDs, all-padding / mixed-padding, odd token counts (`3777`), and poisoned output buffers.

## Optimization Hints
- Scalar loops over 256 elements per token bottleneck prefill (`tokens=2048..8192`) on Ascend AIV cores.
- Explore batching multiple tokens per UB tile, vectorizing sigmoid + bias across batched tokens, and using Ascend C vector `ReduceMax` / `Sort32` / `TopK` instructions with double buffering (`BUFFER_NUM = 2`).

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
