# CUDA-to-Ascend Operator Migration & Optimization (L2): `paged_kv_cache_int8_write`

You are tasked with migrating a production LLM serving paged KV-cache quantization and scatter-write kernel from **vLLM** (`csrc/cache_kernels.cu`: `reshape_and_cache_flash`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it within your allotted time budget.

In vLLM, incoming BF16 Key/Value tensors are dynamically quantized per-head (symmetric per-token-head absmax scaling) and scattered into non-contiguous paged KV-cache blocks indexed by `slot_mapping`, skipping padded/masked tokens where `slot_mapping[t] < 0`.

## Source & Workspace
- `/workspace/cuda_ref/paged_kv_cache_int8_write.cu` — Native SM90 CUDA reference kernel.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter Ascend C & pybind11 files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev shapes).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `paged_kv_cache_int8_write(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]` in `/workspace/solution.py`:
- **Inputs**:
  - `key`: `[T, Hk, D]` `torch.bfloat16` NPU tensor (may be non-contiguous).
  - `value`: `[T, Hk, D]` `torch.bfloat16` NPU tensor (may be non-contiguous).
  - `k_cache`: `[NumBlocks, BlockSize, Hk, D]` `torch.int8` NPU tensor (updated in-place).
  - `v_cache`: `[NumBlocks, BlockSize, Hk, D]` `torch.int8` NPU tensor (updated in-place).
  - `k_scale`: `[NumBlocks, BlockSize, Hk]` `torch.float32` NPU tensor (updated in-place).
  - `v_scale`: `[NumBlocks, BlockSize, Hk]` `torch.float32` NPU tensor (updated in-place).
  - `slot_mapping`: `[T]` `torch.int64` NPU tensor (`slot >= 0` valid destination slot; `slot < 0` skip token without touching cache!).
- **Semantics**:
  For each token `t in [0, T)` with `slot = slot_mapping[t] >= 0`:
  - `blk = slot // BlockSize`, `off = slot % BlockSize`
  - For each head `h in [0, Hk)`:
    - `sc_k = amax(|key[t, h, :]|).clamp(min=1e-6) / 127.0`
    - `q_k = round(key[t, h, :].float() / sc_k).clamp(-127, 127).to(int8)`
    - Write `k_cache[blk, off, h, :] = q_k` and `k_scale[blk, off, h] = sc_k`
    - Repeat identically for `value -> v_cache, v_scale`
  - Return `(k_cache, v_cache, k_scale, v_scale)`.
- **Dimension & Layout Contract**:
  - Supported dimensions satisfy `Hk <= 64`, `Hk * D <= 4096`, and `D % 16 == 0` (host binding must validate `Hk * D <= 4096 && D % 16 == 0` via `TORCH_CHECK` to prevent UB overflow on unsupported dimensions).
  - `k_cache`, `v_cache`, `k_scale`, `v_scale` are contiguous NPU tensors updated in-place, and returned tensors must alias the original cache storage.
  - Non-negative entries in `slot_mapping` are unique and in-range (`0 <= slot < NumBlocks * BlockSize`).
- **Edge Cases**:
  - `T = 0`, `T = 1`, all `slot = -1` masked tokens, mixed `-1` / valid shuffled `slot_mapping`, non-contiguous `key`/`value` views, and all-zero heads (`clamp(min=1e-6)`).
  - Unmapped or `slot < 0` cache slots must remain **bit-exact untouched**.

## Hard Rules (Anti-Cheat)
1. You **must** execute the quantization and paged scatter-write inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` quantize/scatter APIs (`amax`, `abs`, `clamp`, `round`, `index_put`, `scatter`, `npu_quantize`, `npu_dynamic_quant`, `npu_reshape_and_cache`, etc.) in `/workspace/solution.py`.

## Optimization Hints
- **CRITICAL Ascend 910B3 Memory Coherency Rule**: Always load `slot_mapping` into UB via `DataCopyPad` before reading slot indices on the scalar unit — never use direct GM `GetValue()` on `GlobalTensor` if `slot_mapping` was produced on NPU!
- Batch multiple tokens per UB tile and prefetch `slot_mapping` chunks once per core.
- For each token, all `Hk` heads are contiguous in `[Hk, D]` at both source `key[t]` and destination `k_cache[blk, off]`: load `[Hk, D]` BF16 in a single `DataCopy`, quantize all heads in UB, and scatter-store `[Hk, D]` INT8 (`Hk * D` bytes) + `[Hk]` FP32 scales (`Hk * 4` bytes) with minimal MTE3 transactions.
- To preserve exact rounding on Ascend 910B3 (`float -> int8` has no single instruction), round in FP32 via `Cast(i32, f32, CAST_RINT)` before narrowing `i32 -> f32 -> fp16 -> int8`, and overlap MTE2 / Vector / MTE3 with double-buffering (`BUFFER_NUM = 2`).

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
