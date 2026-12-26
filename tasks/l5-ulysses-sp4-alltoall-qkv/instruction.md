# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU DeepSpeed-Ulysses SP=4 All-to-All + RoPE): `ulysses_sp4_alltoall_qkv`

You are tasked with migrating and co-designing a **4-NPU DeepSpeed-Ulysses Sequence-Parallel (`SP=4`) Fused Head/Sequence Layout Pack + `AllToAll` + Unpack + Split-Half RoPE** operator inspired by **FlashInfer** (`include/flashinfer/comm/ulysses_all_to_all.cuh`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 196 GB/s per NPU HCCS, 1.6 TB/s HBM) are mounted as logical devices `npu:0`, `npu:1`, `npu:2`, `npu:3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}` (with `world_size = 4`, `H_loc = H_total // 4`, `S_full = 4 * S_local`):
- `x_local`: `[B, S_local, H_total, D]` BF16, contiguous (`H_total = 16/32`, `D = 64/128`, `S_local = 128..1024`).
- `cos`: `[4 * S_local, D // 2]` FP32, contiguous — full-sequence RoPE cosine table.
- `sin`: `[4 * S_local, D // 2]` FP32, contiguous — full-sequence RoPE sine table.

Compute on **every rank `r`**:
1. **Sequence-to-Head All-to-All Redistribution**:
   Rank `r` receives head slice `[r * H_loc, (r + 1) * H_loc)` from every source rank `src in {0, 1, 2, 3}`, concatenated along the sequence dimension (`s_full = src * S_local + s_loc`):
   `U[b, src * S_local + s_loc, h_loc, d] = x_local_{src}[b, s_loc, r * H_loc + h_loc, d]`
2. **Fused Split-Half Rotary Position Embedding (FP32)**:
   For each token position `s in 0..S_full-1`, head `h_loc in 0..H_loc-1`, `d in 0..D/2-1`:
   - `x0 = fp32(U[b, s, h_loc, d])`, `x1 = fp32(U[b, s, h_loc, d + D/2])`
   - `y0 = x0 * cos[s, d] - x1 * sin[s, d]`
   - `y1 = x0 * sin[s, d] + x1 * cos[s, d]`
   - `y_local[b, s, h_loc, d] = bf16(y0)`, `y_local[b, s, h_loc, d + D/2] = bf16(y1)`
3. Return `y_local`: `[B, 4 * S_local, H_total // 4, D]` BF16, contiguous.

## Why This Task Is Hard (L5 Layout + AllToAll + RoPE Fusion)
PyTorch Eager executes two full-tensor out-of-place `permute().contiguous()` transposes around `all_to_all_single`, followed by 6+ separate FP32 RoPE kernels (`float`, slice, `mul`, `sub`, `add`, `cat`, `to(bf16)`), paying massive HBM round-trips and launch overhead.
To approach the 4-NPU HCCS+HBM Roofline (`HAP %`):
- **Fused Ascend C `ulysses_pack_kernel`** for coalesced head-shard packing.
- **Fused Ascend C `ulysses_unpack_rope_kernel`** combining sequence-shard unpack with single-pass FP32 split-half RoPE (reusing `cos[s]`/`sin[s]` in UB across all `H_loc` heads!).
- **Direct C++ `libhccl.so` (`HcclAlltoAll`) + Pre-allocated persistent buffers** or batch/head pipelining to overlap pack/AllToAll/unpack+RoPE.

## Source & Workspace
- `/workspace/cuda_ref/ulysses_all_to_all.cuh` — CUDA reference implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured 2x NVIDIA H100 PCIe NCCL reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/pack_kernel.cpp`, `/workspace/csrc/unpack_rope_kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — 4-NPU public benchmark across `npu:0..3`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def ulysses_sp4_alltoall_qkv(
    x_local: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    group=None,
) -> torch.Tensor:
```
- Must support empty shapes (`B == 0` or `S_local == 0`), `S_local == 1`, non-power-of-2 `S_local` (e.g. `17`), `D = 64` and `D = 128`.
- Must use compiled Ascend C kernels (`.so`) under `/workspace` — `torch.sin`, `torch.cos`, `permute`, `transpose`, `contiguous`, and `npu_rotary_mul` are banned in `solution.py`.
- Accuracy: `atol=2e-2, rtol=2e-2`.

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
