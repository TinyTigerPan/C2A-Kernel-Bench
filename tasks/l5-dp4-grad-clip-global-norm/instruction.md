# CUDA-to-Ascend Operator Migration & Optimization (L5 - 4-NPU FSDP/Megatron-LM Sharded Global Gradient L2-Norm AllReduce + Non-Finite Guard + Fused Gradient Clipping): `dp4_grad_clip_global_norm`

You are tasked with migrating and co-designing a **4-NPU Sharded Global Gradient L2-Norm AllReduce + Non-Finite Guard + Fused Gradient Clipping** operator inspired by **PyTorch FSDP & Megatron-LM** (`pytorch/pytorch`, `torch/nn/utils/clip_grad.py`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`:
- `grad_shard`: `[N_shard]` FP32, contiguous - rank-local flattened parameter gradient shard. May be empty (`N_shard == 0`) on some or all ranks, and may contain `NaN` or `+/-Inf` in overflow edge cases.
- `max_norm`: `float` (`>= 0.0`, default `1.0`) - maximum global L2 norm threshold.
- `eps`: `float` (`>= 0.0`, default `1e-6`) - numerical stability epsilon in the clip-coefficient denominator.
- `group`: optional `torch.distributed.ProcessGroup` (`hccl`).

Compute on each rank `r` (strictly out-of-place; **never** mutate `grad_shard`):
1. **Local Pass 1 (`grad_sqsum_nonfinite`, single HBM read pass over `grad_shard`)**:
   - `local_found_inf`: `int32 [1]`, `1` if any element in `grad_shard` is `NaN` or `+/-Inf`, else `0`.
   - `local_sq_sum`: `float32 [1]`, sum of `x * x` over all finite elements `x` in `grad_shard` (`0.0` if `N_shard == 0`).
2. **Cross-Rank Global Reduction (`world_size = 4`)**:
   - `global_sq_sum = AllReduce_SUM(local_sq_sum)` (`float32 [1]`).
   - `global_found_inf = AllReduce_MAX(local_found_inf)` (`int32 [1]`).
3. **Local Pass 2 (`grad_clip_scale`, single HBM read + write pass, zero host sync)**:
   - If `global_found_inf[0] != 0`:
     - `grad_clipped = zeros_like(grad_shard)` (`[N_shard]` FP32, all exact `0.0`).
     - `global_norm = tensor([+inf], dtype=torch.float32)` (`[1]`).
     - `found_inf = tensor([1], dtype=torch.int32)` (`[1]`).
   - Else (`global_found_inf[0] == 0`):
     - `global_norm = sqrt(global_sq_sum)` (`[1]` FP32).
     - `clip_coef = min(1.0, max_norm / (global_norm + eps))` (`1.0` if `global_norm + eps == 0`).
     - `grad_clipped = grad_shard * clip_coef` (`[N_shard]` FP32, out-of-place!).
     - `found_inf = tensor([0], dtype=torch.int32)` (`[1]`).
4. Return `(grad_clipped, global_norm, found_inf)` as a 3-tuple on each rank `r`.

## Why This Task Is Hard (L5 HBM Bandwidth Fusion + Zero-Sync Guarded Collectives)
Naive PyTorch Eager executes >10 separate HBM-bound kernels (`isfinite`, `~`, `any`, `zeros_like`, `where`, `mul`, `sum`, `mul`, `zeros_like`, `where`) across `grad_shard`, multiplying HBM traffic by >4x compared to the 3-pass roofline (`12 * N_shard` bytes)!
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **Single-Pass Ascend C `grad_sqsum_nonfinite`**: stream `grad_shard` into UB once across all 40 AIV cores, detect non-finite elements via exact IEEE-754 exponent bit masking `(bits & 0x7F800000u) == 0x7F800000u`, zero non-finite lanes before squaring, accumulate across tiles in vector registers, and finalize partials on device with zero host sync.
- **Zero-Sync Ascend C `grad_clip_scale`**: read post-AllReduce `global_sq_sum[1]` and `global_found_inf[1]` directly into UB, compute `Sqrt` and `clip_coef` on device without `.item()` host sync, and stream `grad_shard * clip_coef` (or zero-fill when `found_inf != 0`) at peak HBM bandwidth.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dp4_grad_clip_global_norm(
    grad_shard: torch.Tensor,
    max_norm: float = 1.0,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
```
- Must handle `N_shard == 0` (on all ranks or on a subset of ranks without deadlock), unaligned `N_shard == 17`, no-clip (`global_norm < max_norm`), strong-clip (`global_norm >> max_norm`), all-zero shards, cross-rank `NaN`/`+/-Inf` propagation, and large `256K..16M` per-rank shards (`1M..64M` global params).
- Strictly out-of-place: `grad_shard` must remain bit-exact unchanged and `grad_clipped.data_ptr() != grad_shard.data_ptr()` when `N_shard > 0`.
- Accuracy: `atol=1e-4, rtol=1e-4` for `grad_clipped` and `global_norm` (when finite), exact `+inf` and all-zero `grad_clipped` when `found_inf == 1`, and exact match for `found_inf` across all 4 ranks.

## Hard Rules (Anti-Cheat)
1. Both local compute passes (`grad_sqsum_nonfinite` and `grad_clip_scale`) **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `norm`, `vector_norm`, `matrix_norm`, `linalg`, `sqrt`, `rsqrt`, `isfinite`, `isnan`, `isinf`, `nan_to_num`, `clip_grad_norm_`, `sum`, `nansum`, `pow`, `square`, `dot`, or NPU fused norm shortcuts in any submission `.py` file under `/workspace/`.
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
