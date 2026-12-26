# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU FSDP/ZeRO-2 Fused Gradient ReduceScatter + FP32 Master-Weight AdamW + BF16 Param AllGather): `dp4_fused_adamw_reducescatter`

You are tasked with migrating and co-designing a **4-NPU FSDP/ZeRO-2 Fused Gradient ReduceScatter + FP32 Master-Weight Decoupled AdamW Optimizer Step + BF16 Parameter AllGather** operator inspired by **PyTorch FSDP & FusedAdamW** (`pytorch/pytorch`, `FusedAdamWKernel.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}` (with `N_shard = N_total // 4`):
- `grad_full`: `[N_total]` BF16, contiguous — rank-local full gradient before ReduceScatter.
- `param_fp32_shard`: `[N_shard]` FP32, contiguous — FP32 master parameter shard owned by rank `r`.
- `exp_avg_shard`: `[N_shard]` FP32, contiguous — AdamW first moment `m` shard.
- `exp_avg_sq_shard`: `[N_shard]` FP32, contiguous — AdamW second moment `v` shard.
- Hyperparameters: `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, `step` (`>= 1`).

Compute on each rank `r` (out-of-place, do not mutate inputs):
1. **Gradient ReduceScatter (SUM) + Mean Scaling**:
   `grad_shard = ReduceScatter_SUM(grad_full)` (`[N_shard]` BF16),
   `g = fp32(grad_shard) * (1.0 / world_size)`.
2. **Decoupled FP32 AdamW Step on `N_shard`**:
   - `m_new = beta1 * exp_avg_shard + (1 - beta1) * g`
   - `v_new = beta2 * exp_avg_sq_shard + (1 - beta2) * g^2`
   - `step_size = lr / (1 - beta1^step)`, `inv_sqrt_bc2 = 1 / sqrt(1 - beta2^step)`
   - `p_new = param_fp32_shard * (1 - lr * weight_decay) - step_size * (m_new / (sqrt(v_new) * inv_sqrt_bc2 + eps))`
   - `p_bf16_shard = bf16(p_new)`
3. **Updated Parameter AllGather**:
   `param_bf16_full = AllGather(p_bf16_shard)` (`[N_total]` BF16).
4. Return `(param_bf16_full, p_new, m_new, v_new)` on each rank `r`.

## Why This Task Is Hard (L5 FSDP Optimizer Memory-Bandwidth + HCCS Fusion)
Naive PyTorch Eager executes ~12 separate HBM-bound vector kernels (`cast`, `mul`, `mul`, `add`, `mul`, `mul`, `add`, `sqrt`, `mul`, `add`, `div`, `sub`, `cast`) between ReduceScatter and AllGather, multiplying HBM traffic by >4x!
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **Single-Pass Fused Ascend C `adamw_shard_kernel`**: read `grad_shard`, `param_fp32_shard`, `m`, `v` ONCE into UB and write `p_bf16_shard`, `p_new`, `m_new`, `v_new` ONCE back to HBM — hitting near-100% HBM bandwidth!
- **Bucketed ReduceScatter -> AdamW -> AllGather Pipeline**: split `[N_total]` into buckets to overlap HCCS `HcclReduceScatter`, Ascend C `adamw_shard`, and HCCS `HcclAllGather` across concurrent streams!

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def dp4_fused_adamw_reducescatter(
    grad_full: torch.Tensor,
    param_fp32_shard: torch.Tensor,
    exp_avg_shard: torch.Tensor,
    exp_avg_sq_shard: torch.Tensor,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    step: int = 1,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
```
- Must handle `N_total == 0`, small `N_total = 64`, non-tile-multiple `N_total = 4128` (`N_shard = 1032`), and large `1M..16M` tensors.
- Accuracy: `atol=2e-2, rtol=2e-2` for `param_bf16_full`, `atol=5e-4, rtol=5e-4` for all 3 FP32 shard outputs (accounting for 4-rank BF16 ReduceScatter 1-ULP non-associativity) across all 4 ranks.

## Hard Rules (Anti-Cheat)
1. The fused AdamW shard update **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `_fused_adamw_`, `AdamW`, `sqrt`, `rsqrt`, `pow`, or `npu_apply_adam_w` in `/workspace/solution.py`.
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
