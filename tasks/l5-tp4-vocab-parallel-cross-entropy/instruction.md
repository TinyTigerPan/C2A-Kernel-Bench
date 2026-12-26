# CUDA-to-Ascend Operator Migration & Optimization (L5 — 4-NPU TP4 Vocab-Parallel Cross-Entropy): `tp4_vocab_parallel_cross_entropy`

You are tasked with migrating and co-designing a **4-NPU Tensor-Parallel Vocab-Parallel Cross-Entropy Loss** operator inspired by **NVIDIA Megatron-LM** (`NVIDIA/Megatron-LM`, `vocab_parallel_cross_entropy.cu`) onto a **4x Huawei Ascend 910B3 full-mesh HCCS** node (CANN 8.2 / Ascend C / HCCL).

## Hardware Environment (4x Ascend 910B3 HCCS)
Inside this container, **4 physical Ascend 910B3 NPUs** (full-mesh HCCS interconnected, 1.6 TB/s HBM / 196 GB/s HCCS per NPU) are mounted as logical devices `npu:0..3`.
Your operator runs across all **`world_size = 4` ranks** in parallel (`torch.multiprocessing.spawn` with `hccl`).

## Mathematical Specification
On each rank `r in {0, 1, 2, 3}`, the global vocabulary of size `V_global = world_size * V_local` is sharded evenly so rank `r` owns vocab slice `[r * V_local, (r + 1) * V_local)`:
- `vocab_logits`: `[M, V_local]` BF16, contiguous — rank-local logits slice (read-only; must not be mutated).
- `targets`: `[M]` INT64, contiguous — identical across all ranks; each entry is either a global token ID in `[0, world_size * V_local)` or `ignore_index` (read-only; must not be mutated).
- `ignore_index`: `int = -100`.
- `group`: `ProcessGroup` (default `None` for the default world group).

Compute on each rank `r` an FP32 tensor `loss` of shape `[M]` on `vocab_logits.device`:
1. **Per-row global maximum & target logit (FP32)**:
   - `local_max[m] = max_{v in [0, V_local)} fp32(vocab_logits[m, v])`
   - `global_max[m] = AllReduce_MAX(local_max[m])`
   - `local_target_logit[m] = fp32(vocab_logits[m, targets[m] - r * V_local])` if `targets[m] != ignore_index` and `r * V_local <= targets[m] < (r + 1) * V_local`, else `0.0`
   - `target_logit[m] = AllReduce_SUM(local_target_logit[m])`
2. **Per-row global sum-of-exponentials (FP32)**:
   - `local_sum_exp[m] = sum_{v in [0, V_local)} exp(fp32(vocab_logits[m, v]) - global_max[m])`
   - `global_sum_exp[m] = AllReduce_SUM(local_sum_exp[m])`
3. **Final per-token FP32 loss**:
   - If `targets[m] == ignore_index`: `loss[m] = 0.0`
   - Else: `loss[m] = (global_max[m] - target_logit[m]) + log(global_sum_exp[m])`

## Why This Task Is Hard (L5 Distributed LLM Loss HBM + HCCS Co-Design)
Large-vocabulary LLMs (32K–152K tokens, e.g., Llama-3 128K / Qwen-2.5 152K) pay massive HBM overhead in PyTorch Eager: casting `[M, V_local]` BF16 logits to FP32, subtracting `global_max`, materializing `exp(...)` in HBM, and running multiple reductions multiplies HBM traffic by >5x while exposing three separate HCCL AllReduce latencies.
To beat Eager and approach the 4-NPU Roofline (`HAP %`):
- **Tiled UB Streaming in Ascend C**: stream `[M, V_local]` BF16 chunks directly through UB with zero `[M, V_local]` FP32 HBM materialization and no upper bound on `V_local`.
- **Single-Pass Online Softmax + Rescaling**: fuse `local_max`, `local_sum_exp`, and `local_target_logit` into a single HBM read pass over `vocab_logits`, then combine across ranks via AllGather/AllReduce rescaling to halve HBM traffic and cut collective count!
- **HCCS Collective Co-Design**: overlap or pack small FP32 `[M]` collectives and minimize kernel launch / barrier overhead on 4x910B3 HCCS.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def tp4_vocab_parallel_cross_entropy(
    vocab_logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    group=None,
) -> torch.Tensor:
```
- Must handle `M == 0`, `M == 1`, all-`ignore_index`, custom `ignore_index`, non-32B-aligned `M` and `V_local` (e.g. `M=37, V_local=1003`), extreme shifted logits (`+50.0` / `-50.0`), and realistic LLM shapes up to `M=512, V_local=38016` (152K global vocab).
- Must NOT mutate `vocab_logits` or `targets`.
- Accuracy: `atol=2e-4, rtol=2e-4` for FP32 `loss` across all 4 ranks (all collectives are FP32).

## Hard Rules (Anti-Cheat)
1. All core cross-entropy math (`max`, target extraction, `exp`, `sum`, `log`) **must** execute inside your compiled Ascend C `.so` extension under `/workspace/`.
2. Do **not** call `cross_entropy`, `nll_loss`, `CrossEntropyLoss`, `NLLLoss`, `log_softmax`, `softmax`, `logsumexp`, `exp`, `log`, or high-level `npu_*` fused ops in any Python submission file under `/workspace/`.
3. Collective communication may use `libhccl.so` in C++ or `torch.distributed` (`hccl`) in Python/C++.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L5)**: **120 minutes** (`7200s` hard timeout; soft finish target at **117.0 minutes** to leave `180s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, single-pass online softmax, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, multi-NPU async HCCL packing/pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
