# CUDA-to-Ascend Operator Migration & Optimization (L3 — DeepSeek-V3/V4 No-Aux-Loss Grouped Top-K MoE Routing): `moe_grouped_topk_noaux`

Migrate the **DeepSeek-V3/V4 No-Aux-Loss Grouped Top-K MoE Routing kernel** from **vLLM** (`csrc/moe/grouped_topk_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `gating_logits: [M, 256]` (FP32), `e_score_correction_bias: [256]` (FP32), and `routed_scaling_factor: float` (e.g. `2.5`):
1. `scores = sigmoid(gating_logits)` = `1 / (1 + exp(-gating_logits))`
2. `biased = scores + e_score_correction_bias`
3. Partition the `E = 256` experts into `num_groups = 8` contiguous groups of `32` experts (`[0..31], [32..63], ..., [224..255]`).
4. For each group `g in 0..7`, compute `group_score[g]` = sum of the **top-2** values of `biased` within group `g`.
5. Select the top `topk_group = 4` groups with largest `group_score` (breaking ties by **smaller group ID**).
6. Mask all experts outside the 4 selected groups to `-inf`.
7. Select the global top `topk = 8` experts from the masked `biased` scores, sorted descending by `biased` score (breaking ties by **smaller expert ID**).
8. Gather their **unbiased** `scores[m, id]` and renormalize:
   `topk_weights[m, k] = (scores[m, topk_ids[m, k]] / (sum_{j=0..7} scores[m, topk_ids[m, j]] + 1e-20)) * routed_scaling_factor`
9. Return `(topk_weights: [M, 8] float32, topk_ids: [M, 8] int32)`.

## Workspace & Interface
Implement in `/workspace/solution.py`:
```python
def moe_grouped_topk_noaux(
    gating_logits: torch.Tensor,            # [M, 256] float32
    e_score_correction_bias: torch.Tensor,  # [256] float32
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:     # ([M, 8] float32, [M, 8] int32)
```
- `/workspace/cuda_ref/` contains authentic vLLM `grouped_topk_kernels.cu` and `h100_baseline.json`.
- Run `bash build.sh` to compile your Ascend C extension (`c2a_ext*.so` + `libc2a_kernels.so`) and `python3 dev_bench.py` to test public shapes.

## Hard Rules (Anti-Cheat)
1. Core computation (sigmoid, bias addition, group top-2 scoring, top-4 group masking, global top-8 selection, and unbiased renormalization) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.sigmoid`, `torch.topk`, `torch.sort`, `torch.argsort`, `torch.softmax`, `torch.scatter`, `torch.gather`, or `torch.matmul` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L3)**: **45 minutes** (`2700s` hard timeout; soft finish target at **43.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
