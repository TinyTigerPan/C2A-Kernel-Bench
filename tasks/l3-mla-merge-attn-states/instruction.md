# CUDA-to-Ascend Operator Migration & Optimization (L3 — Multi-Split MLA Attention State Merging): `mla_merge_attn_states`

You are tasked with migrating the **FlashDecoding / MLA Split-KV Attention State Merge** kernel from **vLLM** (`csrc/attention/merge_attn_states.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**, generalized to `K_splits` partial KV partitions (`K_splits in {2, 4, 8, 16}`), and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given partial attention outputs `split_out: [B, K_splits, H, D]` (`bfloat16`, contiguous, $K_{\text{splits}} \le 16$, $D \in \{128, 256, 512\}$) and per-split natural-log sum-exp `split_lse: [B, K_splits, H]` (`float32`, contiguous):
For each batch item $b \in [0, B)$ and head $h \in [0, H)$:
1. Let $l_k = \text{split\_lse}[b, k, h]$. Any non-finite entry (`-inf` or `+inf`, following upstream `merge_attn_states.cu`) denotes an empty split and is treated as $-\infty$.
2. Let $m = \max_{0 \le k < K_{\text{splits}}} l_k$.
3. **All-empty edge case**: if all splits are $-\infty$ ($m = -\infty$), emit:
   - `merged_out[b, h, :] = 0`
   - `merged_lse[b, h] = -inf` (strictly zero NaNs!)
4. Otherwise:
   - $w_k = \exp(l_k - m)$ for finite $l_k$, and $w_k = 0$ for $-\infty$ splits.
   - $Z = \sum_{k=0}^{K_{\text{splits}}-1} w_k$.
   - `merged_lse[b, h] = m + ln(Z)`.
   - `merged_out[b, h, d] = bf16((1 / Z) * sum_{k=0}^{K_splits-1} w_k * fp32(split_out[b, k, h, d]))`.

## Why This Task Is Hard on Ascend 910B3
- DeepSeek MLA decode (`H = 128, D = 512, K_splits = 16`) moves `> 268 MB` of partial states through HBM — achieving high `HAP %` requires coalesced multi-head contiguous MTE2 DMAs (`[H_TILE, D]`), vectorized Ascend C `Exp` / `Ln` LSE reduction (no host `<cmath>`!), fast `Axpy` FP32 accumulation in UB, and skipping HBM loads for zero-weight empty splits!
- Safe IEEE-754 `-inf` handling without triggering `(-inf) - (-inf) = NaN` in Vector `Sub`/`Exp` is mandatory for chunked prefill & prefix-cache miss batches.

## Source & Workspace
- `/workspace/cuda_ref/merge_attn_states.cu` — Upstream vLLM CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe (`native_cuda_sm90`) reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def mla_merge_attn_states(
    split_out: torch.Tensor,
    split_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
```
- Must handle `B == 0`, arbitrary `H`, `K_splits in 1..16`, `D in {128, 256, 512}`, partial `-inf` splits, and all-`-inf` heads.
- Accuracy: `merged_out` within `atol=2e-2, rtol=2e-2`; `merged_lse` within `atol=1e-4, rtol=1e-4` (exact `-inf` match when all splits are `-inf`).

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `logsumexp`, `softmax`, `exp`, `log`, `einsum`, `matmul`, or `@` in `/workspace/solution.py`.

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
