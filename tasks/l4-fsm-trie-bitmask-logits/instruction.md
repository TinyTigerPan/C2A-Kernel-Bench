# CUDA-to-Ascend Operator Migration & Optimization (L4 — Structured Decoding Bitmask + Fused Softmax & Top-P): `fsm_bitmask_top_p_probs`

You are tasked with migrating and fusing **MLC-AI XGrammar**'s compressed 32-bit vocabulary bitmask logits kernel (`mlc-ai/xgrammar`, `apply_token_bitmask_inplace_cuda.cu`) together with **temperature-scaled online Softmax and exact Nucleus Top-P rejection masking & renormalization** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given `logits: [B, V]` (FP32), compressed grammar FSM bitmask `bitmask: [B, ceil(V/32)]` (int32), `top_p: float` in `(0, 1]`, and `temperature: float > 0`:

For each batch row `b in [0, B)`:
1. **Bitmask + Temperature Scaling**:
   For each token `v in [0, V)`, let `allowed = ((uint32_t)bitmask[b, v >> 5] >> (v & 31)) & 1`.
   Set `x[v] = logits[b, v] / temperature` if `allowed == 1`, else `-inf`.
   If all tokens are forbidden, output all `0.0` for row `b`.
2. **Stabilized Softmax**:
   `m = max_v x[v]`, `e[v] = exp(x[v] - m)` (`0` for forbidden), `Z = sum_v e[v]`, `p[v] = e[v] / Z`.
3. **Exact Nucleus Top-P Rejection & Renormalization**:
   Let `p_sorted` be `p` sorted descending, and `k` be the smallest index (`>= 0`) such that `sum_{i=0..k} p_sorted[i] >= top_p` (or `V-1` if none).
   Let `tau = p_sorted[k]`. Keep all allowed tokens with `p[v] >= tau` (and `p[v] > 0`), zero out all other tokens, and renormalize so the surviving probabilities sum to `1.0`.

## Ascend 910B3 Optimization Insights
- On little-endian Ascend 910B3, the packed 32-bit `bitmask` memory layout is **bit-for-bit identical** to the hardware `AscendC::Select` (`VSEL`) predicate bitmask!
- Avoid `O(V log V)` full sorting by finding the exact IEEE-754 probability threshold `tau` via a multi-pass 8-bit MSB radix histogram in UB with `bucket_cnt == 1` early exit and vector tile skipping.

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream XGrammar `upstream_apply_token_bitmask_inplace_cuda.cu`, standalone SM90 CUDA reference `fsm_bitmask_top_p.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Bitmask decoding, softmax, Top-P cutoff selection, and renormalization **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.softmax`, `F.softmax`, `torch.sort`, `torch.argsort`, `torch.topk`, `torch.cumsum`, or `torch.exp` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L4)**: **90 minutes** (`5400s` hard timeout; soft finish target at **87.5 minutes** to leave `150s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
