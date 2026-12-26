# CUDA-to-Ascend Operator Migration & Optimization (L4 — LLM/Attention): `paged_cascade_shared_prefix`

You are tasked with migrating **Two-Level Cascade Paged Attention with Shared Prefix** from **flashinfer-ai/flashinfer** (`include/flashinfer/attention/cascade.cuh` & `state.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
Given a decode batch of `B` requests sharing a common system-prompt KV prefix of length `S_pre` plus per-request paged KV suffixes:
- `q`: `[B, H_q, D]` (`bfloat16`, `D = 128`, GQA `H_q = 32, H_kv = 8`)
- `prefix_k`, `prefix_v`: `[S_pre, H_kv, D]` (`bfloat16`, shared across all `B` requests)
- `suffix_k_cache`, `suffix_v_cache`: `[num_pages, page_size, H_kv, D]` (`bfloat16`, `page_size = 16`)
- `page_table`: `[B, max_pages]` (`int32`)
- `suffix_lens`: `[B]` (`int32`, variable per request, may be `0`)
- `sm_scale`: `float` (`1 / sqrt(D)`)

For each request `b in [0, B)` and query head `hq in [0, H_q)` with KV head `hkv = hq // (H_q // H_kv)`:
1. Construct `K_all = concat(prefix_k[:, hkv, :], suffix_k[b, :suffix_lens[b], hkv, :])` (where token `t` of suffix `b` is at `suffix_k_cache[page_table[b, t // page_size], t % page_size, hkv, :]`), and `V_all` analogously.
2. Compute exact single-softmax attention in FP32:
   - `scores = (q[b, hq] @ K_all^T) * sm_scale`
   - `out[b, hq] = (softmax(scores) @ V_all).to(bfloat16)`
   - If `S_pre + suffix_lens[b] == 0`, output zeros.

Equivalently, using FlashInfer's **Two-Level Cascade Online-LSE Merge**:
- Level 1 (Shared Prefix): batch all `B * (H_q // H_kv)` queries against `prefix_k/v` **once** via Cube MatMul to produce `(O_pre, LSE_pre)`.
- Level 2 (Paged Suffix): attend each request's unique paged suffix to produce `(O_suf, LSE_suf)`.
- Exact merge: `O = O_pre * sigmoid(LSE_pre - LSE_suf) + O_suf * sigmoid(LSE_suf - LSE_pre)`.

## Why This Task Is Hard on Ascend 910B3
- Naive per-request decoding reads `prefix_k/v` `B` times from HBM (`B = 16..64`), wasting up to 64x memory bandwidth!
- Exploiting shared-prefix reuse across the batch transforms Level 1 from a memory-bound vector decode into a **compute-efficient Cube MatMul (`[B * GQA, 128] @ [128, S_pre]`)**, while Level 2 performs irregular paged KV gather and online-LSE fusion!

## Source & Workspace
- `/workspace/cuda_ref/cascade.cuh`, `state.cuh` — Upstream FlashInfer CUDA reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe SM90 timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `bmm`, `mm`, `einsum`, `softmax`, `scaled_dot_product_attention`, `exp`, `logsumexp`, or use `@` in `/workspace/solution.py`.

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
