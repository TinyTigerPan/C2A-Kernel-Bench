# CUDA-to-Ascend Operator Migration & Optimization (L4 — LLM/Speculative): `speculative_tree_verify_attn`

You are tasked with migrating **Speculative Decoding Arbitrary Tree-Structured Bitmask Attention** from **flashinfer-ai/flashinfer** (`include/flashinfer/attention/mask.cuh` & `variants.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical 910B3 Roofline.

## Mathematical Specification
During tree-based speculative decoding (Medusa / EAGLE / Sequoia), a draft tree of `T_tree` candidate tokens is verified in parallel against a prefix KV cache of length `S_ctx`:
- `q`: `[B, H_q, T_tree, D]` (`bfloat16`, `D = 128`, GQA `H_q = 32, H_kv = 8`)
- `k_ctx`, `v_ctx`: `[B, H_kv, S_ctx, D]` (`bfloat16`, prefix KV cache; every draft token attends to all `S_ctx` prefix tokens)
- `k_tree`, `v_tree`: `[B, H_kv, T_tree, D]` (`bfloat16`, draft tree KV)
- `tree_mask_bits`: `[B, T_tree, ceil(T_tree / 32)]` (`int32`, packed bitmask where bit `j & 31` of word `tree_mask_bits[b, i, j >> 5]` is `1` iff draft token `i` attends to draft token `j`; always includes self bit `i`)
- `sm_scale`: `float` (`1 / sqrt(D)`)

For each `(b, hq, i)` with KV head `hkv = hq // (H_q // H_kv)`:
1. Context logits: `s_ctx[0..S_ctx-1] = (q[b, hq, i] @ k_ctx[b, hkv]^T) * sm_scale` (all unmasked).
2. Tree logits: `s_tree[j] = (q[b, hq, i] @ k_tree[b, hkv, j]) * sm_scale` if bit `j` of row `i` is `1`, else `-inf`.
3. Unified FP32 Softmax over `[s_ctx, s_tree]`.
4. `out[b, hq, i] = (p_ctx @ v_ctx[b, hkv] + p_tree @ v_tree[b, hkv]).to(bfloat16)`.

## Why This Task Is Hard on Ascend 910B3
- Standard eager attention unpacks the bitmask into a dense `[B, 1, T_tree, S_ctx + T_tree]` matrix and concatenates `[k_ctx, k_tree]` & `[v_ctx, v_tree]`, causing redundant HBM copies and memory traffic.
- Optimal 910B3 performance fuses: (1) Cube `MatMul` over `[GQA * T_tree, 128] @ [128, S_ctx]` sharing `k_ctx/v_ctx` across both GQA query heads and all `T_tree` draft tokens, (2) on-the-fly 32-bit packed bitmask decoding in UB during the tree phase, and (3) a single unified online-softmax pass!

## Source & Workspace
- `/workspace/cuda_ref/mask.cuh`, `variants.cuh` — Upstream FlashInfer CUDA reference.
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
