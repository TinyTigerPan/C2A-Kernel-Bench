# CUDA-to-Ascend Operator Migration & Optimization (L4 — MiniMax-M3 Fused Q/K/Indexer Gemma-RMSNorm + Partial NeoX RoPE + Paged KV Insert): `minimax_m3_qknorm_rope_kv`

Migrate the **MiniMax-M3 Horizontally-Fused Sparse Attention Pre-Processing** kernel (`vllm-project/vllm`, `csrc/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def minimax_m3_qknorm_rope_kv(
    qkv: torch.Tensor,           # [M, (n_q + 2*n_kv + n_iq + 1) * 128] bfloat16
    q_norm_w: torch.Tensor,      # [128] bfloat16
    k_norm_w: torch.Tensor,      # [128] bfloat16
    iq_norm_w: torch.Tensor,     # [128] bfloat16
    ik_norm_w: torch.Tensor,     # [128] bfloat16
    cos_sin_cache: torch.Tensor, # [max_pos, rotary_dim] bfloat16 ([cos | sin])
    positions: torch.Tensor,     # [M] int64
    slot_mapping: torch.Tensor,  # [M] int64 (-1 skips cache inserts)
    q_out: torch.Tensor,         # [M, n_q, 128] bfloat16 (output)
    index_q_out: torch.Tensor,   # [M, n_iq, 128] bfloat16 (output)
    k_cache: torch.Tensor,       # [num_blocks, n_kv, block_size, 128] bfloat16 (HND, in-place)
    v_cache: torch.Tensor,       # [num_blocks, n_kv, block_size, 128] bfloat16 (HND, in-place)
    index_k_cache: torch.Tensor, # [num_blocks, block_size, 128] bfloat16 (in-place)
    n_q: int,
    n_kv: int,
    n_iq: int,
    rotary_dim: int,             # 64 or 96 (< head_dim = 128)
    eps: float = 1e-6,
) -> None:
```

Each packed token row `qkv[t]` holds `[ Q (n_q) | K (n_kv) | V (n_kv) | index_Q (n_iq) | index_K (1) ]`, each head of dimension `128`:
1. **Gemma-style RMSNorm** over all 128 dims (for Q, K, index_Q, index_K with independent weights):
   - `y = x * rsqrt(mean(x^2) + eps) * (1.0 + weight)`
2. **Partial NeoX RoPE** on leading `rotary_dim` dims (`half = rotary_dim // 2`), passing trailing `[rotary_dim : 128]` through unchanged:
   - `out[0:half]       = y[0:half] * cos - y[half:2*half] * sin`
   - `out[half:2*half]  = y[half:2*half] * cos + y[0:half] * sin`
   - `out[rotary_dim:]  = y[rotary_dim:]`
3. **5-Branch Horizontal Outputs**:
   - `q_out[t, h]` = normAndRope(Q[t, h], `q_norm_w`)
   - `index_q_out[t, h]` = normAndRope(index_Q[t, h], `iq_norm_w`)
   - If `slot = slot_mapping[t] >= 0` (`blk = slot // block_size`, `off = slot % block_size`):
     - `k_cache[blk, h, off]` = normAndRope(K[t, h], `k_norm_w`)
     - `v_cache[blk, h, off]` = V[t, h] (direct copy, no norm/RoPE)
     - `index_k_cache[blk, off]` = normAndRope(index_K[t, 0], `ik_norm_w`)

## Hard Rules (Anti-Cheat)
1. Core Gemma-RMSNorm, partial NeoX RoPE, and paged HND KV/index-K scatter insert **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `rms_norm`, `npu_rms_norm`, `rsqrt`, `cat`, `concat`, `npu_rotary_mul`, `scatter`, `index_put`, or `@` in `/workspace/solution.py`.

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
