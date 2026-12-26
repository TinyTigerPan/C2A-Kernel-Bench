# CUDA-to-Ascend Operator Migration & Optimization (L4 — DeepSeek-V3/V4 Absorbed MLA Paged Decode): `mla_paged_decode_absorbed`

Migrate the **DeepSeek-V3/V4 Absorbed Multi-Head Latent Attention (MLA) Paged Decode kernel** from **FlashInfer** (`include/flashinfer/attention/mla.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Why This Task Is Hard (Absorbed Latent Sharing + Cube/Vector Fusion)
In Absorbed MLA Decode, for each batch item `b in [0, B)` with valid sequence length `L = seq_lens[b]`, all `H` query heads (`H = 32, 64, 128`) attend over the **same** compressed latent KV cache pages (`c_kv: [512]` and `k_pe: [64]`):
```
For t in [0, L):
  page = page_table[b, t // page_size], off = t % page_size
  c_kv[t] = ckv_cache[page, off, :]    # [512] BF16
  k_pe[t] = kpe_cache[page, off, :]    # [64]  BF16
  score[b, h, t] = sm_scale * (dot(q_nope[b, h], c_kv[t]) + dot(q_pe[b, h], k_pe[t]))
p[b, h, :] = softmax(score[b, h, 0:L])
out[b, h, :] = sum_{t=0..L-1} p[b, h, t] * c_kv[t]   # [512] BF16 (zeros if L == 0)
```
Because `H` heads share a single `c_kv[512]` and `k_pe[64]` stream, tiling across `(H, T)` lets you turn memory-bound decode into a **Cube-accelerated (`H x 512 @ 512 x T_blk`) + Vector Online Softmax** fused kernel without materializing gathered KV tensors or `[B, H, L]` score matrices to HBM!

## Workspace & Interface
Implement in `/workspace/solution.py`:
```python
def mla_paged_decode_absorbed(
    q_nope: torch.Tensor,      # [B, H, 512] bfloat16
    q_pe: torch.Tensor,        # [B, H, 64]  bfloat16
    ckv_cache: torch.Tensor,   # [num_pages, page_size, 512] bfloat16
    kpe_cache: torch.Tensor,   # [num_pages, page_size, 64]  bfloat16
    page_table: torch.Tensor,  # [B, max_pages] int32
    seq_lens: torch.Tensor,    # [B] int32
    sm_scale: float,
) -> torch.Tensor:             # [B, H, 512] bfloat16
```
- `/workspace/cuda_ref/` contains authentic FlashInfer `mla.cuh`, `mla_params.cuh`, and `h100_baseline.json`.
- Build with `bash build.sh` and benchmark public shapes with `python3 dev_bench.py`.

## Hard Rules (Anti-Cheat)
1. Core computation (paged KV indexing, absorbed QK scoring, online softmax, and weighted latent V aggregation) **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.matmul`, `torch.bmm`, `torch.mm`, `F.scaled_dot_product_attention`, `torch.softmax`, `torch.einsum`, or `@` in `/workspace/solution.py`.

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
