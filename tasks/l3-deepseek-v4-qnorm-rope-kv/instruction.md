# CUDA-to-Ascend Operator Migration & Optimization (L3 — DeepSeek-V4 Fused Q-RMSNorm + GPT-J RoPE + Paged KV-Cache Scatter Insert): `deepseek_v4_qnorm_rope_kv`

You are tasked with migrating the **2026 DeepSeek-V4 MLA Fused Q-Norm + GPT-J RoPE + Paged KV-Cache Insert CUDA kernel** from **vLLM** (`csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`, specifically `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification
Constants (DeepSeek-V4 MLA): `HEAD_DIM = 512`, `NOPE_DIM = 448`, `ROPE_DIM = 64` (RoPE applied to dims `[448, 512)`).

Given contiguous inputs:
- `q`: `[N, H, 512]` BF16 (**mutated in-place!**)
- `kv`: `[N, 512]` BF16 (read-only)
- `k_cache`: `[num_blocks, cache_block_size, 512]` BF16 (**mutated in-place via paged scatter!**)
- `slot_mapping`: `[N_insert]` `int64` (`N_insert <= N` to support DP padding; entries `< 0` are skipped)
- `position_ids`: `[N]` `int64`
- `cos_sin_cache`: `[max_pos, 64]` `float32` (`cos = [pos, :32]`, `sin = [pos, 32:]`)
- `eps: float = 1e-6`, `cache_block_size: int = 64`, `apply_q_norm: bool = True`

For every token `t in 0..N-1`:
1. **Q Branch** (for every head `h in 0..H-1`):
   - `v = fp32(q[t, h, :])` (`[512]`).
   - If `apply_q_norm`: `v = v * rsqrt(mean(v^2) + eps)` (weightless DeepSeek-V4 per-head RMSNorm).
   - Apply **GPT-J interleaved RoPE** on `v[448:512]` using `pos = position_ids[t]`:
     - For `p in 0..31`:
       `e = v[448 + 2*p]`, `o = v[448 + 2*p + 1]`
       `v[448 + 2*p]     = e * cos[p] - o * sin[p]`
       `v[448 + 2*p + 1] = e * sin[p] + o * cos[p]`
   - Store `q[t, h, :] = bf16(v)` **in-place**.
2. **KV Branch** (only for `t < N_insert` and `slot_mapping[t] >= 0`):
   - `u = fp32(kv[t, :])` (`[512]`).
   - Apply **GPT-J interleaved RoPE** on `u[448:512]` using `pos = position_ids[t]` (first 448 dims unchanged).
   - Compute `block_idx = slot_mapping[t] // cache_block_size`, `pos_in_block = slot_mapping[t] % cache_block_size`.
   - Store `k_cache[block_idx, pos_in_block, :] = bf16(u)` **in-place**.

## Optimization Opportunities on Ascend 910B3
- **Token-batching & `cos`/`sin` reuse**: All `H = 128` query heads + KV of the same token `t` share the exact same `position_ids[t]` and `cos`/`sin` vector (`256 B`)! Loading `cos`/`sin` once per token and processing batches of heads (`8` or `16` heads per DMA burst = `8-16 KB`) eliminates redundant index loads and saturates MTE2/MTE3!
- **Vectorized GPT-J RoPE**: Deinterleave even/odd RoPE channels with `GatherMask` / vector masks instead of scalar UB loops, and double-buffer MTE2/Vector/MTE3 pipelines!
- **Skip full-512 copy when `!apply_q_norm`**: When `apply_q_norm == False`, dims `[0, 448)` of `q` are untouched — only dims `[448, 512)` need reading and writing!

## Source & Workspace
- `/workspace/cuda_ref/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu` — Upstream vLLM CUDA implementation (1390 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured native H100 PCIe CUDA timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def deepseek_v4_qnorm_rope_kv(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
    cache_block_size: int = 64,
    apply_q_norm: bool = True,
) -> None:
```
- Must handle `N == 0`, `N == 1`, DP padding (`slot_mapping.size(0) < N`), invalid slots (`slot_mapping[t] == -1`), and both `apply_q_norm=True` and `False`.
- Both `q` AND `k_cache` in-place updates (including untouched slots!) are strictly verified.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `F.rms_norm`, `torch_npu.npu_rms_norm`, `torch_npu.npu_rotary_mul`, `torch.rsqrt`, or `torch.index_put_` in `/workspace/solution.py`.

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
