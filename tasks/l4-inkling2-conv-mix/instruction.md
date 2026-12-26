# CUDA-to-Ascend Operator Migration & Optimization (L4 — Inkling2 Superfused Paged Short Conv1D + Multi-Query AttnRes Mix + RMSNorm): `inkling2_conv_mix`

You are tasked with migrating the **2026 Inkling2 Fused Paged Short Conv1D + Residual + Multi-Query AttnRes Mix + Output RMSNorm CUDA kernel** from **vLLM** (`csrc/inkling2/conv_mix.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification (`D in {2304, 4608}`, `N_stack in 1..8`, `Q in {1, 3}`)
Given contiguous inputs:
- `x`: `[T, D]` BF16 (conv input)
- `cache`: `[num_blocks, num_heads, block_size, head_dim]` BF16 (**mutated in-place**; `block_size` is power of 2; channel `c` maps to `head = min(c // stream_width, num_heads - 1)`, `col = stream_offset + (c % stream_width)`)
- `conv_weight`: `[D, 4]` BF16 (4 taps: `k = 0, 1, 2` oldest-to-newest lag `3, 2, 1`; `k = 3` current token)
- `positions`: `[T]` `int64`, `seq_idx`: `[T]` `int32`, `slots`: `[T]` `int64` (`< 0` = invalid/padded token)
- `block_table`: `[num_reqs, max_blocks]` `int32`, `query_start`: `[T]` `int32`
- `stream_offset: int`, `stream_width: int`, `conv_scale: float` (contract: `stream_width > 0`, `stream_offset >= 0`, `D == num_heads * stream_width`, `stream_offset + stream_width <= head_dim`)
- `residual`: `[T, D]` BF16 or `None`, `addend`: `[T, D]` BF16 or `None`
- `conv_out`: `[T, D]` BF16 (**output written in-place!**)
- `stack`: `[N_stack, T, D]` BF16, `last`: `[T, D]` BF16 or `None`
- `queries`: `[Q, D]` float32 (`Q in {1, 3}`), `norm_weight`: `[Q, D]` BF16 or `None`
- `eps: float = 1e-6`, `norm_eps: float = 1e-6`
- `out`: `[Q, T, D]` BF16 (when `norm_weight is not None`) or float32 (when `norm_weight is None`) (**output written in-place!**)

For each token `t in 0..T-1` (`pos = positions[t]`, `slot = slots[t]`, `qstart = query_start[t]`, `req = seq_idx[t]`, `valid = slot >= 0`):
1. **Paged Cache Update + 4-Tap Short Conv1D**:
   - If `valid`: write `x[t]` into `cache[slot // block_size, :, slot % block_size, stream_offset : stream_offset + stream_width]`.
   - For `k in 0..2` (`lag = 3 - k`):
     - If `valid and pos >= lag`:
       - If `t - lag >= qstart` (in-forward): `tap[k] = fp32(x[t - lag])`
       - Else (paged cache): `src = pos - lag`, `blk = block_table[req, min(src // block_size, max_blocks - 1)]`, `tap[k] = fp32(cache[blk, :, src % block_size, stream_offset : stream_offset + stream_width])`
     - Else: `tap[k] = 0`.
   - `y = sum_{k=0..2} tap[k] * fp32(conv_weight[:, k]) + (fp32(x[t]) * fp32(conv_weight[:, 3]) if (valid and pos >= 0) else 0)`
   - `y = fp32(bf16((y + fp32(x[t])) * conv_scale))` (BF16 round matches upstream `roundBf16`).
2. **Residual Merge + `conv_out` + `last`**:
   - If `addend is not None`:
     - `add_v = (fp32(residual[t]) + fp32(addend[t])) if residual is not None else fp32(addend[t])`
     - `y = fp32(bf16(add_v + y))`
   - Store `conv_out[t] = bf16(y)`.
   - If `last is not None`: `y = fp32(last[t]) + y` (kept in FP32).
3. **Multi-Query RMS-Normalized AttnRes Mix + Optional Output RMSNorm**:
   - Form `K = N_stack + 1` sources: `S_0 = fp32(stack[0, t]), ..., S_{N_stack-1} = fp32(stack[N_stack-1, t]), S_{N_stack} = y`.
   - For `n in 0..K-1`: `inv_rms[n] = rsqrt(mean(S_n^2) + eps)`.
   - For each query `q in 0..Q-1`:
     - `logit[n] = dot(S_n, queries[q]) * inv_rms[n]`
     - `alpha = softmax(logit)` across `n = 0..K-1`
     - **RMS-Normalized Mix**: `mix = sum_{n=0..K-1} (alpha[n] * inv_rms[n]) * S_n`
     - If `norm_weight is not None`: `out[q, t] = bf16(mix * rsqrt(mean(mix^2) + norm_eps) * fp32(norm_weight[q]))`
     - Else: `out[q, t] = mix` (float32).

## Why This Task Is Hard on Ascend 910B3
- Superfuses **paged KV/conv-state scatter + gather**, **4-tap causal conv**, **residual merge**, **up to 9-source x 3-query AttnRes softmax**, and **output RMSNorm** at `D = 4608`!
- A naive 2-pass kernel reads `stack` (`N_stack <= 8` rows of `4608` BF16 = `72 KB`) **twice** from HBM AND re-reads `conv_weight` + `queries` + `norm_weight` on every token!
- On Ascend 910B3 (`192 KB` UB), caching `stack` in BF16 (`<= 72 KB`) for single-read HBM traffic, pre-loading `queries` (`<= 54 KB`) and `conv_weight` (`36 KB`) across tokens, and double-buffering MTE2/Vector/MTE3 unlocks massive gains toward `1.6 TB/s`!

## Source & Workspace
- `/workspace/cuda_ref/conv_mix.cu` — Upstream vLLM SM100 CUDA implementation (1069 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def inkling2_conv_mix(
    x: torch.Tensor,
    cache: torch.Tensor,
    conv_weight: torch.Tensor,
    positions: torch.Tensor,
    seq_idx: torch.Tensor,
    slots: torch.Tensor,
    block_table: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    conv_scale: float,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    conv_out: torch.Tensor,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    norm_eps: float,
    out: torch.Tensor,
) -> None:
```
- All three mutated outputs (`cache`, `conv_out`, and `out`) are strictly verified!

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.softmax`, `F.softmax`, `F.rms_norm`, `torch_npu.npu_rms_norm`, `torch.einsum`, `torch.matmul`, `torch.rsqrt`, or `@` in `/workspace/solution.py`.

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
