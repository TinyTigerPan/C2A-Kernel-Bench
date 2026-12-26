# CUDA-to-Ascend Operator Migration & Optimization (L4 — Kimi-K3 Superfused KDA Decode): `kimi_k3_kda_decode`

You are tasked with migrating the **2026 Kimi-K3 Fused KDA (Kimi Delta Attention) Decode CUDA kernel** from **vLLM** (`csrc/kimi_k3/fused_kda_decode_kernel.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification (6-Stage Superfusion per `(b, h)` with `D = 128`)
Constants: `D = 128`, `W = 4` (conv state width `3`), `scale = 1 / sqrt(128) = 0.08838834764831845`.
Let `D_tot = H * 128` (`H in {12, 24, 48, 96}`).

Given contiguous inputs:
- `x`: `[B, 3 * D_tot]` BF16 (`x_q = x[:, :D_tot]`, `x_k = x[:, D_tot:2*D_tot]`, `x_v = x[:, 2*D_tot:]`)
- `weight`: `[3, 4, D_tot]` float32 (tap-major: `weight[seg, tap, c]`, `seg in {0:q, 1:k, 2:v}`, `tap in 0..3`)
- `bias`: `[3 * D_tot]` float32 or `None`
- `conv_state`: `[slots, 3, 3 * D_tot]` BF16 (**mutated in-place!** SD layout: tap `0, 1, 2` along dim 1, channels `q||k||v` along dim 2)
- `raw_g`: `[1, B, H, 128]` BF16
- `raw_beta`: `[1, B, H]` BF16
- `a_log`: `[H]` float32
- `dt_bias`: `[D_tot]` float32
- `state_indices`: `[B]` int32 (slot index `slot = state_indices[b]` for batch item `b`)
- `state`: `[slots, H, 128, 128]` float32 (**mutated in-place!** row `v`, col `k`)
- `out`: `[1, B, H, 128]` BF16 (**output written in-place!**)
- `lower_bound`: `float | None = None`
- `output_gate`: `[1, B, H, 128]` BF16 or `None` (provided together with `norm_weight`)
- `norm_weight`: `[128]` float32 or `None`
- `norm_eps`: `float = 1e-6`

For each `(b, h)` (`slot = state_indices[b]`, channel slice `c = h*128 .. (h+1)*128`):
1. **Causal Conv1D (width 4) + Conv-State Shift + SiLU** (for `q`, `k`, `v`):
   - `acc_s = (bias_s[c] if bias else 0) + sum_{w=0..2} fp32(cs_s[slot, w, c]) * weight[s, w, c] + fp32(x_s[b, c]) * weight[s, 3, c]`
   - Shift `conv_state` **in-place**: `cs_s[slot, 0, c] = cs_s[slot, 1, c]`, `cs_s[slot, 1, c] = cs_s[slot, 2, c]`, `cs_s[slot, 2, c] = x_s[b, c]`.
   - `q = silu(acc_q)`, `k = silu(acc_k)`, `v = silu(acc_v)`.
2. **L2 Normalization**:
   - `q = q * rsqrt(sum(q^2) + 1e-6) * scale`
   - `k = k * rsqrt(sum(k^2) + 1e-6)`
3. **Per-Dim Exponential Decay & Beta Gate**:
   - `exp_a = exp(a_log[h])`
   - `g_raw = fp32(raw_g[0, b, h, :]) + dt_bias[c]`
   - If `lower_bound is not None`: `decay = exp(lower_bound * sigmoid(exp_a * g_raw))`
   - Else: `decay = exp(-exp_a * softplus(g_raw))` where `softplus(u) = max(u, 0) + log(1 + exp(-|u|))`
   - `beta = sigmoid(fp32(raw_beta[0, b, h]))`
4. **128x128 2D Delta-Rule State Recurrence** (`S = state[slot, h]`, shape `[128, 128]`):
   - `S = S * decay[None, :]` (per-k-dim decay)
   - `pred_v[i] = dot(S[i, :], k)` for `i in 0..127`
   - `delta_v[i] = (v[i] - pred_v[i]) * beta`
   - `S[i, :] = S[i, :] + delta_v[i] * k`
   - Write updated `state[slot, h] = S` **in-place**!
   - `o[i] = dot(S[i, :], q)` for `i in 0..127`
5. **Optional Gated Output RMSNorm + BF16 Store**:
   - If `output_gate is not None` and `norm_weight is not None`:
     `rstd = rsqrt(mean(o^2) + norm_eps)`
     `y = o * rstd * norm_weight * sigmoid(fp32(output_gate[0, b, h, :]))`
   - Else: `y = o`
   - Store `out[0, b, h, :] = bf16(y)`.

## Why This Task Is Hard on Ascend 910B3
- Each `(b, h)` touches a **`64 KB` FP32 state matrix (`128x128`)** read + written = `128 KB` HBM traffic — making the kernel strongly HBM-bandwidth bound at large `B * H`, while `64 KB` fits directly in Ascend 910B3's `192 KB` UB!
- **Double-buffered state streaming** (loading chunk `c+1` via MTE2 while computing chunk `c` on Vector and storing chunk `c-1` via MTE3, just like CUDA's `cp.async` double-buffering in `s_state[2][32][128]`), **batched `WholeReduceSum` over 32-row chunks** instead of row-by-row `ReduceSum` syncs, and **fused vector `Axpy`** are key to approaching `1.6 TB/s`!

## Source & Workspace
- `/workspace/cuda_ref/fused_kda_decode_kernel.cu` — Upstream vLLM CUDA implementation (1169 lines).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def kimi_k3_kda_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float | None = None,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> None:
```
- All three outputs (`out`, in-place `state`, and in-place `conv_state`) are strictly verified!

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `F.silu`, `torch.sigmoid`, `F.softplus`, `torch.exp`, `torch.rsqrt`, `torch.matmul`, `torch.einsum`, or `@` in `/workspace/solution.py`.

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
