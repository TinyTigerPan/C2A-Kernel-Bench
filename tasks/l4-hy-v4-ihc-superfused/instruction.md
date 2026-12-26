# CUDA-to-Ascend Operator Migration & Optimization (L4 — Hunyuan-V4 Implicit Hyper-Connections Super-Fusion): `hy_v4_ihc_superfused`

Migrate the **Hunyuan-V4 Implicit Hyper-Connections (iHC) Boundary** super-fused kernel (`vllm-project/vllm`, `csrc/hy_v4_ihc_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def hy_v4_ihc_superfused(
    residual_in: torch.Tensor,         # [M, 4, H] bfloat16
    x: torch.Tensor | None,            # [M, H] bfloat16 or None
    post_in: torch.Tensor | None,      # [M, 4] float32 or None (present iff x is not None)
    weight: torch.Tensor,              # [8, 4*H] float32
    hc_scale: torch.Tensor,            # [2] float32
    hc_base: torch.Tensor,             # [8] float32
    norm_weight: torch.Tensor,         # [H] bfloat16
    magnitude: float = 2.0,
    hc_eps: float = 0.0,
    rms_eps: float = 1e-6,
    var_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # returns (hidden_out [M, H] bf16, post_out [M, 4] fp32, residual_out [M, 4, H] bf16)
```

Exact math (verbatim from `hy_v4_ihc_kernels.cu`, `kHc = 4`):
1. **Optional Post-Step Residual Update**:
   - If `x is not None`: `residual_out[t, j, h] = bf16(post_in[t, j] * float(x[t, h]) + float(residual_in[t, j, h]))` for `j in 0..3`.
   - Else: `residual_out = residual_in` (no copy needed).
2. **RMS-Conditioned Gate Projection** (using BF16-rounded `R = float(residual_out)`):
   - `rstd[t] = rsqrt(mean_{j,h}(R[t, j, h]^2) + rms_eps)` (mean over `4 * H`)
   - `mixes[t, n] = sum_{k=0..4H-1} R_flat[t, k] * weight[n, k]` for `n in 0..7`
   - For `j in 0..3`:
     - `pre[t, j] = sigmoid(mixes[t, j] * rstd[t] * hc_scale[0] + hc_base[j]) + hc_eps`
     - `post_out[t, j] = magnitude * sigmoid(mixes[t, 4 + j] * rstd[t] * hc_scale[1] + hc_base[4 + j]) + hc_eps`
3. **Gated Stream Reduction + Output RMSNorm**:
   - `y[t, h] = sum_{j=0..3} pre[t, j] * R[t, j, h]` (in FP32)
   - `hidden_out[t, h] = bf16(y[t, h] * rsqrt(mean_h(y[t, h]^2) + var_eps) * float(norm_weight[h]))`

## Hard Rules (Anti-Cheat)
1. Core post-step update, gate projection, sigmoid routing, stream mixing, and RMSNorm **must** execute inside your compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `matmul`, `bmm`, `mm`, `linear`, `einsum`, `sigmoid`, `rms_norm`, `npu_rms_norm`, `rsqrt`, or `@` in `/workspace/solution.py`.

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
