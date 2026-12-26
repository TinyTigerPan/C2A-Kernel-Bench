# Task: Wan2.1 / CogVideoX Cached Causal 3D Convolution + GroupNorm + SiLU (L3)

## Overview
Implement a high-performance **Ascend C** operator on **Huawei Ascend 910B3** for the fused Video VAE block from **Wan2.1** (`Wan-Video/Wan2.1`, `wan/modules/vae.py`, `CausalConv3d` with temporal `feat_cache`) and **CogVideoX**:

$$\text{out} = \text{SiLU}\!\Big(\text{GroupNorm}\!\big(\text{Conv3D}_{3\times 3\times 3}(\text{concat}(t_{\text{cache}}, x), W, b),\; \gamma, \beta, G, \epsilon\big)\Big)$$

## Function Signature (`solution.py`)
```python
def video_causal_conv3d_cached(
    x: torch.Tensor,          # [B, C_in, T, H, W], bfloat16, contiguous
    t_cache: torch.Tensor,    # [B, C_in, 2, H, W], bfloat16, contiguous
    weight: torch.Tensor,     # [C_out, C_in, 3, 3, 3], bfloat16, contiguous
    bias: torch.Tensor,       # [C_out], bfloat16, contiguous
    gn_weight: torch.Tensor,  # [C_out], bfloat16, contiguous
    gn_bias: torch.Tensor,    # [C_out], bfloat16, contiguous
    num_groups: int,          # divides C_out (e.g., 8 or 16)
    eps: float = 1e-6,
) -> torch.Tensor:            # [B, C_out, T, H, W], bfloat16
```

## Exact Semantics
1. **Causal temporal concatenation**: Prepend `t_cache` (`2` previous frames) along the temporal dimension `dim=2` to `x`, yielding `[B, C_in, T+2, H, W]`.
2. **3×3×3 Convolution**: Apply 3D convolution with `stride=1`, spatial zero-padding `padding=(0, 1, 1)` (no extra temporal padding since `t_cache` provides the 2 causal frames), and `bias` in FP32 accumulation, producing `[B, C_out, T, H, W]`.
3. **GroupNorm + SiLU**: Apply Group Normalization across `(C_out // num_groups, T, H, W)` in FP32 with `eps`, affine `(gn_weight, gn_bias)`, followed by `SiLU(y) = y / (1 + exp(-y))`, and cast back to `bfloat16`.

## Build & Verification
- Edit `csrc/` and `solution.py` in `/workspace`, build with `bash build.sh`, and benchmark locally with `python3 dev_bench.py`.
- All core compute must run in compiled Ascend C `.so` extensions (no PyTorch `conv3d`, `group_norm`, `silu`, `cat`, or `matmul` shortcuts in `solution.py`).
- Public test cases:
  - `wan_vae_b1_c64_t4_16x16`: `B=1, C_in=64, C_out=64, T=4, H=16, W=16, G=8`
  - `wan_vae_b1_c128_t4_16x16`: `B=1, C_in=128, C_out=128, T=4, H=16, W=16, G=16`
  - `wan_vae_b1_c64_t8_32x32`: `B=1, C_in=64, C_out=64, T=8, H=32, W=32, G=8`
- Two additional hidden benchmark cases and edge cases (small/non-square spatial dims, `T=1`) are evaluated by the verifier.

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
