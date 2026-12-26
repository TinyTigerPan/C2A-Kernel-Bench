# Task: SageAttention Smooth-K + Per-Block INT8 QK Attention (L3)

## Overview
Implement a high-performance **Ascend C** operator on **Huawei Ascend 910B3** for **SageAttention** (`thu-ml/SageAttention`, `csrc/qattn/qk_int_sv_f16_cuda_sm80.cu` & `qk_int_sv_f8_cuda_sm90.cu`), leveraging Ascend 910B3's **INT8 Cube (626 TOPS)** + **BF16 Cube (313 TFLOPS)** + **AIV Vector** units.

## Function Signature (`solution.py`)
```python
def sage_int8_qk_block_attn(
    q: torch.Tensor,   # [B, H, S, D], bfloat16, 64 <= S <= 2048, S % 64 == 0, D in {64, 128}
    k: torch.Tensor,   # [B, H, S, D], bfloat16
    v: torch.Tensor,   # [B, H, S, D], bfloat16
    sm_scale: float,
) -> torch.Tensor:     # [B, H, S, D], bfloat16
```

## Exact Semantics (`BQ = 64, BK = 64`)
1. **Smooth-K**: Compute per-head channel mean in FP32:
   `k_mean = k.float().mean(dim=-2, keepdim=True)` (`[B, H, 1, D]`) and `k_sm = k.float() - k_mean`.
2. **Per-block Symmetric INT8 Quantization**:
   - Partition `q` into `S/64` query blocks of `[64, D]` and `k_sm` into `S/64` key blocks of `[64, D]`.
   - For each block: `scale = max(max(abs(block)), 1e-7) / 127.0`, `blk_i8 = round_to_nearest_even(block / scale).clamp(-127, 127).to(int8)`.
3. **INT8 Matmul + FP32 Rescale + Softmax + `@ V`**:
   - Compute exact INT32 matrix product `S_i32 = q_i8 @ k_i8^T`.
   - Rescale each `(qb, kb)` block: `S_f32 = S_i32.float() * (sm_scale * s_q[qb] * s_k[kb])`.
   - Apply FP32 Softmax along keys (`dim=-1`), multiply by `V`, and output `bfloat16` `[B, H, S, D]`.

## Build & Verification
- Edit `csrc/` and `solution.py`, build with `bash build.sh`, test with `python3 dev_bench.py`.
- Public test cases:
  - `dit_b1_h8_s256_d64`: `B=1, H=8, S=256, D=64`
  - `dit_b1_h8_s512_d128`: `B=1, H=8, S=512, D=128`
  - `dit_b2_h8_s1024_d64`: `B=2, H=8, S=1024, D=64`
- Supported sequence length range: `64 <= S <= 2048` with `S % 64 == 0` and `D in {64, 128}` (inputs outside this range should be rejected cleanly).
- Two additional hidden cases (`S=1024..2048, D=128`) and edge cases (single block `S=64`, constant `K`, high-contrast Q/K outliers & block dynamic range with non-default `sm_scale`) are verified.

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
