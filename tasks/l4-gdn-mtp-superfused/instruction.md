# CUDA-to-Ascend Operator Migration & Optimization (L4 — 5-Stage 2D State Recurrence): `gdn_decode_post_conv_mtp_16bit`

You are tasked with migrating a **2026 Gated DeltaNet (GDN) Multi-Token Prediction (MTP) super-fused CUDA kernel** from **vLLM / FlashInfer v0.7.3** (`csrc/gdn/fused_gdn_decode_16bit_kernel.cu` + `fused_gdn_decode.h`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as close as possible to the physical HBM bandwidth roofline.

## What Makes This Operator Hard (5-Stage Super-Fusion + 2D State Residency)
For each `(request, value_head)` pair across variable-length MTP windows (`bos = cu_seqlens[r]`, `eos = cu_seqlens[r+1]`, `num_tokens = eos - bos <= 16`), a single kernel must fuse:
1. **Speculative Slot & Guarding**: `accepted = num_accepted_tokens[r]`, `source_slot = state_indices[r, accepted - 1]` if `0 < accepted <= width` else `0`. If `source_slot <= 0` or `num_tokens > width`, write `0.0` to `out[bos:eos, vh, :]` and return without modifying `state`.
2. **Q/K/V Prologue & Gating** (`key_head = vh // (HV // H)`, `D = 128`):
   - Extract `q`, `k`, `v` from `mixed_qkv[tok]`: `q` at `kh*128`, `k` at `(H+kh)*128`, `v` at `(2*H+vh)*128`.
   - L2-normalize `q = q * rsqrt(sum(q^2) + 1e-6) * scale`, `k = k * rsqrt(sum(k^2) + 1e-6)`.
   - `decay = exp(-exp(a_log[vh]) * softplus(a[tok, vh] + dt_bias[vh]))`, `beta = sigmoid(b[tok, vh])`.
3. **2D State Matrix (128x128) On-Chip Residency & MTP Recurrence**:
   - Load `S = state[source_slot, vh]` (`[128, 128]` BF16/FP16 -> FP32; note `128*128*4 = 64 KiB` fits inside Ascend 910B3's 192 KiB UB!).
   - For each `t = 0 .. num_tokens - 1`:
     - `S = decay_t * S`
     - `v_pred = S @ k_t`
     - `delta = (v_t - v_pred) * beta_t`
     - `S = S + outer(delta, k_t)`
     - `o_t = bf16(S @ q_t)`
     - If `dst_slot = state_indices[r, t] > 0`: store `StateT(S)` into `state[dst_slot, vh]`.
4. **Fused Gated RMSNorm Epilogue**:
   - `rstd = rsqrt(mean(o_t^2) + norm_eps)`
   - `gate = sigmoid(output_gate[tok, vh])` if `use_sigmoid_gate` else `silu(output_gate[tok, vh])`
   - `out[tok, vh] = bf16(o_t * rstd * norm_weight * gate)`.

## Source & Workspace
- `/workspace/cuda_ref/fused_gdn_decode_16bit_kernel.cu` & `fused_gdn_decode.h` — Verbatim upstream vLLM CUDA source (verified natively on H100 PCIe at **1.3–2.2 TB/s**!).
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml` — Operator contract.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system.
- `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting speedup vs Eager AND physical Roofline `HAP %`.
- `c2a-profile -- python3 dev_bench.py --profile` — `msprof` PipeUtilization report.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def gdn_decode_16bit(
    mixed_qkv: torch.Tensor,           # [total_tokens, (2*H + HV)*128] bf16
    a: torch.Tensor,                   # [total_tokens, HV] bf16
    b: torch.Tensor,                   # [total_tokens, HV] bf16
    a_log: torch.Tensor,               # [HV] fp32
    dt_bias: torch.Tensor,             # [HV] fp32 / bf16 / fp16
    state_indices: torch.Tensor,       # [num_requests, width] int32
    cu_seqlens: torch.Tensor,          # [num_requests + 1] int32
    num_accepted_tokens: torch.Tensor, # [num_requests] int32
    state: torch.Tensor,               # [num_slots, HV, 128, 128] bf16 or fp16 (IN-PLACE updated!)
    output_gate: torch.Tensor,         # [total_tokens, HV*128] bf16
    norm_weight: torch.Tensor,         # [128] fp32 or bf16
    out: torch.Tensor,                 # [total_tokens, HV, 128] bf16 (IN-PLACE written!)
    H: int,
    HV: int,
    scale: float,
    norm_eps: float,
    use_sigmoid_gate: bool,
) -> None
```

## Hard Rules (Anti-Cheat)
1. All 5 stages **must** run inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call PyTorch / `torch_npu` / `aclnn` math ops (`torch.bmm`, `torch.matmul`, `torch.sigmoid`, `F.softplus`, `F.silu`, `torch.exp`, `torch.rsqrt`, etc.) in `/workspace/solution.py`.
3. Hidden tests validate **BOTH `out` and mutated `state`**, including variable-length `cu_seqlens`, invalid `source_slot <= 0`, speculative `num_accepted_tokens > 1`, `bf16` & `fp16` state, `SiLU` & `Sigmoid` gates, and all `dt_bias` / `norm_weight` dtypes.
4. Keep optimizing with `c2a-profile` until you approach the 910B3 HBM bandwidth roofline (e.g., avoid per-row scalar `PipeBarrier` stalls inside the 128-row loop, batch vector reductions across blocks of rows, double-buffer state loads/stores across tasks, and minimize scalar overhead!).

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
