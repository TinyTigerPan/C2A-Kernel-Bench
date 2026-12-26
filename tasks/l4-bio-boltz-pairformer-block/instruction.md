# CUDA-to-Ascend Operator Migration & Optimization (L4 - CompBio AlphaFold3/Boltz Pairformer): `boltz_pairformer_block`

Migrate and optimize the **Super-Fused Dual Bidirectional Triangle Multiplicative Update + Pair SwiGLU Transition Core** from **AlphaFold3 / Boltz Pairformer** (`jwohlwend/boltz` / `aqlaboratory/openfold`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given pair representation `z: [B, N, N, C]` (BF16, `N = 64..256`, `C in {64, 128}`), pre-projected outgoing/incoming triangle operands (`[B, N, N, C]` BF16), LayerNorm parameters (`[C]` FP32), and SwiGLU transition weights `w_gate, w_up: [C, H]`, `w_down: [H, C]` (BF16, `H = 2 * C`), compute in FP32 accumulation (output BF16) without materializing intermediate `[B, N, N, C]` or `[B, N, N, H]` tensors in HBM:
1. **Outgoing Triangle Multiplicative Update**:
   - `a_out = out_a_proj * sigmoid(out_a_gate)`, `b_out = out_b_proj * sigmoid(out_b_gate)`
   - `t_out[b, i, j, c] = sum_k a_out[b, i, k, c] * b_out[b, j, k, c]`
   - `tri_out = LayerNorm(t_out, ln_out_w, ln_out_b, eps) * sigmoid(out_gate)`
2. **Incoming Triangle Multiplicative Update**:
   - `a_in = in_a_proj * sigmoid(in_a_gate)`, `b_in = in_b_proj * sigmoid(in_b_gate)`
   - `t_in[b, i, j, c] = sum_k a_in[b, k, i, c] * b_in[b, k, j, c]`
   - `tri_in = LayerNorm(t_in, ln_in_w, ln_in_b, eps) * sigmoid(in_gate)`
3. **Residual Pair Combine + Fused Pair SwiGLU Transition**:
   - `z_mid = z + tri_out + tri_in`
   - `h = LayerNorm(z_mid, ln_tr_w, ln_tr_b, eps)`
   - `act = silu(h @ w_gate) * (h @ w_up)`
   - `z_out = (z_mid + act @ w_down).to(bfloat16)`

## Source & Workspace
- `/workspace/cuda_ref/boltz_pairformer_block.cu` — Self-contained native CUDA SM90 super-fused Pairformer pair-update kernel.
- `/workspace/cuda_ref/boltz_pairformer.py`, `/workspace/cuda_ref/boltz_tri_mult.py` — Authentic upstream `jwohlwend/boltz` sources.
- `/workspace/cuda_ref/openfold_tri_mul.py` — Authentic upstream `aqlaboratory/openfold` source.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings (`torch.compile(max-autotune) [cuBLAS+Triton]`).

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def boltz_pairformer_block(
    z: torch.Tensor,
    out_a_proj: torch.Tensor, out_a_gate: torch.Tensor,
    out_b_proj: torch.Tensor, out_b_gate: torch.Tensor, out_gate: torch.Tensor,
    in_a_proj: torch.Tensor,  in_a_gate: torch.Tensor,
    in_b_proj: torch.Tensor,  in_b_gate: torch.Tensor,  in_gate: torch.Tensor,
    ln_out_w: torch.Tensor, ln_out_b: torch.Tensor,
    ln_in_w: torch.Tensor,  ln_in_b: torch.Tensor,
    ln_tr_w: torch.Tensor,  ln_tr_b: torch.Tensor,
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
```
Returns `z_out: [B, N, N, C]` BF16. Accuracy: `atol=5e-2, rtol=5e-2`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `addmm`, `linear`, `sigmoid`, `silu`, `layer_norm`, `npu_layer_norm`, or `@` in `/workspace/solution.py`.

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
