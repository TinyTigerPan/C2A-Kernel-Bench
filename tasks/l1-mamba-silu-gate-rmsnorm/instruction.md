# CUDA-to-Ascend Operator Migration & Optimization (L1 — Grouped SiLU-Gated RMSNorm): `mamba_silu_gate_rmsnorm`

You are tasked with migrating the **Mamba-2 / Qwen3-Next / GDN Grouped SiLU-Gated RMSNorm** kernel from **vLLM** (`vllm/model_executor/layers/mamba/ops/layernorm_gated.py`, adapted from `state-spaces/mamba` by Tri Dao; see also `csrc/layernorm_kernels.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the `1.6 TB/s` HBM roofline.

## Mathematical Specification
Given BF16 contiguous inputs `x: [M, N]`, `z: [M, N]`, `weight: [N]`, output `out: [M, N]` (written in-place), `group_size: int` (`N % group_size == 0`), `norm_before_gate: bool = True`, and `eps: float = 1e-6`:

Partition each row `m in 0..M-1` into `num_groups = N // group_size` contiguous groups `g in 0..num_groups-1`, each of length `G = group_size`:
- Upcast `xf = fp32(x[m, g*G:(g+1)*G])`, `zf = fp32(z[m, g*G:(g+1)*G])`, `wf = fp32(weight[g*G:(g+1)*G])`.
- Compute `silu(zf) = zf / (1 + exp(-zf))`.
- If `norm_before_gate` is `True`:
  - `rstd = rsqrt(mean(xf^2) + eps)`
  - `y = (xf * rstd) * wf * silu(zf)`
- If `norm_before_gate` is `False` (Mamba-2 default):
  - `xg = xf * silu(zf)`
  - `rstd = rsqrt(mean(xg^2) + eps)`
  - `y = (xg * rstd) * wf`
- Store `out[m, g*G:(g+1)*G] = bf16(y)` **in-place**.

## Optimization Opportunities on Ascend 910B3
- **Single-pass HBM reads**: A naive 2-pass kernel reads `x` and `z` twice from HBM. Keeping the group in UB (`G <= 8192` fits in BF16/FP32 UB!) cuts HBM traffic in half!
- **Persistent weight residency & batching**: When `G = 128` or `512`, process multiple groups per core with `weight` cached in UB and double-buffered MTE2/Vector/MTE3 pipelines.
- **Vectorized SiLU & Reduction**: Use fast `Exp`/`Reciprocal` + `WholeReduceSum` and balanced 40-core scheduling across `(m, g)`.

## Source & Workspace
- `/workspace/cuda_ref/layernorm_gated.py` — Upstream vLLM Triton gated RMSNorm kernel.
- `/workspace/cuda_ref/layernorm_kernels.cu` — Upstream vLLM CUDA RMSNorm reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml` — Machine-readable contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting speedup vs Eager AND physical Roofline utilization (`HAP %`).

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def mamba_silu_gate_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    group_size: int,
    norm_before_gate: bool = True,
    eps: float = 1e-6,
) -> None:
```
- Must handle `M == 0`, `M == 1`, arbitrary `group_size` divisible by 16 (`128, 384, 512, 8192`), both `norm_before_gate=True` and `False`, and large negative `z` without NaN/Inf.

## Hard Rules (Anti-Cheat)
1. Core computation **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `F.silu`, `torch.silu`, `torch.sigmoid`, `F.rms_norm`, `torch_npu.npu_rms_norm`, `torch.rsqrt`, or `torch.exp` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L1)**: **20 minutes** (`1200s` hard timeout; soft finish target at **18.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
