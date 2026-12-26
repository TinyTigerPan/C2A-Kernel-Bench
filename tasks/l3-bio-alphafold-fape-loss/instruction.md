# CUDA-to-Ascend Operator Migration & Optimization (L3 - CompBio AlphaFold3): `alphafold_fape_loss`

Migrate and optimize **Fused AlphaFold3 Frame-Aligned Point Error (FAPE)** (`aqlaboratory/openfold`, `openfold/utils/loss.py`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** without materializing the `[B, N, N, 3]` pairwise local-frame tensor to HBM.

## Mathematical Specification
Given:
- `R_pred, R_true: [B, N, 3, 3]` (FP32 rotation matrices)
- `t_pred, t_true: [B, N, 3]` (FP32 frame translations)
- `x_pred, x_true: [B, N, 3]` (FP32 3D target atom coordinates)
- `clamp_dist: float` (default `10.0`), `eps: float` (default `1e-4`)

For each batch `b` and rigid frame `i in 0..N-1`:
```
fape_per_frame[b, i] = (1 / (N * clamp_dist)) * sum_{j=0..N-1} min(
    clamp_dist,
    sqrt(|| R_pred[b, i]^T (x_pred[b, j] - t_pred[b, i]) - R_true[b, i]^T (x_true[b, j] - t_true[b, i]) ||^2 + eps)
)
```

## Source & Workspace
- `/workspace/cuda_ref/alphafold_fape.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/openfold_loss.py` — Upstream `aqlaboratory/openfold` FAPE loss reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def alphafold_fape_loss(
    R_pred: torch.Tensor,
    t_pred: torch.Tensor,
    x_pred: torch.Tensor,
    R_true: torch.Tensor,
    t_true: torch.Tensor,
    x_true: torch.Tensor,
    clamp_dist: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
```
Accuracy: `atol=1e-4, rtol=1e-4`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `cdist`, `norm`, `einsum`, `matmul`, `bmm`, or `sqrt` (or `@`) in `/workspace/solution.py`.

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
