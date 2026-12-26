# CUDA-to-Ascend Operator Migration & Optimization (L2 - Computational Chemistry Radial Basis Fusion): `bessel_cutoff_rbf`

Migrate and optimize the **MACE / NequIP / DimeNet Fused Molecular Edge Distance + Spherical Bessel Radial Basis + Polynomial Envelope Cutoff** kernel to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given atomic 3D coordinates `pos: [N_atoms, 3]` (FP32) and directed neighbor list `edge_index: [2, E]` (INT32/INT64), cutoff radius `r_cut`, basis count `n_rbf` (`8` or `16`), and polynomial order `p`:
1. For each edge `e` from `src = edge_index[0, e]` to `dst = edge_index[1, e]`:
   - `d = pos[dst] - pos[src]`, `r = ||d||_2`, `edge_dist[e] = r`.
2. Smooth polynomial envelope (`u = r / r_cut`):
   - `env(u) = 1 - 0.5*(p+1)*(p+2)*u^p + p*(p+2)*u^(p+1) - 0.5*p*(p+1)*u^(p+2)` for `r < r_cut`, else `0`.
3. Spherical Bessel radial basis (`n = 1..n_rbf`):
   - `rbf[e, n-1] = env(u) * sqrt(2 / r_cut) * sin(n * pi * u) / r` for `0 < r < r_cut`.
   - Analytical limit at `r <= 1e-7`: `env(u) * sqrt(2 / r_cut) * (n * pi / r_cut)`.
   - `0` when `r >= r_cut`.

## Source & Workspace
- `/workspace/cuda_ref/bessel_cutoff_rbf.cu` — Native CUDA kernel reference.
- `/workspace/cuda_ref/mace_radial.py` — Upstream `ACEsuit/mace` radial basis reference.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.
- `/workspace/proto.yaml`, `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/`, `/workspace/solution.py`, `/workspace/dev_bench.py`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def bessel_cutoff_rbf(
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    r_cut: float = 5.0,
    n_rbf: int = 8,
    p: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Must handle `E == 0`, arbitrary non-multiple `E`, `r == 0`, and `r >= r_cut`. Accuracy: `atol=1e-4, rtol=1e-4`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `sin`, `cos`, `sqrt`, `rsqrt`, `pow`, `vector_norm`, `norm`, `cdist`, or `where` in `/workspace/solution.py`.

<!-- C2A_BUDGET_PROTOCOL_START -->
## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier)

- **Fixed Time Budget (L2)**: **30 minutes** (`1800s` hard timeout; soft finish target at **28.0 minutes** to leave `120s` for final verification).
- **Do NOT Stop After First Passing Implementation**: Passing correctness with a modest speedup is only your baseline. Use your remaining time budget to systematically profile, form concrete architectural hypotheses (UB double-buffering, vector alignment, eliminating redundant `PipeBarrier`s / HBM roundtrips, Cube+Vector overlap, multi-NPU async HCCL chunked pipelining), implement, and benchmark.
- **Built-in Countdown, Trace & Best-Checkpoint Protection**:
  - After every edit + `bash build.sh`, run `python3 dev_bench.py`.
  - `dev_bench.py` automatically prints `[BUDGET] elapsed / remaining` countdown, logs every run to `/workspace/opt_trace.jsonl`, and snapshots every new verified best speedup (with compiled `.so`) to `/tmp/c2a_state/best_checkpoint`.
  - Check remaining time anytime with `python3 c2a_budget.py status`, or roll back a failed experiment anytime with `python3 c2a_budget.py restore`.
  - Do NOT stop early (even if HAP is high): keep profiling and optimizing until you approach the soft finish target to use the full fixed time budget.
<!-- C2A_BUDGET_PROTOCOL_END -->
