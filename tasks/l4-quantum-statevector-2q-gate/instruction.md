# CUDA-to-Ascend Operator Migration & Optimization (L4 - Quantum Computing Statevector Simulation): `quantum_statevector_2q_gate`

Migrate and optimize the **Multi-Control 2-Qubit Unitary Gate Statevector Contraction** (`NVIDIA/cuQuantum` `custatevec`) kernel to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given complex statevector amplitudes `(sv_re, sv_im)` each of shape `[2^n]` (FP32, `n >= 2`), a `4x4` complex unitary gate `(gate_re, gate_im)` each of shape `[4, 4]` (FP32), two distinct target qubits `0 <= target0 < target1 < n`, and a control qubit bitmask `ctrl_mask` (disjoint from `target0` and `target1`):
For every computational basis index `idx in [0, 2^n)`:
- If `(idx & ctrl_mask) != ctrl_mask`: leave amplitude unchanged (`out_re[idx] = sv_re[idx]`, `out_im[idx] = sv_im[idx]`).
- If `(idx & ctrl_mask) == ctrl_mask`: gather the 4 amplitudes differing at bits `(target0, target1)`:
  `i0 = base`, `i1 = base | (1 << target0)`, `i2 = base | (1 << target1)`, `i3 = base | (1 << target0) | (1 << target1)` (where `base = idx & ~((1<<target0)|(1<<target1))`),
  multiply by the `4x4` complex matrix `U = gate_re + i * gate_im`, and scatter `(out_re, out_im)` back to `(i0, i1, i2, i3)`.

## Source & Workspace
- `/workspace/cuda_ref/quantum_statevector_2q_gate.cu` -- Self-contained native CUDA sm_90 kernel.
- `/workspace/cuda_ref/cuquantum_gate_application.cu`, `cuquantum_batched_gate_application.cu` -- Authentic `NVIDIA/cuQuantum` upstream samples.
- `/workspace/cuda_ref/h100_baseline.json` -- Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def quantum_statevector_2q_gate(
    sv_re: torch.Tensor,
    sv_im: torch.Tensor,
    gate_re: torch.Tensor,
    gate_im: torch.Tensor,
    target0: int,
    target1: int,
    ctrl_mask: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Returns `(out_re, out_im)` each of shape `[2^n]` (FP32). Accuracy: `atol=1e-5, rtol=1e-5`.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `einsum`, `matmul`, `bmm`, `mm`, `index_select`, `scatter`, `gather`, `where`, or `@` in `/workspace/solution.py`.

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
