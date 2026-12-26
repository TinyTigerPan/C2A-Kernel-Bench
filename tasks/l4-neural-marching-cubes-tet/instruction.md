# CUDA-to-Ascend Operator Migration & Optimization (L4 - Multimodal 3D Mesh Extraction): `marching_tetrahedra_extract`

Migrate and optimize **Differentiable Marching Tetrahedra Surface Extraction with Exact Edge SDF Zero-Crossing Interpolation** (`NVIDIAGameWorks/kaolin`, `marching_tetrahedra`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Mathematical Specification
Given:
- `verts: [V, 3]` (FP32) — 3D coordinates of tetrahedral mesh vertices
- `sdf: [V]` (FP32) — non-zero signed distance values per vertex
- `tets: [T, 4]` (INT32) — tetrahedron vertex indices `(v0, v1, v2, v3)`

For each tetrahedron `t in 0..T-1`:
1. Compute 4-bit sign mask:
   `code = ((sdf[v0] > 0) << 0) | ((sdf[v1] > 0) << 1) | ((sdf[v2] > 0) << 2) | ((sdf[v3] > 0) << 3)`
2. Look up triangle count `tri_counts[t] = num_triangles_table[code]` in `{0, 1, 2}` and up to 6 edge indices `triangle_table[code][0..5]` (from Kaolin's standard 16-entry LUT; 6 local tet edges are `(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)`).
3. For each active triangle corner edge `(a, b)`, compute exact linear zero-crossing interpolation:
   `p_ab = (|sdf[v_b]| * verts[v_a] + |sdf[v_a]| * verts[v_b]) / max(|sdf[v_a]| + |sdf[v_b]|, 1e-12)`.
4. Write outputs `tri_verts: [T, 2, 3, 3]` (FP32, unused triangles strictly `0.0`) and `tri_counts: [T]` (INT32).

## Source & Workspace
- `/workspace/cuda_ref/marching_tet.cu` — Self-contained native CUDA kernel.
- `/workspace/cuda_ref/kaolin_mt.py` — Upstream `NVIDIAGameWorks/kaolin` Marching Tetrahedra reference & LUTs.
- `/workspace/cuda_ref/h100_baseline.json` — Measured H100 PCIe reference timings.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def marching_tetrahedra_extract(
    verts: torch.Tensor,
    sdf: torch.Tensor,
    tets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
```
Accuracy: `tri_verts`: `atol=1e-4, rtol=1e-4`; `tri_counts`: exact `int32` match.

## Hard Rules (Anti-Cheat)
1. Core computation must execute in your custom compiled Ascend C `.so` under `/workspace/`.
2. Do not call `index_select`, `gather`, `where`, `nonzero`, or `unique` in `/workspace/solution.py`.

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
