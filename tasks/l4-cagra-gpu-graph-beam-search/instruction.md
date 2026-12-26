# CUDA-to-Ascend Operator Migration & Optimization (L4 — Graph-Based ANN Batched Beam Search): `cagra_graph_beam_search`

You are tasked with migrating the **RAPIDS cuVS CAGRA** fixed-degree graph-based ANN batched beam search kernel (`rapidsai/cuvs`, `cpp/src/neighbors/detail/cagra/search_single_cta_kernel.cuh`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it toward the physical hardware roofline.

## Why This Task Is Hard (Non-Standard Irregular Graph Traversal + In-UB Hash Set + Frontier)
Given `Q` query vectors `queries: [Q, D]` (FP32, `D in {64, 128}`), a database `dataset: [N, D]` (FP32), a fixed out-degree directed graph `graph: [N, deg]` (int32, `deg in {16, 32}`), and deterministic initial candidate nodes `seeds: [Q, beam_w]` (int32, `beam_w <= 64`):

For each query `q in [0, Q)` independently:
1. Initialize an empty visited set (in-UB open-addressing hash table) and an empty candidate frontier of capacity `beam_w`, kept sorted ascending by `(squared_L2_dist, node_id)`.
2. **Seed Initialization**: Iterate `s = 0 .. beam_w - 1`. For `v = seeds[q, s]`: if `0 <= v < N` and `v` is not yet visited, mark `v` visited, compute `dist = sum_{d=0..D-1} (queries[q, d] - dataset[v, d])^2`, and insert `(v, dist, expanded=False)` into the sorted frontier (retaining the smallest `beam_w` entries).
3. **Iterative Beam Expansion** (up to `max_iters` iterations):
   - Pick the smallest `(dist, id)` entry in the frontier with `expanded == False`. If all frontier entries are already expanded, stop.
   - Mark that entry `expanded = True` (let its node ID be `u`).
   - Probe all `deg` neighbors `v = graph[u, e]` (`e = 0..deg-1`): if `0 <= v < N` and `v` is not yet visited, mark `v` visited, compute squared L2 distance `||queries[q] - dataset[v]||^2`, and insert `(v, dist, expanded=False)` into the sorted frontier (keeping top `beam_w` smallest `(dist, id)`).
4. **Output**: Write the first `topk` frontier entries to `out_ids[q, :topk]` (int32) and `out_dists[q, :topk]` (float32). If fewer than `topk` valid nodes were found, pad remaining entries with `id = -1` and `dist = +inf`.

## Source & Workspace
- `/workspace/cuda_ref/` — Upstream RAPIDS cuVS `upstream_search_single_cta_kernel.cuh`, `upstream_search_single_cta_kernel_inl.cuh`, standalone SM90 CUDA reference `cagra_beam_search.cu`, and `h100_baseline.json`.
- `/workspace/proto.yaml` — Machine-readable operator contract.
- `/workspace/CMakeLists.txt`, `/workspace/build.sh`, `/workspace/csrc/kernel.cpp`, `/workspace/csrc/binding.cpp`, `/workspace/solution.py`.
- `/workspace/dev_bench.py` — Public benchmark reporting correctness, speedup vs Eager, and physical Roofline `HAP %`.

## Functional Specification
Implement in `/workspace/solution.py`:
```python
def cagra_graph_beam_search(
    queries: torch.Tensor,  # [Q, D] float32, D in {64, 128}
    dataset: torch.Tensor,  # [N, D] float32
    graph: torch.Tensor,    # [N, deg] int32, deg in {16, 32}
    seeds: torch.Tensor,    # [Q, beam_w] int32, beam_w <= 64
    topk: int,
    beam_w: int,
    max_iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:  # (out_ids [Q, topk] int32, out_dists [Q, topk] fp32)
```

## Hard Rules (Anti-Cheat)
1. Graph traversal, visited hashing, distance computation, and frontier maintenance **must** execute inside your custom compiled Ascend C `.so` under `/workspace/`.
2. Do **not** call `torch.cdist`, `torch.matmul`, `torch.bmm`, `torch.topk`, `torch.sort`, `torch.argsort`, `torch.gather`, or `torch.einsum` in `/workspace/solution.py`.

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
