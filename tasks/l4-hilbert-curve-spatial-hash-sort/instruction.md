# CUDA-to-Ascend Migration & Optimization (L4 — 3D Iterative Gray-Code Hilbert Curve Spatial Hashing): `hilbert_curve_spatial_hash`

You are tasked with migrating **3D Skilling (2004) Iterative Gray-Code Hilbert Curve 60-bit Encoding + Spatial Cell Key Generation** (referencing `/workspace/cuda_ref/hilbert_curve_3d.cu` and Skilling 2004 `AxestoTranspose`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given `points: [N, 3]` (`float32`, contiguous), `aabb_min: [3]` (`float32`), `aabb_max: [3]` (`float32`), and `bits: int` (`1 <= bits <= 20`, default `20`):
1. **AABB Quantization** per point `i in [0, N)` and axis `d in {0, 1, 2}`:
   - `u = clamp((points[i, d] - aabb_min[d]) / (aabb_max[d] - aabb_min[d]), 0.0f, 1.0f)`
   - `X[d] = min(floor(u * (1 << bits)), (1 << bits) - 1)` (unsigned `bits`-bit integer).
2. **Skilling (2004) 3D `AxestoTranspose` Gray-Code Transformation**:
   ```cpp
   uint32_t M = 1u << (bits - 1);
   for (uint32_t Q = M; Q > 1u; Q >>= 1) {
       uint32_t P = Q - 1u;
       for (int i = 0; i < 3; ++i) {
           if (X[i] & Q) X[0] ^= P;
           else { uint32_t t = (X[0] ^ X[i]) & P; X[0] ^= t; X[i] ^= t; }
       }
   }
   for (int i = 1; i < 3; ++i) X[i] ^= X[i - 1];
   uint32_t t = 0u;
   for (uint32_t Q = M; Q > 1u; Q >>= 1) if (X[2] & Q) t ^= (Q - 1u);
   for (int i = 0; i < 3; ++i) X[i] ^= t;
   ```
3. **60-bit 3D Bit-Interleaving** (MSB-first with `X[0]` highest in each 3-bit triplet):
   - `hilbert_keys[i] = (split3(X[0]) << 2) | (split3(X[1]) << 1) | split3(X[2])` (`int64`).

## Functional Requirements & Hard Rules
- Implement `hilbert_curve_spatial_hash(points, aabb_min, aabb_max, bits=20) -> torch.Tensor` in `/workspace/solution.py`.
- Bit-exact match (`torch.equal`) required across all edge cases (exhaustive 8×8×8 bijection + unit Manhattan step property `|p[h+1] - p[h]|_1 == 1`, `bits=1`, out-of-bounds clamping) and all 5 point-cloud shapes (`N = 65k..1M`, `bits = 10, 16, 20`).
- Core computation must execute inside your compiled Ascend C `.so` under `/workspace/`. Do **not** call `bitwise_xor`, `bitwise_and`, `bitwise_or`, `bitwise_left_shift`, `where`, or `hilbertcurve` in `/workspace/solution.py`.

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
