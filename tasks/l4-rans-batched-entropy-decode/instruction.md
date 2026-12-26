# CUDA-to-Ascend Migration & Optimization (L4 — Interleaved Batched rANS Entropy Decoder): `rans_batched_entropy_decode`

You are tasked with migrating **Interleaved Batched rANS (Range Asymmetric Numeral Systems) Entropy Decoding** (from `facebookresearch/dietgpu` `GpuANSDecode.cuh` / `rygorous/ryg_rans` / `NVIDIA/nvCOMP` and native SM90 CUDA reference `/workspace/cuda_ref/rans_batched_decode.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given `B` independent rANS byte-stream lanes (`B = 1024..16384`):
- `stream_bytes: [B, max_bytes]` (`uint8`, contiguous) — compressed rANS byte streams per lane.
- `init_state: [B]` (`int64`, contiguous) — initial 32-bit unsigned rANS state (`>= 2^16`) per lane.
- `stream_pos: [B]` (`int32`, contiguous) — starting byte index in `stream_bytes[b]` per lane.
- `cdf: [257]` (`int32`, contiguous) — monotonic cumulative distribution with `cdf[0] = 0`, `cdf[256] = 4096` (`2^12`). Zero-frequency symbols (`cdf[s] == cdf[s+1]`) may be present.
- `n_syms: int` (`64..512`) — number of symbols to decode per lane.

Output `symbols: [B, n_syms]` (`uint8`, contiguous). For each lane `b in [0, B)` independently:
```cpp
uint32_t state = static_cast<uint32_t>(init_state[b]);
int32_t pos = stream_pos[b];
for (int32_t t = 0; t < n_syms; ++t) {
    uint32_t slot = state & 4095u;
    // Unique sym in [0, 255] with cdf[sym] <= slot < cdf[sym + 1]
    uint32_t freq = cdf[sym + 1] - cdf[sym];
    state = freq * (state >> 12) + (slot - cdf[sym]);
    while (state < (1u << 16)) {
        state = (state << 8) | stream_bytes[b, pos++];
    }
    symbols[b, t] = static_cast<uint8_t>(sym);
}
```

## Ascend 910B3 Optimization Notes
- Because `slot in [0, 4095]` has only 4096 values, each AIV core can precompute a **20 KB UB lookup table** (`sym[4096]`, `freq[4096]`, `bias[4096]`) from `cdf[257]` once at kernel start, eliminating binary search completely from the inner decode loop!
- Buffer `stream_bytes[b]` and `symbols[b]` in UB via `DataCopyPad` and assign 32-lane tiles across 40 AIV cores for 32B-aligned disjoint GM writes.

## Functional Requirements & Hard Rules
- Implement `rans_batched_entropy_decode(stream_bytes, init_state, stream_pos, cdf, n_syms) -> torch.Tensor` in `/workspace/solution.py`.
- Bit-exact round-trip match (`torch.equal`) required across all edge cases (sparse CDF with `freq=0` and `freq=1` 2-byte renorm, non-aligned `B` and `n_syms`, non-zero offsets) and all 5 batched codec workloads (`B=1024..16384, n_syms=64..512`).
- Core computation must execute inside your compiled Ascend C `.so` under `/workspace/`. Do **not** call `searchsorted`, `bucketize`, `where`, `bitwise_and`, `bitwise_or`, or `bitwise_left_shift` in `/workspace/solution.py`.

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
