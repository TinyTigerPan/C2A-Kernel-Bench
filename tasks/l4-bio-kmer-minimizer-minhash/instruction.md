# CUDA-to-Ascend Migration & Optimization (L4 — Genomics Canonical k-mer Rolling Hash & Minimizer Extraction): `kmer_minimizer_minhash`

You are tasked with migrating **DNA Canonical 31-mer Rolling Hash + Sliding-Window Minimizer Extraction** (from `lh3/minimap2` `sketch.c` and native SM90 CUDA reference `/workspace/cuda_ref/kmer_minimizer.cu`) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

## Algorithmic Specification
Given 2-bit packed DNA reads `seqs_packed: [B, L_bytes]` (`uint8`, contiguous, `4` bases per byte LSB-first: base `p` is `(seqs_packed[b, p >> 2] >> (2 * (p & 3))) & 3`, encoding `A=0, C=1, G=2, T=3`, total read length `L = 4 * L_bytes`), k-mer size `k` (`1 <= k <= 31`, default `31`), and sliding window width `w` (`1 <= w <= L - k + 1`, default `19`):

1. **Canonical k-mer extraction** at every position `i in [0, L - k]`:
   - `mask = (1ULL << (2 * k)) - 1`
   - Forward k-mer: `fwd(i) = sum_{t=0}^{k-1} (base[i + t] << (2 * (k - 1 - t)))` (rolling: `fwd = ((fwd << 2) | base) & mask`).
   - Reverse-complement k-mer (`complement = base ^ 3`): `rev(i) = sum_{t=0}^{k-1} ((base[i + k - 1 - t] ^ 3) << (2 * (k - 1 - t)))` (rolling: `rev = (rev >> 2) | ((base ^ 3) << (2 * (k - 1)))`).
   - Canonical k-mer: `canon = min(fwd, rev)`.
2. **Invertible Thomas Wang / minimap2 64-bit hash** (`mask`-bounded 62-bit unsigned integer):
   ```cpp
   key = (~key + (key << 21)) & mask;
   key = key ^ (key >> 24);
   key = ((key + (key << 3)) + (key << 8)) & mask;
   key = key ^ (key >> 14);
   key = ((key + (key << 2)) + (key << 4)) & mask;
   key = key ^ (key >> 28);
   key = (key + (key << 31)) & mask;
   ```
3. **Sliding-window minimizer** for every window `j in [0, n_win - 1]` where `n_win = L - k - w + 2`:
   - Emit `min_hashes[b, j] = min_{pos in [j, j + w)} h(pos)` (`int64`) and `min_pos[b, j] = argmin_{pos in [j, j + w)} h(pos)` (`int32`), **breaking ties by smaller `pos`**.

## Functional Requirements & Hard Rules
- Implement `kmer_minimizer_minhash(seqs_packed: torch.Tensor, k: int = 31, w: int = 19) -> tuple[torch.Tensor, torch.Tensor]` in `/workspace/solution.py`.
- Bit-exact match (`torch.equal`) required across all edge cases (small `k, w`, all-zero poly-A tie-breaking) and all 5 benchmark shapes (`L = 1024..16384`).
- Core computation must execute inside your compiled Ascend C `.so` under `/workspace/`. Do **not** call `unfold`, `argmin`, `min`, `minimum`, `sort`, or `argsort` in `/workspace/solution.py`.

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
