# CUDA-to-Ascend Operator Migration & Optimization (L2): `csr_edge_softmax`

You are tasked with migrating a production Graph Neural Network (GNN) multi-head **CSR Edge Softmax** operator inspired by **DGL** (`dmlc/dgl`, `src/array/cuda/edge_softmax.cu` — used in GAT / GATv2 / Graph Transformer attention layers) from NVIDIA CUDA (SM90) to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)** and optimizing it as much as possible within your allotted time budget.

The upstream CUDA kernel assigns a cooperative thread block per node, splitting threads across `(edge_lane, head)` with shared-memory online softmax reduction across arbitrary node degrees. On Ascend 910B3 Da Vinci AI Cores, there is no SIMT thread-level warp/CTA execution model; you must partition nodes (or edges) across AIV cores, read CSR offsets safely into Unified Buffer (UB) via `DataCopyPad`, and perform numerically stable, vectorized, tiled streaming softmax over arbitrary node degrees without UB overflow.

## Source & Workspace
- `/workspace/cuda_ref/csr_edge_softmax.cu` — Reference SM90 CUDA implementation.
- `/workspace/cuda_ref/h100_baseline.json` — Measured NVIDIA H100 PCIe reference timings on 5 realistic GNN graphs.
- `/workspace/CMakeLists.txt` & `/workspace/build.sh` — Ready-to-use Ascend C + `pybind11` + `torch_npu` build system (`SOC_VERSION=Ascend910B3`).
- `/workspace/csrc/kernel.cpp` & `/workspace/csrc/binding.cpp` — Starter C++/Ascend C files.
- `/workspace/solution.py` — Required Python entrypoint.
- `/workspace/dev_bench.py` — Local correctness & performance benchmark (public dev graphs).
- `c2a-profile -- python3 dev_bench.py --profile` — Runs Huawei `msprof op` profiler for hardware bottleneck diagnosis.

## Functional Specification
Implement `csr_edge_softmax(row_ptr: torch.Tensor, logits: torch.Tensor) -> torch.Tensor` in `/workspace/solution.py`:

- **Inputs** (read-only NPU tensors; must **not** be modified in-place):
  - `row_ptr`: 1D `torch.int32` NPU tensor of shape `[N + 1]` (`numel >= 1`, `N = row_ptr.numel() - 1 >= 0`). Monotonically non-decreasing CSR row offsets with `row_ptr[0] == 0` and `row_ptr[N] == E`.
  - `logits`: 2D `torch.float32` NPU tensor of shape `[E, H]` on the same NPU device as `row_ptr`, with `E >= 0` and `1 <= H <= 64`.
- **Output**:
  - `probs`: Newly allocated 2D `torch.float32` NPU tensor of shape `[E, H]` on the same NPU device.
- **Exact Mathematical Semantics**:
  - If `N == 0` or `E == 0`, return an empty tensor of shape `[0, H]`, dtype `torch.float32`, on `logits.device`.
  - For each node $u \in [0, N-1]$, let $s = \text{row\_ptr}[u]$, $e_{\text{end}} = \text{row\_ptr}[u+1]$, and $\text{deg}(u) = e_{\text{end}} - s$.
  - If $\text{deg}(u) == 0$ (isolated node), node $u$ has no edges and contributes no output rows.
  - If $\text{deg}(u) > 0$, for each head $h \in [0, H-1]$:
    $$m_{u,h} = \max_{e \in [s,\, e_{\text{end}})} \text{logits}[e, h]$$
    $$Z_{u,h} = \sum_{e \in [s,\, e_{\text{end}})} \exp\big(\text{logits}[e, h] - m_{u,h}\big)$$
    $$\text{probs}[e, h] = \frac{\exp\big(\text{logits}[e, h] - m_{u,h}\big)}{Z_{u,h}}$$
- **Input Validation & Arbitrary-Degree Contract**:
  - Validate in `csrc/binding.cpp` with `TORCH_CHECK`: `row_ptr` is 1D `int32` with `numel >= 1`, `logits` is 2D `float32`, `1 <= H <= 64`, and both tensors reside on the same NPU device.
  - Handle **arbitrary node degree** $\text{deg}(u)$ (e.g., power-law hub nodes with $\text{deg} \ge 512$ or $\text{deg} \ge 2048$) via **tiled streaming over edges** so UB never overflows — do **not** hardcode a maximum degree cap!
  - Handle arbitrary head counts $1 \le H \le 64$ (including non-32B-aligned $H$ such as $H = 1, 7, 13$) and extreme shifted logits ($\pm 1000.0$) without overflow/NaN/Inf.
  - Note: PyTorch eager `scatter_reduce_(reduce="amax")` currently falls back to CPU on `torch_npu`; both `Eager` speedup and measured NVIDIA H100 PCIe reference timings (`h100_baseline.json`) are reported by the verifier.

## Hard Rules (Anti-Cheat)
1. You **must** execute the core CSR segmented softmax math inside a **custom compiled Ascend C / native NPU kernel** (`.so` built under `/workspace/`).
2. Do **not** call PyTorch / `torch_npu` / `aclnn` softmax, exponential, or segmented-reduction APIs (`softmax`, `log_softmax`, `exp`, `scatter_reduce_`, `scatter_add_`, `index_add_`, `index_reduce_`, `segment_reduce`, `npu_attn_softmax_`, `npu_fused_infer_attention_score`, `npu_rms_norm`, etc.) anywhere in your submitted Python code under `/workspace/`.
3. Hidden evaluation tests include: empty graphs (`N=0, E=0`), all-isolated graphs (`N=10, E=0`), mixed degree-0 + degree-1 + large hub (`deg=513+`) graphs, extreme shifted logits (`+1000.0` and `-1000.0`), non-aligned head counts (`H=7`, `H=13`, `H=64`), read-only input mutation checks, and per-node sum-to-1 probability conservation checks.

## Optimization Hints
- **Avoid stale GM scalar reads**: Read `row_ptr` tiles into UB via `DataCopyPad` rather than issuing repeated uncached `GlobalTensor::GetValue()` reads inside the hot node loop.
- **Load balancing skewed graphs**: Power-law graphs (`reddit_hubs`) contain hub nodes with $\text{deg} \ge 512$ alongside degree-4 nodes. Static node partitioning (`N / num_cores`) can cause severe core skew if hubs cluster on one core; consider edge-balanced node partitioning (binary-searching `row_ptr` per core or strided/work-balanced ranges) or batched small-degree UB fusion!
- **Vectorization & alignment**: Pad `H` up to `H_ALIGN = ceil(H / 8) * 8` (32-byte aligned in FP32) inside UB using 2D `DataCopyPad` (`blockCount = chunk_e`, `blockLen = H * sizeof(float)`, `dstStride = (H_ALIGN - H) / 8` or `rightPadding`) so all `Max`, `Sub`, `Exp`, `Add`, and `Div`/`Muls` vector instructions operate on contiguous 32B-aligned rows across `TILE_E` edges!
- **Pass reduction**: For small-degree nodes (`deg <= TILE_E`), keep the entire `[deg, H_ALIGN]` tile resident in UB across max, exp, sum, and normalize — only **1 HBM read + 1 HBM write**! Only fall back to streaming multi-pass over HBM when `deg > TILE_E`.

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
