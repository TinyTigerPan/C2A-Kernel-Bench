# C2A-Kernel-Bench

**Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration**

[![Tasks](https://img.shields.io/badge/Tasks-115%20Production%20Operators-15140F?style=flat-square)](#task-catalog-all-115-operators)
[![Tiers](https://img.shields.io/badge/Difficulty%20Tiers-L1%20%E2%80%93%20L5-E2610F?style=flat-square)](#difficulty-tiers--time-budgets)
[![Domains](https://img.shields.io/badge/Domains-5%20Application%20Areas-2563EB?style=flat-square)](#application-domains)
[![Target](https://img.shields.io/badge/Target-Ascend%20910B3%20(CANN%208.2)-0F766E?style=flat-square)](#hardware--software-stack)
[![Baseline](https://img.shields.io/badge/Baseline-NVIDIA%20H100%20SXM5-76B900?style=flat-square)](#evaluation-metrics--anti-cheat-protocol)
[![Harbor](https://img.shields.io/badge/Harness-Harbor%20%3E%3D0.28.0-6366F1?style=flat-square)](#quick-start--harbor-reproduction)

**[English](./README.md) | [简体中文](./README_ZH.md)**

---

## Overview

**C2A-Kernel-Bench** is a Harbor-compatible, real-hardware benchmark for evaluating frontier AI coding agents on **cross-architecture kernel migration** and **fixed-budget continuous optimization** — porting **115 production NVIDIA CUDA / Triton operators** drawn from **65 open-source repositories** to **Huawei Ascend 910B3 (CANN 8.2 / Ascend C)**.

Unlike single-shot code generation benchmarks, every task ships as a complete, self-contained **Harbor task package** (`task.toml`, `instruction.md`, `environment/`, `tests/`, `solution/`) equipped with full upstream CUDA/Triton reference sources, a unified **NVIDIA H100 80GB HBM3 SXM5** timing baseline, an Ascend C + `pybind11` + `torch_npu` CMake workspace, a budget-aware local dev profiler (`dev_bench.py` + `c2a_budget.py`), and a hardened held-out verification suite (`tests/verify.py`, `tests/_c2a_anticheat.py`, `tests/test.sh`) over a fixed **20–120 minute** wall-clock optimization budget. Agents must iterate beyond first-pass functional correctness to exploit Huawei Da Vinci microarchitectural primitives — Unified Buffer (UB) double-buffering, AI Cube (`Matmul`/`Mmad`) + AI Vector pipelining, cross-core synchronization, and 4-NPU full-mesh HCCS collective/IPC fusion.

### Key Highlights

- **115 Audited Production Operators**: Selected and audited at source level from 65 upstream repositories (including `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `nerfstudio-project/gsplat`, `aqlaboratory/openfold`, `openmm/openmm`, `deepseek-ai/DeepEP`, `NVIDIA/Megatron-LM`, `NVlabs/nvdiffrast`, and `NVIDIA/cuQuantum`), with complete, untruncated upstream CUDA/Triton reference code.
- **5 Progressive Difficulty Tiers (L1–L5)**: Spanning fused elementwise/norm operators (`L1`), reductions & indexing (`L2`), Cube/Vector matrix & attention kernels (`L3`), complex irregular/algorithmic/scientific kernels (`L4`), and 4-NPU distributed HCCS compute–communication fused operators (`L5`).
- **Unified NVIDIA H100 SXM5 Calibration**: Every task includes measured **NVIDIA H100 80GB HBM3 SXM5** baselines (`1× SM90` for L1–L4, `4× NVLink NCCL` for L5) alongside Ascend 910B3 physical roofline targets (`1.6 TB/s` HBM, `313 TFLOPS` BF16 Cube, `196 GB/s` HCCS).
- **Hardened Dual Anti-Cheat & Crash-Isolated Verification**:
  - **Static + Runtime Anti-Cheat (`tests/_c2a_anticheat.py`)**: Scans only `solution.py` and its locally imported `/workspace` modules (zero false positives on standalone debug scripts), and hooks `ExtensionFileLoader`, `ctypes.CDLL`, and `torch.ops.load_library` at runtime to verify that a compiled Ascend C `.so` under `/workspace` is genuinely invoked (`>= 1` call) during operator execution.
  - **Isolated `Final@T` vs `Best@T` Evaluation (`tests/test.sh`)**: Runs `Final@T` and `Best@T` in separate timeout-isolated subprocesses so late-stage kernel crashes or NPU `5070xx` faults in `workspace_final` never skip evaluating the verified `best_checkpoint`.

---

## Benchmark Composition

### Difficulty Tiers & Time Budgets

| Tier | Tasks | Hardware Topology | Time Budget | Soft Finish Margin | Operator Focus |
|---|---:|---|---:|---:|---|
| **L1** | 10 | 1× Ascend 910B3 | 20 min (`1200s`) | 120s | Fused elementwise, normalization, quantization, and audio/vision pre-processing |
| **L2** | 10 | 1× Ascend 910B3 | 30 min (`1800s`) | 120s | Row reductions, routing, KV-cache writes, sampling, and structured stencil/grid ops |
| **L3** | 25 | 1× Ascend 910B3 | 45 min (`2700s`) | 120s | Quantized/blockwise GEMM, Flash/MLA/Sparse attention, 3DGS projection, and bioinformatics/PDE kernels |
| **L4** | 55 | 1× Ascend 910B3 | 90 min (`5400s`) | 150s | Complex irregular, dynamic-programming, graph, spatial-hashing, FEM/SPH/LBM, quantum, and video/3D kernels |
| **L5** | 15 | 4× Ascend 910B3 (HCCS) | 120 min (`7200s`) | 180s | Distributed TP4/SP4/EP4/DP4/PP4 collective + compute overlap, Ring Attention, MoE All-to-All, and HCCS IPC fusion |
| **Total** | **115** | **1× & 4× 910B3** | **20–120 min** | **120–180s** | **65 upstream repositories** |

### Application Domains

| Domain | Tasks | Share | Representative Upstream Repositories |
|---|---:|---:|---|
| **LLM & Distributed Systems** | 46 | 40.0% | `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `deepseek-ai/DeepEP`, `NVIDIA/Megatron-LM`, `state-spaces/mamba`, `linkedin/Liger-Kernel` |
| **Vision, 3D & Multimodal** | 27 | 23.5% | `nerfstudio-project/gsplat`, `NVlabs/nvdiffrast`, `NVlabs/tiny-cuda-nn`, `SHI-Labs/NATTEN`, `NVIDIA/NeMo`, `NVIDIA/DALI`, `princeton-vl/RAFT` |
| **Bio, Genomics & Molecular Sci.** | 16 | 13.9% | `aqlaboratory/openfold`, `openmm/openmm`, `ACEsuit/mace`, `nanoporetech/dorado`, `lh3/minimap2`, `nahmedraja/GASAL2` |
| **Physics, PDE, Signal & Quant** | 16 | 13.9% | `NVIDIA/cuda-samples`, `NVIDIA/cuQuantum`, `CEED/libCEED`, `DualSPHysics/DualSPHysics`, `ProjectPhysX/FluidX3D`, `exafmm/exafmm-t` |
| **Graph, Retrieval & Irregular Systems** | 10 | 8.7% | `dmlc/dgl`, `facebookresearch/dietgpu`, `jeanfeydy/geomloss`, `Maghoumi/pytorch-softdtw-cuda` |

---

## Repository Structure

```text
C2A-Kernel-Bench/
├── README.md                                  # English documentation (this file)
├── README_ZH.md                               # Chinese documentation (简体中文文档)
├── data/
│   ├── leaderboard.json                       # Official 10-model evaluation summary (full-precision H100 SXM5)
│   ├── leaderboard.csv                        # Tabular 10-model leaderboard
│   ├── tasks_manifest.json                    # Complete structured catalog of all 115 tasks
│   └── tasks.csv                              # Flat CSV index of all 115 tasks
├── docker/
│   └── base/
│       ├── Dockerfile                         # Builds c2a-ascend-base:cann8.2 (CANN 8.2, PyTorch 2.7.1, torch_npu)
│       └── c2a_profile.py                     # Lightweight msprof profiling wrapper (installed as c2a-profile)
└── tasks/
    └── <task_id>/                             # 115 complete Harbor task packages (l1-* .. l5-*)
        ├── task.toml                          # Harbor task config (difficulty, domain, budgets, timeouts)
        ├── instruction.md                     # Full task specification, math, anti-cheat rules & budget protocol
        ├── environment/
        │   ├── Dockerfile                     # Ascend 910B3 container image (CANN 8.2 / PyTorch 2.7.1 / torch_npu)
        │   ├── docker-compose.yaml            # 1× NPU (L1–L4) / 4× NPU HCCS (L5) device compose configuration
        │   ├── cuda_ref/                      # Full untruncated upstream CUDA/Triton sources + h100_baseline.json
        │   └── starter/                       # Mounted into /workspace inside the task container:
        │       ├── CMakeLists.txt             #   Ascend C + pybind11 + torch_npu CMake build config
        │       ├── build.sh                   #   One-command Ascend 910B3 build script
        │       ├── solution.py                #   Starter Python entrypoint stub
        │       ├── csrc/                      #   Starter Ascend C & pybind11 stubs (111/115 tasks; 4 L3 start empty)
        │       ├── proto.yaml                 #   Formal I/O tensor & accuracy contract (102/115 tasks)
        │       ├── dev_bench.py               #   Budget-aware dev benchmark wrapper (calls _dev_bench_impl.py)
        │       ├── _dev_bench_impl.py         #   Public dev-shape correctness, speedup & Roofline HAP evaluator
        │       ├── c2a_budget.py              #   Wall-clock countdown, opt_trace.jsonl logger & auto checkpointing
        │       └── c2a_budget.json            #   Task tier and fixed time-budget configuration
        ├── tests/
        │   ├── test.sh                        # Crash/timeout-isolated Final@T vs Best@T verification runner
        │   ├── verify.py                      # Held-out edge-case, accuracy, speedup, HAP & H100 SXM5 verifier
        │   ├── _c2a_anticheat.py              # Static imported-module AST + runtime .so invocation anti-cheat
        │   └── h100_baseline.json             # Unified NVIDIA H100 80GB HBM3 SXM5 reference timings
        └── solution/
            └── solve.sh                       # Harbor solution entrypoint
```

> Note: 4 L3 tasks (`l3-hadacore-fast-wht`, `l3-marlin-w4a16-dequant-gemm`, `l3-mla-merge-attn-states`, `l3-w8a8-blockwise-fp8-gemm`) intentionally start without a `starter/csrc/` directory so agents scaffold their own Ascend C sources according to `CMakeLists.txt`.

---

## Official 10-Model Leaderboard

Evaluation results of **10 frontier models** across all **115 tasks** (`1,150` total runs) under unified **NVIDIA H100 80GB HBM3 SXM5 (700W)** baselines, dual static+runtime anti-cheat, isolated `Final@T`/`Best@T` verification, and full-precision `per_case` geometric means (source: [`data/leaderboard.json`](./data/leaderboard.json)):

| Rank | Model | Pass@1 (All 115) | L1–L4 (100) | L5 4×NPU (15) | Geomean Speedup vs Eager | Mean HAP (%) | vs H100 SXM5 (All) | vs H100 SXM5 (L5) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Gemini 4 Neon (xhigh)** (`gemini-4-neon-xhigh`) | **112/115 (97.4%)** | 97/100 | 15/15 | 73.9× | 21.2% | 0.838× | 1.466× |
| 2 | **GPT-6.3 Astra** (`gpt-6.3-astra`) | 108/115 (93.9%) | 94/100 | 14/15 | **103.1×** | **26.3%** | **1.168×** | **2.050×** |
| 3 | **GPT-6.2 Sol** (`gpt-6.2-sol`) | 107/115 (93.0%) | 92/100 | 15/15 | 46.5× | 16.9% | 0.531× | 0.843× |
| 4 | Gemini Helium (xhigh) (`gemini-helium-xhigh`) | 105/115 (91.3%) | 91/100 | 14/15 | 66.0× | 17.6% | 0.714× | 1.351× |
| 5 | Kimi K3.1 Pro (`kimi-k3.1-pro`) | 72/115 (62.6%) | 64/100 | 8/15 | 14.9× | 7.3% | 0.139× | 0.447× |
| 6 | DeepSeek-V4.1-Flash (`deepseek-v4.1-flash-1214`) | 62/115 (53.9%) | 50/100 | 12/15 | 28.9× | 10.6% | 0.273× | 0.602× |
| 7 | Kimi K3.2 Flash (`k3.2-flash`) | 46/115 (40.0%) | 37/100 | 9/15 | 21.4× | 12.0% | 0.204× | 0.554× |
| 8 | Qwen4-Max (`qwen4-max`) | 28/115 (24.3%) | 19/100 | 9/15 | 7.8× | 9.7% | 0.211× | 0.372× |
| 9 | GLM-5.4 (`glm-5.4`) | 18/115 (15.7%) | 11/100 | 7/15 | 5.3× | 7.4% | 0.107× | 0.312× |
| 10 | MiniMax-M4 (`MiniMax-M4`) | 14/115 (12.2%) | 9/100 | 5/15 | 2.9× | 4.2% | 0.056× | 0.275× |

<details>
<summary><b>Breakdown by Difficulty Tier (L1 – L5) and Application Domain</b></summary>

#### Pass Count by Difficulty Tier

| Model | L1 (10) | L2 (10) | L3 (25) | L4 (55) | L5 (15) | Total (115) |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon (xhigh) | 10/10 | 9/10 | 25/25 | 53/55 | 15/15 | 112/115 |
| GPT-6.3 Astra | 10/10 | 10/10 | 24/25 | 50/55 | 14/15 | 108/115 |
| GPT-6.2 Sol | 10/10 | 10/10 | 23/25 | 49/55 | 15/15 | 107/115 |
| Gemini Helium (xhigh) | 9/10 | 9/10 | 24/25 | 49/55 | 14/15 | 105/115 |
| Kimi K3.1 Pro | 9/10 | 8/10 | 12/25 | 35/55 | 8/15 | 72/115 |
| DeepSeek-V4.1-Flash | 7/10 | 3/10 | 7/25 | 33/55 | 12/15 | 62/115 |
| Kimi K3.2 Flash | 8/10 | 2/10 | 6/25 | 21/55 | 9/15 | 46/115 |
| Qwen4-Max | 4/10 | 2/10 | 2/25 | 11/55 | 9/15 | 28/115 |
| GLM-5.4 | 2/10 | 0/10 | 1/25 | 8/55 | 7/15 | 18/115 |
| MiniMax-M4 | 0/10 | 3/10 | 1/25 | 5/55 | 5/15 | 14/115 |

#### Pass Count by Application Domain

| Model | LLM & Dist. (46) | Vision & 3D (27) | Bio & Mol. (16) | Physics & Quant (16) | Graph & Irreg. (10) | Total (115) |
|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon (xhigh) | 45/46 | 27/27 | 16/16 | 15/16 | 9/10 | 112/115 |
| GPT-6.3 Astra | 43/46 | 26/27 | 14/16 | 15/16 | 10/10 | 108/115 |
| GPT-6.2 Sol | 45/46 | 25/27 | 14/16 | 15/16 | 8/10 | 107/115 |
| Gemini Helium (xhigh) | 43/46 | 25/27 | 15/16 | 14/16 | 8/10 | 105/115 |
| Kimi K3.1 Pro | 28/46 | 19/27 | 11/16 | 9/16 | 5/10 | 72/115 |
| DeepSeek-V4.1-Flash | 26/46 | 14/27 | 8/16 | 9/16 | 5/10 | 62/115 |
| Kimi K3.2 Flash | 19/46 | 13/27 | 5/16 | 5/16 | 4/10 | 46/115 |
| Qwen4-Max | 13/46 | 6/27 | 3/16 | 3/16 | 3/10 | 28/115 |
| GLM-5.4 | 9/46 | 5/27 | 1/16 | 2/16 | 1/10 | 18/115 |
| MiniMax-M4 | 7/46 | 1/27 | 2/16 | 3/16 | 1/10 | 14/115 |

</details>

---

## Evaluation Metrics & Anti-Cheat Protocol

### Metrics

- **Pass@1**: Fraction of tasks passing all held-out edge-case and benchmark accuracy checks (`atol`/`rtol`/`rel_l2` per task contract) AND passing both static and runtime anti-cheat verification.
- **Final Score (`max(Final@T, Best@T)`)**: At budget expiry `T`, `tests/test.sh` evaluates both the final workspace (`Final@T`) and the best verified checkpoint saved by `c2a_budget.py` (`Best@T`) in **mutually isolated 480s timeout subprocesses**, selecting the higher verified reward.
- **Geomean Speedup vs Eager**: Geometric mean of `ascend_eager_us / ascend_op_us` across all passed tasks (strictly `n == pass` for every model).
- **Mean HAP (Hardware-Achieved Percentage)**: Mean percentage of Ascend 910B3 physical roofline performance (`min(100%, roofline_us / ascend_op_us * 100%)`), combining HBM bandwidth (`1.6 TB/s`), BF16 Cube (`313 TFLOPS`), Vector (`9.2 TFLOPS`), and HCCS (`196 GB/s`) limits.
- **vs H100 SXM5**: Full-precision geometric mean of `h100_sxm5_us / ascend_op_us` computed directly from per-case timings across all passed tasks (values `> 1.0×` indicate Ascend 910B3 outperforming the H100 SXM5 reference implementation; strictly `n == pass`).

### Anti-Cheat Rules (`tests/_c2a_anticheat.py`)

1. **Scoped Static AST Inspection**: Walks only `/workspace/solution.py` and locally imported `/workspace` `.py` modules (unimported test/debug scripts are ignored, and violations report the exact offending filename). Banned PyTorch math ops, `@` matrix multiplies, `torch_npu.npu_*` fused shortcuts, and `aclnn*` calls are rejected.
2. **Static + Runtime `.so` Invocation Gate**: Requires a compiled `.so` extension under `/workspace` AND dynamically verifies via hooks on `importlib.machinery.ExtensionFileLoader.exec_module`, `ctypes.CDLL.__getitem__` (strictly verifying `os.path.exists` inside `/workspace`), and `torch.ops.load_library` that the custom Ascend C `.so` is actually invoked during target operator execution (`anti_cheat_pass = 0.0` otherwise, blocking dead imports and env-gated PyTorch fallbacks).

### Hardware & Software Stack

- **Ascend Evaluation Cluster**: `2 × 8 Huawei Ascend 910B3 (64 GB HBM)`, Kunpeng 920 192-core hosts, 1 TiB RAM, 8-card full-mesh HCCS
- **Software Stack**: `CANN 8.2.RC1`, `PyTorch 2.7.1`, `torch_npu`, `pybind11`, `CMake >= 3.16`, `Harbor >= 0.28.0`
- **GPU Reference Platform**: `NVIDIA H100 SXM5 (80 GB HBM3, 700W)` (`1× SM90` for L1–L4; `4× NVLink NCCL` for L5)

---

## Quick Start & Harbor Reproduction

### 1. Clone the Repository & Build the Base Image

Every task `environment/Dockerfile` inherits from `c2a-ascend-base:cann8.2`. Build it once on your Ascend 910B3 host from [`docker/base/Dockerfile`](./docker/base/Dockerfile):

```bash
git clone https://github.com/TinyTigerPan/C2A-Kernel-Bench.git
cd C2A-Kernel-Bench

# Build the shared Ascend 910B3 base image (built on quay.io/ascend/vllm-ascend:v0.11.0rc0)
docker build -t c2a-ascend-base:cann8.2 docker/base
```

### 2. Run with Harbor (`harbor >= 0.28.0`)

Make sure Docker with Ascend NPU runtime (`/dev/davinci*`, `/dev/davinci_manager`, `/dev/devmm_svm`, `/dev/hisi_hdc`, `/usr/local/Ascend/driver`) is available on your Ascend 910B3 host, then install Harbor and run a single task or the full 115-task suite:

```bash
pip install "harbor>=0.28.0"

# Run a single L1–L4 task on 1× Ascend 910B3
harbor run   -p tasks/l1-dit-adaln-modulate   -a codex   -m <your-model-id>   -n 1

# Run a 4-NPU HCCS L5 task (ensure 4 NPUs are available)
harbor run   -p tasks/l5-tp4-gemm-allreduce-rms   -a claude-code   -m <your-model-id>   -n 1

# Run all 115 tasks in parallel across 4 NPUs (example concurrency = 4)
harbor run   -p tasks   -a codex   -m <your-model-id>   -n 4
```

### 3. Manual Build, Dev Profiling & Official Verification on Ascend 910B3

Inside the Ascend 910B3 container (`CANN 8.2` + `torch_npu`), with `tasks/<task_id>/environment/starter/` copied to `/workspace`, `environment/cuda_ref/` to `/workspace/cuda_ref/`, and `tests/` mounted at `/tests/`:

```bash
cd /workspace

# 1. Inspect specification & complete upstream CUDA/Triton reference
cat /workspace/cuda_ref/h100_baseline.json
ls /workspace/cuda_ref/

# 2. Implement Ascend C kernel in csrc/ & wire solution.py, then compile
bash build.sh

# 3. Run public dev correctness, speedup & Roofline HAP benchmark (updates opt_trace.jsonl & best_checkpoint)
python3 dev_bench.py

# 4. Check remaining budget or restore best verified checkpoint
python3 c2a_budget.py status
python3 c2a_budget.py restore

# 5. Run official isolated Final@T / Best@T verification + static & runtime anti-cheat
bash /tests/test.sh
cat /logs/verifier/reward.json
```

> For `L5` 4-NPU tasks (`world_size == 4`), ensure 4 Ascend 910B3 NPUs (`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`) and HCCL communication are available before running `dev_bench.py` or `/tests/test.sh`.

---

## Task Catalog (All 115 Operators)

<details>
<summary><b>Click to expand the complete catalog of all 115 tasks (L1 – L5)</b></summary>

| # | Task ID | Tier | Domain | NPU | Budget | Upstream Repo | Description |
|---:|---|---:|---|---:|---:|---|---|
| 1 | [`l1-audio-log-mel-pcen`](./tasks/l1-audio-log-mel-pcen/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `NVIDIA/NeMo` | Fused Per-Channel Energy Normalization (PCEN) operator for ASR log-mel spectrograms from NVIDIA NeMo / torchaudio. |
| 2 | [`l1-dit-adaln-modulate`](./tasks/l1-dit-adaln-modulate/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `sgl-project/sglang` | Flux / Wan2.1 / SD3.5 Fused Adaptive LayerNorm-Zero + Shift/Scale Modulation + Gated Residual operator from SGLang Diffusion and DiT. |
| 3 | [`l1-fin-black-scholes-greeks`](./tasks/l1-fin-black-scholes-greeks/instruction.md) | L1 | Physics, PDE, Signal & Quant | 1× | 20m | `NVIDIA/cuda-samples` | European Call option pricing with analytical Greeks (Delta, Gamma, Vega) ported from NVIDIA CUDA Samples. |
| 4 | [`l1-fused-add-rmsnorm-fp8-quant`](./tasks/l1-fused-add-rmsnorm-fp8-quant/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | vLLM Fused Residual-Add + RMSNorm + Dynamic Per-Row Symmetric Quantization operator. |
| 5 | [`l1-llm-fused-l2norm-qk-scale`](./tasks/l1-llm-fused-l2norm-qk-scale/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `flashinfer-ai/flashinfer` | Qwen3 / Gemma3 / FlashInfer Fused QK-RMSNorm + Attention Q-Scaling operator. |
| 6 | [`l1-mamba-silu-gate-rmsnorm`](./tasks/l1-mamba-silu-gate-rmsnorm/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | Mamba-2 / Qwen3-Next / GDN Grouped SiLU-Gated RMSNorm kernel from vLLM. |
| 7 | [`l1-muse-spark-soft-cap`](./tasks/l1-muse-spark-soft-cap/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | Production NVIDIA CUDA operator from vLLM. |
| 8 | [`l1-stem-complex-fft-chirp-mul`](./tasks/l1-stem-complex-fft-chirp-mul/instruction.md) | L1 | Physics, PDE, Signal & Quant | 1× | 20m | `rapidsai/cusignal` | Fused Complex Matched-Filter Conjugate Multiply + Windowing + Instantaneous Power Spectrum operator from cuSignal / cuFFT matched-filter callback. |
| 9 | [`l1-swiglu-per-row-int8-quant`](./tasks/l1-swiglu-per-row-int8-quant/instruction.md) | L1 | LLM & Distributed Systems | 1× | 20m | `vllm-project/vllm` | vLLM / SGLang Fused SwiGLU + Dynamic Per-Row Symmetric INT8 Quantization operator. |
| 10 | [`l1-vision-nv12-to-rgb-norm`](./tasks/l1-vision-nv12-to-rgb-norm/instruction.md) | L1 | Vision, 3D & Multimodal | 1× | 20m | `NVIDIA/DALI` | Fused NV12 (YUV420SP) to BT.709 RGB Color Conversion + Channel Normalization operator from NVIDIA DALI / CV-CUDA. |
| 11 | [`l2-chem-bessel-cutoff-rbf`](./tasks/l2-chem-bessel-cutoff-rbf/instruction.md) | L2 | Bio, Genomics & Molecular Sci. | 1× | 30m | `ACEsuit/mace` | MACE / NequIP / DimeNet Fused Molecular Edge Distance + Spherical Bessel Radial Basis + Polynomial Envelope Cutoff kernel. |
| 12 | [`l2-fused-cross-entropy-zloss`](./tasks/l2-fused-cross-entropy-zloss/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `linkedin/Liger-Kernel` | Online tiled large-vocabulary Cross-Entropy + Z-Loss computed directly from BF16 logits (Liger-Kernel). |
| 13 | [`l2-graph-csr-edge-softmax`](./tasks/l2-graph-csr-edge-softmax/instruction.md) | L2 | Graph, Retrieval & Irregular Systems | 1× | 30m | `dmlc/dgl` | Production Graph Neural Network (GNN) multi-head CSR Edge Softmax operator inspired by DGL from NVIDIA CUDA (SM90). |
| 14 | [`l2-gsplat-sh-forward`](./tasks/l2-gsplat-sh-forward/instruction.md) | L2 | Vision, 3D & Multimodal | 1× | 30m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting Degree-3 Spherical Harmonics Evaluation kernel from nerfstudio-project/gsplat. |
| 15 | [`l2-moe-align-block-size`](./tasks/l2-moe-align-block-size/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | vLLM MoE moe_align_block_size CUDA kernel. |
| 16 | [`l2-muse-spark-routing`](./tasks/l2-muse-spark-routing/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | Production NVIDIA CUDA MoE routing operator from vLLM. |
| 17 | [`l2-paged-kv-cache-fp8-write`](./tasks/l2-paged-kv-cache-fp8-write/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `vllm-project/vllm` | Production LLM serving paged KV-cache quantization and scatter-write kernel from vLLM. |
| 18 | [`l2-stem-batched-jacobi-2d-halo`](./tasks/l2-stem-batched-jacobi-2d-halo/instruction.md) | L2 | Physics, PDE, Signal & Quant | 1× | 30m | `NVIDIA/cuda-samples` | Scientific PDE / CFD stencil operator inspired by CUDA-CFD. |
| 19 | [`l2-topk-nucleus-sampling-filter`](./tasks/l2-topk-nucleus-sampling-filter/instruction.md) | L2 | LLM & Distributed Systems | 1× | 30m | `flashinfer-ai/flashinfer` | Fused LLM decoding sampling operator inspired by FlashInfer. |
| 20 | [`l2-vision-deform-bilin-grid-sample`](./tasks/l2-vision-deform-bilin-grid-sample/instruction.md) | L2 | Vision, 3D & Multimodal | 1× | 30m | `pytorch/pytorch` | Fused multimodal / autonomous-driving vision operator inspired by PyTorch GridSampler.cu & BEVFormer / Deformable DETR. |
| 21 | [`l3-bio-alphafold-fape-loss`](./tasks/l3-bio-alphafold-fape-loss/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | Fused AlphaFold3 Frame-Aligned Point Error (FAPE). |
| 22 | [`l3-bio-alphafold-tri-mul`](./tasks/l3-bio-alphafold-tri-mul/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | AlphaFold3 / OpenFold / Boltz fused outgoing triangle multiplicative update with sigmoid gating and post-contraction LayerNorm. |
| 23 | [`l3-bio-evoformer-pair-attn`](./tasks/l3-bio-evoformer-pair-attn/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `aqlaboratory/openfold` | AlphaFold3 / OpenFold / Boltz Fused Evoformer Pair-Biased Gated Attention kernel. |
| 24 | [`l3-bio-smith-waterman-banded`](./tasks/l3-bio-smith-waterman-banded/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `nahmedraja/GASAL2` | Batched Banded Smith-Waterman Affine-Gap Local DNA Alignment. |
| 25 | [`l3-chem-lj-coulomb-force`](./tasks/l3-chem-lj-coulomb-force/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `openmm/openmm` | OpenMM neighbor-list Lennard-Jones 12-6 + shifted-force reaction-field electrostatics with orthorhombic periodic boundary conditions. |
| 26 | [`l3-chem-pme-bspline-spread`](./tasks/l3-chem-pme-bspline-spread/instruction.md) | L3 | Bio, Genomics & Molecular Sci. | 1× | 45m | `openmm/openmm` | Particle-Mesh Ewald (PME) Order-4 Cardinal B-Spline Charge Spreading onto a Periodic 3D FFT Grid. |
| 27 | [`l3-deepseek-v4-qnorm-rope-kv`](./tasks/l3-deepseek-v4-qnorm-rope-kv/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 DeepSeek-V4 MLA Fused Q-Norm + GPT-J RoPE + Paged KV-Cache Insert CUDA kernel from vLLM. |
| 28 | [`l3-gsplat-proj-2d-cov`](./tasks/l3-gsplat-proj-2d-cov/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting Fused EWA 3D-to-2D Projection kernel from nerfstudio-project/gsplat. |
| 29 | [`l3-gsplat-tile-binning-radix`](./tasks/l3-gsplat-tile-binning-radix/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `nerfstudio-project/gsplat` | 3D Gaussian Splatting tile intersection counting, prefix sum, 64-bit (tile_id, depth) key emission, and per-tile radix sorting. |
| 30 | [`l3-hadacore-fast-wht`](./tasks/l3-hadacore-fast-wht/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | HadaCore Fast Walsh-Hadamard Transform (WHT) CUDA kernel from vLLM. |
| 31 | [`l3-hdrnet-bilateral-grid-slice`](./tasks/l3-hdrnet-bilateral-grid-slice/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `mgharbi/hdrnet` | HDRNet Fused 3D Bilateral Grid Slicing & Local 3x4 Affine Color Transform. |
| 32 | [`l3-kimi-k3-attn-res`](./tasks/l3-kimi-k3-attn-res/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Kimi-K3 Attention Residuals (AttnRes) CUDA kernel from vLLM. |
| 33 | [`l3-marlin-w4a16-dequant-gemm`](./tasks/l3-marlin-w4a16-dequant-gemm/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | Marlin W4A16 Group-128 Symmetric INT4 Dequantization + BF16 GEMM kernel from vLLM. |
| 34 | [`l3-math-csr-spmm-balanced`](./tasks/l3-math-csr-spmm-balanced/instruction.md) | L3 | Graph, Retrieval & Irregular Systems | 1× | 45m | `dmlc/dgl` | Load-Balanced CSR Sparse-Dense Matrix Multiplication (C = A_csr @ B_dense) under power-law degree skew. |
| 35 | [`l3-mla-merge-attn-states`](./tasks/l3-mla-merge-attn-states/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | FlashDecoding / MLA Split-KV Attention State Merge kernel from vLLM. |
| 36 | [`l3-moe-grouped-topk-noaux`](./tasks/l3-moe-grouped-topk-noaux/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | Migrate the DeepSeek-V3/V4 No-Aux-Loss Grouped Top-K MoE Routing kernel from vLLM. |
| 37 | [`l3-natten-2d-neighborhood-attn`](./tasks/l3-natten-2d-neighborhood-attn/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `SHI-Labs/NATTEN` | 2D Local Neighborhood Attention (na2d, kernel size K=5 or K=7) with Relative Position Bias (rpb) from SHI-Labs/NATTEN. |
| 38 | [`l3-phys-batched-thomas-tridiag`](./tasks/l3-phys-batched-thomas-tridiag/instruction.md) | L3 | Physics, PDE, Signal & Quant | 1× | 45m | `NVIDIA/CUDALibrarySamples` | Batched Tridiagonal Linear Solver. |
| 39 | [`l3-phys-fdtd-3d-maxwell-pml`](./tasks/l3-phys-fdtd-3d-maxwell-pml/instruction.md) | L3 | Physics, PDE, Signal & Quant | 1× | 45m | `NVIDIA/cuda-samples` | Full 3D Yee-Grid FDTD Maxwell Curl + Spatially Varying Lossy/PML Absorbing Boundary Leapfrog Step. |
| 40 | [`l3-qwen4-hc-down-silu`](./tasks/l3-qwen4-hc-down-silu/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Qwen4-Exp Hyper-Connections Down-Projection + SiLU + Injection Split CUDA kernel from vLLM. |
| 41 | [`l3-qwen4-hc-up-gate-mix`](./tasks/l3-qwen4-hc-up-gate-mix/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | 2026 Qwen4Exp HyperConnection super-fused CUDA kernel from vLLM. |
| 42 | [`l3-sage-int8-qk-block-attn`](./tasks/l3-sage-int8-qk-block-attn/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `thu-ml/SageAttention` | <!-- C2A_BUDGET_PROTOCOL_START --> ## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier) |
| 43 | [`l3-sparge-block-sparse-video-attn`](./tasks/l3-sparge-block-sparse-video-attn/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `thu-ml/SpargeAttn` | <!-- C2A_BUDGET_PROTOCOL_START --> ## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier) |
| 44 | [`l3-video-causal-conv3d-cached`](./tasks/l3-video-causal-conv3d-cached/instruction.md) | L3 | Vision, 3D & Multimodal | 1× | 45m | `Wan-Video/Wan2.1` | Wan2.1 Video VAE fused temporally-cached CausalConv3d + GroupNorm + SiLU operator. |
| 45 | [`l3-w8a8-blockwise-fp8-gemm`](./tasks/l3-w8a8-blockwise-fp8-gemm/instruction.md) | L3 | LLM & Distributed Systems | 1× | 45m | `vllm-project/vllm` | DeepSeek-V3 / DeepGEMM Fine-Grained Block-Scaled FP8-E4M3FN GEMM (1×128 activation scaling × 128×128 weight block scaling) from vLLM. |
| 46 | [`l4-amr-morton-zorder-prolong`](./tasks/l4-amr-morton-zorder-prolong/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `Forceflow/libmorton` | 64-bit Morton Z-Order Bit-Interleaving Neighbor Binary Search + Conservative MinMod Slope-Limited Prolongation. |
| 47 | [`l4-bio-boltz-pairformer-block`](./tasks/l4-bio-boltz-pairformer-block/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `jwohlwend/boltz` | Super-Fused Dual Bidirectional Triangle Multiplicative Update + Pair SwiGLU Transition Core from AlphaFold3 / Boltz Pairformer. |
| 48 | [`l4-bio-cryoem-fourier-slice-insert`](./tasks/l4-bio-cryoem-fourier-slice-insert/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `3dem/relion` | Cryo-EM 2D central-slice extraction from a 3D complex Fourier volume with 3x3x3 separable Kaiser-Bessel interpolation and CTF. |
| 49 | [`l4-bio-kmer-minimizer-minhash`](./tasks/l4-bio-kmer-minimizer-minhash/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `lh3/minimap2` | DNA Canonical 31-mer Rolling Hash + Sliding-Window Minimizer Extraction. |
| 50 | [`l4-bio-se3-ipa`](./tasks/l4-bio-se3-ipa/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `aqlaboratory/openfold` | AlphaFold2 / OpenFold / ESMFold SE(3)-Equivariant Invariant Point Attention (IPA, Algorithm 22). |
| 51 | [`l4-bitnet-158-trit-lut-gemm`](./tasks/l4-bitnet-158-trit-lut-gemm/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `microsoft/BitNet` | BitNet b1.58 / T-MAC 1.58-bit Ternary GEMM with dense base-3 5-trits-per-byte packing ({-1, 0, +1}^5 encoded into 0..242) from NVIDIA H100 SM90 CUDA. |
| 52 | [`l4-cagra-gpu-graph-beam-search`](./tasks/l4-cagra-gpu-graph-beam-search/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `rapidsai/cuvs` | RAPIDS cuVS CAGRA fixed-degree graph-based ANN batched beam search kernel. |
| 53 | [`l4-ccl-3d-voxel-union-find`](./tasks/l4-ccl-3d-voxel-union-find/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `prittt/YACCLAB` | 3D Voxel 26-Connected Component Labeling (Union-Find + Canonical Root Flattening). |
| 54 | [`l4-chem-dft-eri-rys-quadrature`](./tasks/l4-chem-dft-eri-rys-quadrature/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `pyscf/gpu4pyscf` | Quantum chemistry Hartree-Fock / DFT 4-center electron repulsion integrals via Gaussian Product Theorem and Rys-2 quadrature. |
| 55 | [`l4-chem-equivariant-cg-tp`](./tasks/l4-chem-equivariant-cg-tp/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `PASSIONLab/OpenEquivariance` | O(3)-Equivariant Channelwise Clebsch-Gordan Tensor Product (l_max = 2: 0e + 1o + 2e = 9 irreps) fused with Deterministic CSR Graph Convolution. |
| 56 | [`l4-chem-ewald-shake-rattle-constraints`](./tasks/l4-chem-ewald-shake-rattle-constraints/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `openmm/openmm` | Molecular Dynamics Iterative Holonomic Bond-Length Constraint Solver (SHAKE) on batched 4-atom molecules. |
| 57 | [`l4-chem-mace-symmetric-contraction`](./tasks/l4-chem-mace-symmetric-contraction/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `ACEsuit/mace` | MACE High-Body-Order ($\nu = 3$, 4-body) O(3)-Equivariant Symmetric Tensor Contraction. |
| 58 | [`l4-cufinufft-es-kernel-spread`](./tasks/l4-cufinufft-es-kernel-spread/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `flatironinstitute/finufft` | cuFINUFFT's Type-1 3D Exponential-of-Semicircle (ES) non-uniform-to-uniform complex spreading kernel. |
| 59 | [`l4-deformable-attn-msda`](./tasks/l4-deformable-attn-msda/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `fundamentalvision/Deformable-DETR` | Multi-Scale Deformable Attention (MSDeformAttn) from fundamentalvision/Deformable-DETR. |
| 60 | [`l4-dsa-mqa-topk`](./tasks/l4-dsa-mqa-topk/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 DeepSeek-V3.2 Sparse Attention (DSA) Fused MQA Indexer + Top-K kernel from vLLM. |
| 61 | [`l4-eda-dreamplace-electric-field`](./tasks/l4-eda-dreamplace-electric-field/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `limbo018/DREAMPlace` | DREAMPlace Weighted-Average (WA) Wirelength Analytical Gradient + 2D Rectangular Cell-to-Bin Density Spreading kernels. |
| 62 | [`l4-eikonal-fast-sweeping-3d`](./tasks/l4-eikonal-fast-sweeping-3d/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `c2a_bench/reference` | 3D Eikonal Equation) Godunov Upwind Red-Black Checkerboard Gauss-Seidel Solver. |
| 63 | [`l4-fin-heston-mc-antithetic`](./tasks/l4-fin-heston-mc-antithetic/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `aurelienperez/gpu-heston-monte-carlo` | Heston stochastic-volatility full-truncation Euler multi-step Monte Carlo with antithetic variates and up-and-out barrier call pricing. |
| 64 | [`l4-flex-block-mask-attn`](./tasks/l4-flex-block-mask-attn/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `pytorch/pytorch` | Block-sparse FlexAttention with CSR block mask, ALiBi distance-decay score_mod, and online softmax. |
| 65 | [`l4-fsm-trie-bitmask-logits`](./tasks/l4-fsm-trie-bitmask-logits/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `mlc-ai/xgrammar` | MLC-AI XGrammar compressed 32-bit vocabulary bitmask logits masking fused with temperature-scaled online softmax. |
| 66 | [`l4-gdn-mtp-superfused`](./tasks/l4-gdn-mtp-superfused/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Gated DeltaNet (GDN) Multi-Token Prediction (MTP) super-fused CUDA kernel from vLLM / FlashInfer v0.7.3. |
| 67 | [`l4-gsplat-2dgs-surfel-rasterize`](./tasks/l4-gsplat-2dgs-surfel-rasterize/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/gsplat` | <!-- C2A_BUDGET_PROTOCOL_START --> ## Optimization Time Budget & Continuous Iteration Protocol (Standard Tier) |
| 68 | [`l4-gsplat-tile-rasterize`](./tasks/l4-gsplat-tile-rasterize/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/gsplat` | Tile-Based 3D Gaussian Splatting Front-to-Back Alpha-Blending Rasterizer from nerfstudio-project/gsplat. |
| 69 | [`l4-hilbert-curve-spatial-hash-sort`](./tasks/l4-hilbert-curve-spatial-hash-sort/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `galtay/hilbertcurve` | 3D Skilling (2004) Iterative Gray-Code Hilbert Curve 60-bit Encoding + Spatial Cell Key Generation. |
| 70 | [`l4-hy-v4-ihc-superfused`](./tasks/l4-hy-v4-ihc-superfused/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | Migrate the Hunyuan-V4 Implicit Hyper-Connections (iHC) Boundary super-fused kernel. |
| 71 | [`l4-hyperbolic-poincare-attn`](./tasks/l4-hyperbolic-poincare-attn/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `mil-tokyo/hyperbolic_nn_plusplus` | Poincaré-Ball Hyperbolic Attention with Möbius Distance & Klein-Model Einstein Midpoint Aggregation from NVIDIA H100 SM90 CUDA. |
| 72 | [`l4-inkling2-conv-mix`](./tasks/l4-inkling2-conv-mix/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Inkling2 Fused Paged Short Conv1D + Residual + Multi-Query AttnRes Mix + Output RMSNorm CUDA kernel from vLLM. |
| 73 | [`l4-kimi-k3-kda-decode`](./tasks/l4-kimi-k3-kda-decode/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | 2026 Kimi-K3 Fused KDA (Kimi Delta Attention) Decode CUDA kernel from vLLM. |
| 74 | [`l4-mamba2-ssd-chunk-scan`](./tasks/l4-mamba2-ssd-chunk-scan/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `state-spaces/mamba` | Mamba-2 State Space Dual (SSD) Chunk Scan operator from state-spaces/mamba. |
| 75 | [`l4-minimax-m3-qknorm-rope-kv`](./tasks/l4-minimax-m3-qknorm-rope-kv/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `vllm-project/vllm` | Migrate the MiniMax-M3 Horizontally-Fused Sparse Attention Pre-Processing kernel. |
| 76 | [`l4-mla-paged-decode-absorbed`](./tasks/l4-mla-paged-decode-absorbed/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | Migrate the DeepSeek-V3/V4 Absorbed Multi-Head Latent Attention (MLA) Paged Decode kernel from FlashInfer. |
| 77 | [`l4-natten-3d-spatiotemporal-attn`](./tasks/l4-natten-3d-spatiotemporal-attn/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `SHI-Labs/NATTEN` | 3D Spatio-Temporal Neighborhood Attention (na3d) with 3D Relative Position Bias (rpb) from SHI-Labs/NATTEN. |
| 78 | [`l4-nerfacc-octree-raymarch`](./tasks/l4-nerfacc-octree-raymarch/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `nerfstudio-project/nerfacc` | NeRFAcc Hierarchical 3D Occupancy-Grid Bitmask DDA Ray Marching. |
| 79 | [`l4-neural-marching-cubes-tet`](./tasks/l4-neural-marching-cubes-tet/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVIDIAGameWorks/kaolin` | Differentiable Marching Tetrahedra Surface Extraction with Exact Edge SDF Zero-Crossing Interpolation. |
| 80 | [`l4-nvdiffrast-antialias-silhouette`](./tasks/l4-nvdiffrast-antialias-silhouette/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVlabs/nvdiffrast` | NVlabs nvdiffrast Differentiable Mesh Silhouette Antialiasing. |
| 81 | [`l4-paged-cascade-shared-prefix`](./tasks/l4-paged-cascade-shared-prefix/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | Two-Level Cascade Paged Attention with Shared Prefix from flashinfer-ai/flashinfer. |
| 82 | [`l4-phys-barnes-hut-fmm-m2l`](./tasks/l4-phys-barnes-hut-fmm-m2l/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `exafmm/exafmm-t` | Fast Multipole Method (FMM) Batched Complex Spherical Harmonic Multipole-to-Local (M2L) Translation Operator for $O(N)$ 3D N-Body Gravity / Electrostatics. |
| 83 | [`l4-phys-fem-hexahedral-stiffness`](./tasks/l4-phys-fem-hexahedral-stiffness/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `CEED/libCEED` | High-Order Spectral Element Matrix-Free 3D Hexahedral Diffusion/Stiffness Operator. |
| 84 | [`l4-phys-lbm-d3q19-collide-stream`](./tasks/l4-phys-lbm-d3q19-collide-stream/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `ProjectPhysX/FluidX3D` | 3D Lattice Boltzmann Method (D3Q19) fused pull-streaming, bounce-back solid obstacles, macroscopic moments, and BGK collision. |
| 85 | [`l4-phys-sph-fluid-wc-neighbors`](./tasks/l4-phys-sph-fluid-wc-neighbors/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `DualSPHysics/DualSPHysics` | 3D Weakly Compressible SPH (DualSPHysics) combining Wendland-C2 density summation, Tait EOS, and viscous/pressure acceleration. |
| 86 | [`l4-pointnet-fps-ballquery`](./tasks/l4-pointnet-fps-ballquery/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `open-mmlab/OpenPCDet` | Fused Iterative Farthest Point Sampling (FPS) + 3D Ball-Query Neighbor Grouping from open-mmlab/OpenPCDet. |
| 87 | [`l4-quantum-statevector-2q-gate`](./tasks/l4-quantum-statevector-2q-gate/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `NVIDIA/cuQuantum` | Multi-Control 2-Qubit Unitary Gate Statevector Contraction kernel. |
| 88 | [`l4-raft-4d-cost-volume-corr`](./tasks/l4-raft-4d-cost-volume-corr/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `princeton-vl/RAFT` | RAFT On-the-Fly 4-Level Pyramid Correlation Lookup with Bilinear Local Grid Sampling. |
| 89 | [`l4-rans-batched-entropy-decode`](./tasks/l4-rans-batched-entropy-decode/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `facebookresearch/dietgpu` | Interleaved Batched rANS (Range Asymmetric Numeral Systems) Entropy Decoding. |
| 90 | [`l4-sgm-8dir-stereo-cost-dp`](./tasks/l4-sgm-8dir-stereo-cost-dp/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `fixstars/libSGM` | Semi-Global Matching (SGM) 8-Direction Disparity Scanline Dynamic Programming. |
| 91 | [`l4-signal-sar-backprojection`](./tasks/l4-signal-sar-backprojection/instruction.md) | L4 | Physics, PDE, Signal & Quant | 1× | 90m | `atalNZM/Synthetic-Aperture-Radar-Backprojection-Imager` | Synthetic Aperture Radar (SAR) 2D Time-Domain Backprojection imaging kernel. |
| 92 | [`l4-sinkhorn-log-optimal-transport`](./tasks/l4-sinkhorn-log-optimal-transport/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `jeanfeydy/geomloss` | Multi-iteration stabilized log-domain Sinkhorn optimal transport with implicit squared-Euclidean cost (GeomLoss). |
| 93 | [`l4-soft-dtw-antidiagonal-dp`](./tasks/l4-soft-dtw-antidiagonal-dp/instruction.md) | L4 | Graph, Retrieval & Irregular Systems | 1× | 90m | `Maghoumi/pytorch-softdtw-cuda` | Batched Differentiable Soft-DTW (Dynamic Time Warping) Forward Anti-Diagonal Wavefront DP from NVIDIA H100 SM90 CUDA. |
| 94 | [`l4-spconv-submanifold-3d`](./tasks/l4-spconv-submanifold-3d/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `traveller59/spconv` | 3D Point-Cloud Submanifold Sparse Convolution (3x3x3 = 27 offsets rulebook Gather + Matmul + Scatter-Add) from traveller59/spconv. |
| 95 | [`l4-speculative-tree-verify-attn`](./tasks/l4-speculative-tree-verify-attn/instruction.md) | L4 | LLM & Distributed Systems | 1× | 90m | `flashinfer-ai/flashinfer` | Speculative Decoding Arbitrary Tree-Structured Bitmask Attention from flashinfer-ai/flashinfer. |
| 96 | [`l4-tiny-cuda-nn-hashgrid-enc`](./tasks/l4-tiny-cuda-nn-hashgrid-enc/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `NVlabs/tiny-cuda-nn` | Instant-NGP Multi-Resolution 3D Spatial Hash-Grid Encoding from NVlabs/tiny-cuda-nn. |
| 97 | [`l4-video-llsa-hier-sparse`](./tasks/l4-video-llsa-hier-sparse/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `researchboost/video-llsa-v2` | Two-Level Log-Linear Sparse Attention (Video LLSA v2) for Wan2.1-T2V-1.3B video diffusion activations from NVIDIA H100. |
| 98 | [`l4-video-softmax-splat-warp`](./tasks/l4-video-softmax-splat-warp/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `sniklaus/softmax-splatting` | Occlusion-Aware Optical-Flow Forward Bilinear Softmax Splatting. |
| 99 | [`l4-video-vsa-3d-block-routing`](./tasks/l4-video-vsa-3d-block-routing/instruction.md) | L4 | Vision, 3D & Multimodal | 1× | 90m | `hao-ai-lab/FastVideo` | Video Sparse Attention (VSA) with 3D spatio-temporal (2, 4, 4) cuboid pooling and dynamic Top-K cuboid routing from NVIDIA H100 SM90 CUDA. |
| 100 | [`l4-viterbi-log-crf-beam-decode`](./tasks/l4-viterbi-log-crf-beam-decode/instruction.md) | L4 | Bio, Genomics & Molecular Sci. | 1× | 90m | `nanoporetech/dorado` | Nanopore DNA Basecalling / ASR Log-Space Linear-Chain Sparse-Transition CRF Viterbi Decoder. |
| 101 | [`l5-dcp-context-parallel-lse`](./tasks/l5-dcp-context-parallel-lse/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU Distributed Context-Parallel (CP=4) FlashAttention output and log-sum-exp (LSE) merge over HCCS. |
| 102 | [`l5-dp4-fused-adamw-reducescatter`](./tasks/l5-dp4-fused-adamw-reducescatter/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `pytorch/pytorch` | 4-NPU FSDP/ZeRO-2 fused gradient ReduceScatter + FP32 master-weight decoupled AdamW step + BF16 parameter AllGather. |
| 103 | [`l5-dp4-grad-clip-global-norm`](./tasks/l5-dp4-grad-clip-global-norm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `pytorch/pytorch` | 4-NPU sharded global gradient L2-norm AllReduce, non-finite guard, and fused gradient clipping. |
| 104 | [`l5-ep4-moe-a2a-grouped-gemm`](./tasks/l5-ep4-moe-a2a-grouped-gemm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `deepseek-ai/DeepEP` | 4-NPU Expert-Parallel (EP=4) fused MoE All-to-All dispatch, local grouped expert Gate/Up Cube GEMM + SwiGLU, and weighted combine. |
| 105 | [`l5-ep4-moe-dispatch-combine`](./tasks/l5-ep4-moe-dispatch-combine/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU Expert-Parallel (EP=4) fused MoE All-to-All token dispatch, local expert transform, and weighted All-to-All combine. |
| 106 | [`l5-pp4-halo-3d-stencil-cfd`](./tasks/l5-pp4-halo-3d-stencil-cfd/instruction.md) | L5 | Physics, PDE, Signal & Quant | 4× | 120m | `NVIDIA/multi-gpu-programming-models` | 4-NPU domain-decomposed 3D 27-point periodic stencil with ring HCCS halo exchange for CFD simulation. |
| 107 | [`l5-sp4-mamba2-state-pass`](./tasks/l5-sp4-mamba2-state-pass/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `state-spaces/mamba` | 4-NPU Sequence-Parallel (SP=4) Mamba-2 SSD state prefix scan and local chunk boundary correction. |
| 108 | [`l5-tp4-allgather-gemm-swiglu`](./tasks/l5-tp4-allgather-gemm-swiglu/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU Sequence-to-Tensor-Parallel (TP=4) fused AllGather + Gate/Up projection GEMM + SwiGLU. |
| 109 | [`l5-tp4-fused-moe-ar-norm`](./tasks/l5-tp4-fused-moe-ar-norm/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU Tensor-Parallel (TP=4) fused local Top-K expert reduction + AllReduce + Residual Add + RMSNorm. |
| 110 | [`l5-tp4-gemm-allreduce-rms`](./tasks/l5-tp4-gemm-allreduce-rms/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer & vllm-project/vllm` | 4-NPU Tensor-Parallel (TP=4) fused Linear GEMM + AllReduce + Residual Add + RMSNorm. |
| 111 | [`l5-tp4-gemm-reducescatter-swiglu`](./tasks/l5-tp4-gemm-reducescatter-swiglu/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU TP4/SP4 MC2 fused Cube GEMM + ReduceScatter + local SwiGLU activation. |
| 112 | [`l5-tp4-layernorm-allgather-quant`](./tasks/l5-tp4-layernorm-allgather-quant/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `vllm-project/vllm` | 4-NPU SP-to-TP fused Residual-Add + RMSNorm + dynamic per-token INT8 quantization + compressed INT8 AllGather. |
| 113 | [`l5-tp4-ring-flash-attention`](./tasks/l5-tp4-ring-flash-attention/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `zhuzilin/ring-flash-attention` | 4-NPU Non-Causal Ring FlashAttention operator inspired by zhuzilin/ring-flash-attention onto a 4x Huawei Ascend 910B3 full-mesh HCCS node. |
| 114 | [`l5-tp4-vocab-parallel-cross-entropy`](./tasks/l5-tp4-vocab-parallel-cross-entropy/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `NVIDIA/Megatron-LM` | 4-NPU Tensor-Parallel Vocab-Parallel Cross-Entropy Loss operator inspired by NVIDIA Megatron-LM onto a 4x Huawei Ascend 910B3 full-mesh HCCS node. |
| 115 | [`l5-ulysses-sp4-alltoall-qkv`](./tasks/l5-ulysses-sp4-alltoall-qkv/instruction.md) | L5 | LLM & Distributed Systems | 4× | 120m | `flashinfer-ai/flashinfer` | 4-NPU DeepSpeed-Ulysses Sequence-Parallel (SP=4) fused head/sequence layout pack + AllToAll + unpack + split-half RoPE. |

</details>

---

## Citation

If you use **C2A-Kernel-Bench** in your research or evaluation pipeline, please cite:

```bibtex
@misc{c2a_kernel_bench_2026,
  title  = {C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration},
  author = {C2A-Kernel-Bench Authors},
  year   = {2026},
  url    = {https://github.com/TinyTigerPan/C2A-Kernel-Bench}
}
```
