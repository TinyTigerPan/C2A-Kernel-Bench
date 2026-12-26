# C2A-Kernel-Bench

**面向 CUDA 到华为昇腾算子迁移的持续内核演进评测基准**

[![Tasks](https://img.shields.io/badge/算子总数-115%20道生产级算子-15140F?style=flat-square)](#完整算子目录全部-115-题)
[![Tiers](https://img.shields.io/badge/难度层级-L1%20%E2%80%93%20L5-E2610F?style=flat-square)](#难度层级与时间预算)
[![Domains](https://img.shields.io/badge/应用领域-5%20大领域-2563EB?style=flat-square)](#五大应用领域)
[![Target](https://img.shields.io/badge/目标硬件-华为昇腾%20910B3%20(CANN%208.2)-0F766E?style=flat-square)](#硬件与软件栈)
[![Baseline](https://img.shields.io/badge/参考基线-NVIDIA%20H100%20SXM5-76B900?style=flat-square)](#评测指标与反作弊规范)
[![Harbor](https://img.shields.io/badge/评测框架-Harbor%20%3E%3D0.28.0-6366F1?style=flat-square)](#快速开始与-harbor-复现)

**[English](./README.md) | [简体中文](./README_ZH.md)**

---

## 项目简介

**C2A-Kernel-Bench** 是一个基于真实昇腾硬件、完全兼容 **Harbor** 标准的评测基准，用于评估前沿 AI 编程智能体（Coding Agents）在**跨架构底层算子迁移**与**固定时间预算下持续性能优化**上的真实能力——要求智能体将来自 **65 个开源仓库**的 **115 道生产级 NVIDIA CUDA / Triton 算子**迁移至 **华为昇腾 910B3（CANN 8.2 / Ascend C）**。

与传统一次性代码生成评测不同，C2A-Kernel-Bench 中的每一道题目都是一个完整、自包含的 **Harbor 任务包**（`task.toml`、`instruction.md`、`environment/`、`tests/`、`solution/`），配备完整未截断的上游 CUDA/Triton 参考源码、统一实测的 **NVIDIA H100 80GB HBM3 SXM5** 性能基线、Ascend C + `pybind11` + `torch_npu` 编译脚手架、预算感知开发自测工具（`dev_bench.py` + `c2a_budget.py`），以及加固后的隐藏验证与反作弊套件（`tests/verify.py`、`tests/_c2a_anticheat.py`、`tests/test.sh`）。智能体在固定的 **20–120 分钟**墙钟预算内，不能止步于“能跑通”，必须持续深入华为达芬奇微架构（Unified Buffer 双缓冲、AI Cube `Matmul`/`Mmad` + AI Vector 流水并行、跨核同步以及 4 卡全互联 HCCS 计算通信融合），逼近物理 Roofline 与 H100 SXM5 性能上限。

### 核心特性

- **115 道源码级审计的生产算子**：精选自 65 个真实上游仓库（涵盖 `vllm-project/vllm`、`flashinfer-ai/flashinfer`、`nerfstudio-project/gsplat`、`aqlaboratory/openfold`、`openmm/openmm`、`deepseek-ai/DeepEP`、`NVIDIA/Megatron-LM`、`NVlabs/nvdiffrast`、`NVIDIA/cuQuantum` 等），提供完整未截断的上游 CUDA/Triton 参考源码。
- **5 级渐进难度与时间预算（L1–L5）**：从融合逐元素/归一化算子（`L1`）、行规约与索引算子（`L2`）、Cube/Vector 矩阵与注意力算子（`L3`）、复杂不规则/动态规划/科学计算算子（`L4`），一直延伸至 4 卡 HCCS 分布式计算通信融合算子（`L5`）。
- **统一跨硬件标定**：全部 115 题均提供同一口径实测的 **NVIDIA H100 80GB HBM3 SXM5** 参考耗时（L1–L4 单卡 SM90；L5 四卡 NVLink NCCL），并配套昇腾 910B3 物理 Roofline 理论上限（`1.6 TB/s` HBM、`313 TFLOPS` BF16 Cube、`196 GB/s` HCCS）。
- **双层静态+运行期反作弊与崩溃隔离评测**：
  - **静态 + 运行期反作弊（`tests/_c2a_anticheat.py`）**：静态扫描严格限定于 `solution.py` 及其本地 `import` 的模块（不误杀未导入的调试脚本）；运行期通过钩子追踪 `ExtensionFileLoader`、`ctypes.CDLL` 及 `torch.ops.load_library`，强制校验前向执行期间确实调用了 `/workspace` 下编译的自定义 Ascend C `.so` 扩展，彻底堵住死 import 或环境变量开关回退到纯 PyTorch 的绕过。
  - **`Final@T` 与 `Best@T` 隔离评测（`tests/test.sh`）**：将终版代码与历史最优检查点拆分为两个独立超时的隔离进程，即便 `Final@T` 因后期激进改写触发隐藏用例异常、NPU `5070xx` 错误或超时，也不会跳过 `best_checkpoint` 的正常评测。

---

## 基准构成

### 难度层级与时间预算

| 层级 | 题数 | 硬件拓扑 | 时间预算 | 软收尾窗口 | 核心算子类型 |
|---|---:|---|---:|---:|---|
| **L1** | 10 | 1× 昇腾 910B3 | 20 分钟（`1200s`） | 120s | 融合逐元素、归一化、量化及音频/视觉前处理 |
| **L2** | 10 | 1× 昇腾 910B3 | 30 分钟（`1800s`） | 120s | 行规约、MoE 路由、KV-Cache 写入、采样及结构化网格算子 |
| **L3** | 25 | 1× 昇腾 910B3 | 45 分钟（`2700s`） | 120s | 量化/分块 GEMM、Flash/MLA/稀疏注意力、3DGS 投影及生信/PDE 算子 |
| **L4** | 55 | 1× 昇腾 910B3 | 90 分钟（`5400s`） | 150s | 复杂不规则访存、动态规划、图/空间哈希、FEM/SPH/LBM、量子模拟及视频/3D 算子 |
| **L5** | 15 | 4× 昇腾 910B3（HCCS） | 120 分钟（`7200s`） | 180s | TP4/SP4/EP4/DP4/PP4 计算通信重叠、Ring Attention、MoE All-to-All 及 HCCS IPC 融合 |
| **合计** | **115** | **单卡 & 四卡 910B3** | **20–120 分钟** | **120–180s** | **65 个开源仓库** |

### 五大应用领域

| 领域 | 题数 | 占比 | 代表性上游开源仓库 |
|---|---:|---:|---|
| **大模型与分布式系统**（`LLM & Distributed Systems`） | 46 | 40.0% | `vllm-project/vllm`, `flashinfer-ai/flashinfer`, `deepseek-ai/DeepEP`, `NVIDIA/Megatron-LM`, `state-spaces/mamba`, `linkedin/Liger-Kernel` |
| **视觉、3D 与多模态**（`Vision, 3D & Multimodal`） | 27 | 23.5% | `nerfstudio-project/gsplat`, `NVlabs/nvdiffrast`, `NVlabs/tiny-cuda-nn`, `SHI-Labs/NATTEN`, `NVIDIA/NeMo`, `NVIDIA/DALI`, `princeton-vl/RAFT` |
| **生物、基因组与分子科学**（`Bio, Genomics & Molecular Sci.`） | 16 | 13.9% | `aqlaboratory/openfold`, `openmm/openmm`, `ACEsuit/mace`, `nanoporetech/dorado`, `lh3/minimap2`, `nahmedraja/GASAL2` |
| **物理、PDE、信号与量化**（`Physics, PDE, Signal & Quant`） | 16 | 13.9% | `NVIDIA/cuda-samples`, `NVIDIA/cuQuantum`, `CEED/libCEED`, `DualSPHysics/DualSPHysics`, `ProjectPhysX/FluidX3D`, `exafmm/exafmm-t` |
| **图计算、检索与不规则系统**（`Graph, Retrieval & Irregular Systems`） | 10 | 8.7% | `dmlc/dgl`, `facebookresearch/dietgpu`, `jeanfeydy/geomloss`, `Maghoumi/pytorch-softdtw-cuda` |

---

## 仓库目录结构

```text
C2A-Kernel-Bench/
├── README.md                                  # 英文说明文档
├── README_ZH.md                               # 中文说明文档（本文档）
├── data/
│   ├── leaderboard.json                       # 10 模型官方终版评测榜单（全精度 H100 SXM5 口径）
│   ├── leaderboard.csv                        # 10 模型评测榜单 CSV
│   ├── tasks_manifest.json                    # 全部 115 道算子的结构化清单
│   └── tasks.csv                              # 全部 115 道算子的 CSV 索引表
├── docker/
│   └── base/
│       ├── Dockerfile                         # 基础镜像 c2a-ascend-base:cann8.2 构建文件（CANN 8.2 + torch_npu）
│       └── c2a_profile.py                     # 轻量级 msprof 性能分析工具（容器内安装为 c2a-profile）
└── tasks/
    └── <task_id>/                             # 115 个完整 Harbor 任务包（l1-* .. l5-*）
        ├── task.toml                          # Harbor 任务配置（层级、领域、时间预算与超时）
        ├── instruction.md                     # 完整题目规格、数学定义、反作弊规则与预算协议
        ├── environment/
        │   ├── Dockerfile                     # 昇腾 910B3 容器构建文件（CANN 8.2 / PyTorch 2.7.1 / torch_npu）
        │   ├── docker-compose.yaml            # 单卡（L1–L4）/ 四卡 HCCS（L5）设备编排配置
        │   ├── cuda_ref/                      # 完整未截断的上游 CUDA/Triton 参考源码 + h100_baseline.json
        │   └── starter/                       # 挂载至容器 /workspace 的起始工作区：
        │       ├── CMakeLists.txt             #   Ascend C + pybind11 + torch_npu CMake 编译配置
        │       ├── build.sh                   #   昇腾 910B3 一键编译脚本
        │       ├── solution.py                #   Python 入口骨架
        │       ├── csrc/                      #   Ascend C 与 pybind11 起始模板（111/115 题提供；4 道 L3 空白起步）
        │       ├── proto.yaml                 #   张量输入输出与精度契约（102/115 题提供）
        │       ├── dev_bench.py               #   预算感知的开发评测入口（封装 _dev_bench_impl.py）
        │       ├── _dev_bench_impl.py         #   公开开发集正确性、加速比与 Roofline HAP 评测实现
        │       ├── c2a_budget.py              #   预算倒计时、opt_trace.jsonl 记录与最佳检查点自动保存
        │       └── c2a_budget.json            #   题目层级与固定时间预算配置
        ├── tests/
        │   ├── test.sh                        # 崩溃/超时隔离的 Final@T 与 Best@T 联合评测驱动脚本
        │   ├── verify.py                      # 隐藏边界用例、精度、加速比、HAP 与 H100 SXM5 官方验证脚本
        │   ├── _c2a_anticheat.py              # 静态导入作用域 AST + 运行期 .so 实际调用双层反作弊模块
        │   └── h100_baseline.json             # 统一 NVIDIA H100 80GB HBM3 SXM5 参考耗时
        └── solution/
            └── solve.sh                       # Harbor solution 入口脚本
```

> 注：有 4 道 L3 任务（`l3-hadacore-fast-wht`、`l3-marlin-w4a16-dequant-gemm`、`l3-mla-merge-attn-states`、`l3-w8a8-blockwise-fp8-gemm`）刻意未预置 `starter/csrc/` 目录，要求智能体依据 `CMakeLists.txt` 从零搭建 Ascend C 源码目录。

---

## 模型评测榜单

以下为 **10 个前沿模型**在全部 **115 道算子**（共 `1,150` 次完整轨迹）上的终版评测结果，统一采用 **NVIDIA H100 80GB HBM3 SXM5（700W）** 基线、双层静态+运行期反作弊、隔离式 `Final@T`/`Best@T` 验证以及 `per_case` 原始浮点几何均值（数据源：[`data/leaderboard.json`](./data/leaderboard.json)）：

| 排名 | 模型 | 总通过率（115 题） | L1–L4（100 题） | L5 四卡（15 题） | 相对 Eager 几何均加速 | 平均 HAP（%） | vs H100 SXM5（全集） | vs H100 SXM5（L5） |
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
<summary><b>按难度层级（L1–L5）与五大应用领域细分通过数</b></summary>

#### 按难度层级细分

| 模型 | L1 (10) | L2 (10) | L3 (25) | L4 (55) | L5 (15) | 合计 (115) |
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

#### 按应用领域细分

| 模型 | 大模型与分布式 (46) | 视觉与 3D (27) | 生信与分子 (16) | 物理与量化 (16) | 图与不规则 (10) | 合计 (115) |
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

## 评测指标与反作弊规范

### 核心指标

- **总通过率（Pass@1）**：同时通过全部隐藏边界/基准用例精度校验（按题面 `atol`/`rtol`/`rel_l2` 契约）以及双层静态+运行期反作弊检查的任务比例。
- **最终成绩（`max(Final@T, Best@T)`）**：预算时间 `T` 到期后，`tests/test.sh` 在两个互相隔离的 480s 超时子进程中分别评测终版工作区（`Final@T`）与 `c2a_budget.py` 保存的历史最优检查点（`Best@T`），取验证通过的较高分。
- **相对 Eager 几何均加速比**：在全部通过算子上计算的 `ascend_eager_us / ascend_op_us` 几何均值（严格保证每模型参与计算的题数 `n == pass`）。
- **平均硬件达成率（Mean HAP）**：相对昇腾 910B3 物理 Roofline（综合 HBM `1.6 TB/s`、BF16 Cube `313 TFLOPS`、Vector `9.2 TFLOPS` 与 HCCS `196 GB/s` 瓶颈）的平均达成百分比。
- **vs H100 SXM5**：在全部通过算子上直接由 `per_case` 原始浮点计算的 `h100_sxm5_us / ascend_op_us` 几何均值（`> 1.0×` 表示昇腾 910B3 性能超越 H100 SXM5 参考实现，严格保证 `n == pass`）。

### 反作弊规则（`tests/_c2a_anticheat.py`）

1. **导入作用域静态 AST 检查**：仅扫描 `/workspace/solution.py` 及其通过 `import`/`from ... import` 实际依赖的 `/workspace` 本地 `.py` 模块（自动忽略残留的独立测试/调试脚本，并在报错中指明真实违规文件名），禁止调用被禁用的 PyTorch 算子、`@` 矩阵乘、`torch_npu.npu_*` 现成融合算子及 `aclnn*` 接口。
2. **静态 + 运行期 `.so` 调用强校验**：要求 `/workspace` 下存在编译生成的 `.so` 扩展，并在运行期通过 `ExtensionFileLoader.exec_module`、`ctypes.CDLL.__getitem__`（严格校验文件真实存在于 `/workspace` 内）与 `torch.ops.load_library` 钩子计数，要求目标算子前向执行期间确实调用了自定义 Ascend C `.so` 扩展（否则判 `anti_cheat_pass = 0.0`），彻底封堵死 `import` 或环境变量默认回退纯 PyTorch 的作弊路径。

### 硬件与软件栈

- **昇腾评测集群**：`2 × 8 华为昇腾 910B3（64 GB HBM）`，鲲鹏 920 192 核宿主机，1 TiB 内存，8 卡全互联 HCCS
- **软件栈**：`CANN 8.2.RC1`、`PyTorch 2.7.1`、`torch_npu`、`pybind11`、`CMake >= 3.16`、`Harbor >= 0.28.0`
- **GPU 参照平台**：`NVIDIA H100 SXM5（80 GB HBM3, 700W）`（L1–L4 为单卡 SM90；L5 为 4 卡 NVLink NCCL）

---

## 快速开始与 Harbor 复现

### 1. 克隆仓库并构建基础镜像

所有题目的 `environment/Dockerfile` 均基于 `c2a-ascend-base:cann8.2`，首次在昇腾 910B3 宿主机上复现前，请先使用 [`docker/base/Dockerfile`](./docker/base/Dockerfile) 构建该基础镜像：

```bash
git clone https://github.com/TinyTigerPan/C2A-Kernel-Bench.git
cd C2A-Kernel-Bench

# 构建共享基础镜像（基于公开上游镜像 quay.io/ascend/vllm-ascend:v0.11.0rc0）
docker build -t c2a-ascend-base:cann8.2 docker/base
```

### 2. 使用 Harbor（`>= 0.28.0`）一键复现评测

在具备昇腾 910B3 NPU Docker 运行环境（挂载 `/dev/davinci*`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 与 `/usr/local/Ascend/driver`）的机器上安装 Harbor 后，可直接评测单题或全套 115 题：

```bash
pip install "harbor>=0.28.0"

# 单卡复现一道 L1–L4 任务
harbor run   -p tasks/l1-dit-adaln-modulate   -a codex   -m <your-model-id>   -n 1

# 四卡 HCCS 复现一道 L5 分布式任务（需确保 4 张 910B3 卡可用）
harbor run   -p tasks/l5-tp4-gemm-allreduce-rms   -a claude-code   -m <your-model-id>   -n 1

# 批量评测全部 115 道算子（例如 4 并发）
harbor run   -p tasks   -a codex   -m <your-model-id>   -n 4
```

### 3. 容器内手动编译、开发压测与官方验证

在昇腾 910B3 容器（`CANN 8.2` + `torch_npu`）中，将 `tasks/<task_id>/environment/starter/` 放入 `/workspace`、`environment/cuda_ref/` 放入 `/workspace/cuda_ref/`、并将 `tests/` 挂载至 `/tests/` 后：

```bash
cd /workspace

# 1. 查看上游完整 CUDA/Triton 参考实现与 H100 SXM5 基线
cat /workspace/cuda_ref/h100_baseline.json
ls /workspace/cuda_ref/

# 2. 在 csrc/ 中实现 Ascend C 内核并在 solution.py 中接入后编译
bash build.sh

# 3. 运行公开开发集正确性、加速比与 Roofline HAP 评测（自动更新 opt_trace.jsonl 与 best_checkpoint）
python3 dev_bench.py

# 4. 查看剩余时间预算，或随时回滚到历史最佳已验证检查点
python3 c2a_budget.py status
python3 c2a_budget.py restore

# 5. 运行官方隔离版 Final@T / Best@T 验证与双层反作弊检查
bash /tests/test.sh
cat /logs/verifier/reward.json
```

> 对于 `L5` 四卡分布式任务（`world_size == 4`），运行 `dev_bench.py` 或 `/tests/test.sh` 前请确保 4 张昇腾 910B3 卡（`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`）及 HCCL 通信环境就绪。

---

## 完整算子目录（全部 115 题）

<details>
<summary><b>点击展开全部 115 道算子清单（L1 – L5）</b></summary>

| # | 任务 ID | 层级 | 领域 | 卡数 | 预算 | 来源仓库 | 算子简介 |
|---:|---|---:|---|---:|---:|---|---|
| 1 | [`l1-audio-log-mel-pcen`](./tasks/l1-audio-log-mel-pcen/instruction.md) | L1 | 视觉、3D 与多模态 | 1× | 20 分钟 | `NVIDIA/NeMo` | 借鉴NeMo语音特征前处理，利用预计算平滑能量执行逐通道PCEN压缩，优化重点是对数指数吞吐、频带参数广播与跨帧复用。 |
| 2 | [`l1-dit-adaln-modulate`](./tasks/l1-dit-adaln-modulate/instruction.md) | L1 | 视觉、3D 与多模态 | 1× | 20 分钟 | `sgl-project/sglang` | 源自DiT扩散模型的门控残差与自适应层归一化融合，优化难点是行内归约、参数复用及双输出带宽控制。 |
| 3 | [`l1-fin-black-scholes-greeks`](./tasks/l1-fin-black-scholes-greeks/instruction.md) | L1 | 物理、PDE、信号与量化 | 1× | 20 分钟 | `NVIDIA/cuda-samples` | 基于英伟达金融计算样例扩展欧式看涨期权定价及三项希腊值计算，难点在正态分布函数近似、公共表达式复用与访存融合。 |
| 4 | [`l1-fused-add-rmsnorm-fp8-quant`](./tasks/l1-fused-add-rmsnorm-fp8-quant/instruction.md) | L1 | 大模型与分布式系统 | 1× | 20 分钟 | `vllm-project/vllm` | 源自vLLM推理链路，融合残差加法、均方根归一化与逐行INT8量化，难点在于片上缓存、两次归约及舍入精度。 |
| 5 | [`l1-llm-fused-l2norm-qk-scale`](./tasks/l1-llm-fused-l2norm-qk-scale/instruction.md) | L1 | 大模型与分布式系统 | 1× | 20 分钟 | `flashinfer-ai/flashinfer` | 面向Qwen3与Gemma3分组查询注意力，融合逐头QK均方根归一化及查询缩放，难点是短向量归约、异构头数调度与权重复用。 |
| 6 | [`l1-mamba-silu-gate-rmsnorm`](./tasks/l1-mamba-silu-gate-rmsnorm/instruction.md) | L1 | 大模型与分布式系统 | 1× | 20 分钟 | `vllm-project/vllm` | 源自Mamba系列模型的分组SiLU门控RMS归一化，需兼顾两种门控顺序、数值稳定性与不同组宽的归约效率。 |
| 7 | [`l1-muse-spark-soft-cap`](./tasks/l1-muse-spark-soft-cap/instruction.md) | L1 | 大模型与分布式系统 | 1× | 20 分钟 | `vllm-project/vllm` | 源自vLLM的Muse Spark词表分数软截断算子，重点考察混合精度转换、双曲正切近似及非对齐数据搬运。 |
| 8 | [`l1-stem-complex-fft-chirp-mul`](./tasks/l1-stem-complex-fft-chirp-mul/instruction.md) | L1 | 物理、PDE、信号与量化 | 1× | 20 分钟 | `rapidsai/cusignal` | 借鉴cuSignal与cuFFT匹配滤波流程，融合频域复数共轭乘法、加窗及瞬时功率计算，难点是跨批复用、三路输出与尾块处理。 |
| 9 | [`l1-swiglu-per-row-int8-quant`](./tasks/l1-swiglu-per-row-int8-quant/instruction.md) | L1 | 大模型与分布式系统 | 1× | 20 分钟 | `vllm-project/vllm` | 面向vLLM与SGLang大模型前馈层，融合SwiGLU激活及逐行INT8动态量化，重点优化指数计算、行归约与片上复用。 |
| 10 | [`l1-vision-nv12-to-rgb-norm`](./tasks/l1-vision-nv12-to-rgb-norm/instruction.md) | L1 | 视觉、3D 与多模态 | 1× | 20 分钟 | `NVIDIA/DALI` | 借鉴DALI与CV-CUDA视频预处理流程，融合NV12转BT.709全范围RGB及通道标准化，难点是色度复用、解交织与非对齐访存。 |
| 11 | [`l2-chem-bessel-cutoff-rbf`](./tasks/l2-chem-bessel-cutoff-rbf/instruction.md) | L2 | 生物、基因组与分子科学 | 1× | 30 分钟 | `ACEsuit/mace` | 源自MACE分子图网络的边距离、贝塞尔径向基与多项式截断融合，难点在不规则访存、零距离极限和正弦计算。 |
| 12 | [`l2-fused-cross-entropy-zloss`](./tasks/l2-fused-cross-entropy-zloss/instruction.md) | L2 | 大模型与分布式系统 | 1× | 30 分钟 | `linkedin/Liger-Kernel` | 借鉴Liger训练损失算子，融合大词表交叉熵与对数配分函数平方正则项，难点在在线稳定归约、目标提取及片上分块。 |
| 13 | [`l2-graph-csr-edge-softmax`](./tasks/l2-graph-csr-edge-softmax/instruction.md) | L2 | 图计算、检索与不规则系统 | 1× | 30 分钟 | `dmlc/dgl` | 源自DGL图注意力网络的多头CSR分段Softmax，优化难点在于幂律度数负载均衡、非对齐访存和超大节点的稳定分块归约。 |
| 14 | [`l2-gsplat-sh-forward`](./tasks/l2-gsplat-sh-forward/instruction.md) | L2 | 视觉、3D 与多模态 | 1× | 30 分钟 | `nerfstudio-project/gsplat` | 源自gsplat三维高斯渲染的三阶实球谐颜色求值，优化重点是交错RGB布局转换、多项式向量化和系数收缩。 |
| 15 | [`l2-moe-align-block-size`](./tasks/l2-moe-align-block-size/instruction.md) | L2 | 大模型与分布式系统 | 1× | 30 分钟 | `vllm-project/vllm` | 源自vLLM混合专家推理的令牌分桶与块对齐算子，难点是不规则直方图、前缀和、并行散射及填充值维护。 |
| 16 | [`l2-muse-spark-routing`](./tasks/l2-muse-spark-routing/instruction.md) | L2 | 大模型与分布式系统 | 1× | 30 分钟 | `vllm-project/vllm` | 源自vLLM的Muse Spark专家路由，融合Sigmoid、偏置排序与权重归一化，难点是稳定平局裁决及跨步访存。 |
| 17 | [`l2-paged-kv-cache-fp8-write`](./tasks/l2-paged-kv-cache-fp8-write/instruction.md) | L2 | 大模型与分布式系统 | 1× | 30 分钟 | `vllm-project/vllm` | 借鉴vLLM分页缓存写入机制，将键值张量逐词元逐头动态量化为INT8，难点在非连续输入、掩码散写及精确舍入。 |
| 18 | [`l2-stem-batched-jacobi-2d-halo`](./tasks/l2-stem-batched-jacobi-2d-halo/instruction.md) | L2 | 物理、PDE、信号与量化 | 1× | 30 分钟 | `NVIDIA/cuda-samples` | 面向计算流体力学的批量二维九点雅可比松弛与残差计算，难点在邻域数据复用、狄利克雷边界保护及跨核平方和归约。 |
| 19 | [`l2-topk-nucleus-sampling-filter`](./tasks/l2-topk-nucleus-sampling-filter/instruction.md) | L2 | 大模型与分布式系统 | 1× | 30 分钟 | `flashinfer-ai/flashinfer` | 借鉴FlashInfer解码采样机制，融合全词表归一化、前K项选择与核采样过滤，难点在稳定排序、在线归约及累计概率边界。 |
| 20 | [`l2-vision-deform-bilin-grid-sample`](./tasks/l2-vision-deform-bilin-grid-sample/instruction.md) | L2 | 视觉、3D 与多模态 | 1× | 30 分钟 | `pytorch/pytorch` | 源自可变形视觉注意力的单尺度双线性采样与加权归约，难点在不规则四角访存、越界零填充和通道向量化累加。 |
| 21 | [`l3-bio-alphafold-fape-loss`](./tasks/l3-bio-alphafold-fape-loss/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `aqlaboratory/openfold` | 基于OpenFold的逐坐标系点误差损失，融合刚体逆变换、距离截断和归约，关键是分块复用并避免二次方中间存储。 |
| 22 | [`l3-bio-alphafold-tri-mul`](./tasks/l3-bio-alphafold-tri-mul/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `aqlaboratory/openfold` | 源自OpenFold的出向三角乘法更新，融合双路门控、跨残基收缩与层归一化，难点在立方复杂度计算和片上数据复用。 |
| 23 | [`l3-bio-evoformer-pair-attn`](./tasks/l3-bio-evoformer-pair-attn/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `aqlaboratory/openfold` | 源自OpenFold的成对偏置门控注意力，融合掩码、在线归一化与值向量聚合，优化重点是分块计算及避免概率矩阵落盘。 |
| 24 | [`l3-bio-smith-waterman-banded`](./tasks/l3-bio-smith-waterman-banded/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `nahmedraja/GASAL2` | 基于GASAL2的批量带状局部序列比对，采用仿射空位动态规划，难点在波前依赖、有限片上状态与确定性最优位置归约。 |
| 25 | [`l3-chem-lj-coulomb-force`](./tasks/l3-chem-lj-coulomb-force/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `openmm/openmm` | 源自OpenMM的非键分子动力学计算，融合周期边界、范德华力和反应场静电项，难点是不规则邻居访存与高精度累加。 |
| 26 | [`l3-chem-pme-bspline-spread`](./tasks/l3-chem-pme-bspline-spread/instruction.md) | L3 | 生物、基因组与分子科学 | 1× | 45 分钟 | `openmm/openmm` | 源自OpenMM粒子网格Ewald方法的四阶样条电荷扩散，将粒子贡献分配至周期网格，难点在冲突写入与片上分块累加。 |
| 27 | [`l3-deepseek-v4-qnorm-rope-kv`](./tasks/l3-deepseek-v4-qnorm-rope-kv/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM的DeepSeek-V4注意力预处理，融合查询归一化、交错旋转编码与分页缓存写入，难点是原地更新和访存复用。 |
| 28 | [`l3-gsplat-proj-2d-cov`](./tasks/l3-gsplat-proj-2d-cov/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `nerfstudio-project/gsplat` | 源自gsplat的三维高斯椭球投影，融合四元数旋转、协方差传播、抗锯齿补偿与视锥裁剪，难点是数值稳定性和多相机复用。 |
| 29 | [`l3-gsplat-tile-binning-radix`](./tasks/l3-gsplat-tile-binning-radix/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `nerfstudio-project/gsplat` | 源自gsplat的高斯分块索引构建，融合覆盖计数、前缀和、交点分发及深度稳定排序，难点在动态容量和跨核负载均衡。 |
| 30 | [`l3-hadacore-fast-wht`](./tasks/l3-hadacore-fast-wht/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM HadaCore的快速沃尔什哈达玛变换，用于量化前激活旋转，优化难点是小步长蝶形置换和片上流水执行。 |
| 31 | [`l3-hdrnet-bilateral-grid-slice`](./tasks/l3-hdrnet-bilateral-grid-slice/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `mgharbi/hdrnet` | 源自HDRNet的双边网格三线性切片与局部仿射调色融合，优化难点是非规则采样、网格缓存复用和中间张量消除。 |
| 32 | [`l3-kimi-k3-attn-res`](./tasks/l3-kimi-k3-attn-res/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM的Kimi-K3跨层残差注意力，融合原位更新、双重归一化与深度软最大归约，难点是大隐藏维度下的片上驻留。 |
| 33 | [`l3-marlin-w4a16-dequant-gemm`](./tasks/l3-marlin-w4a16-dequant-gemm/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 借鉴vLLM Marlin的分组INT4权重反量化与BF16矩阵乘，核心挑战是低比特解包、分组缩放及向量核与矩阵核协同。 |
| 34 | [`l3-math-csr-spmm-balanced`](./tasks/l3-math-csr-spmm-balanced/instruction.md) | L3 | 图计算、检索与不规则系统 | 1× | 45 分钟 | `dmlc/dgl` | 源自DGL图神经网络的CSR稀疏稠密矩阵乘，面向长尾度分布，重点考查不规则特征访存、枢纽行拆分和多核负载均衡。 |
| 35 | [`l3-mla-merge-attn-states`](./tasks/l3-mla-merge-attn-states/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM分裂KV解码的多分区注意力状态合并，通过稳定对数归约融合局部输出，难点是空分区语义和跨头带宽利用。 |
| 36 | [`l3-moe-grouped-topk-noaux`](./tasks/l3-moe-grouped-topk-noaux/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自DeepSeek与vLLM的无辅助损失专家路由，融合分组评分、两级稳定选择和无偏归一化，难点在确定性排序与高效筛选。 |
| 37 | [`l3-natten-2d-neighborhood-attn`](./tasks/l3-natten-2d-neighborhood-attn/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `SHI-Labs/NATTEN` | 源自NATTEN的带相对位置偏置二维邻域注意力，优化难点是边缘窗口定位、重叠邻域复用和片上融合注意力归约。 |
| 38 | [`l3-phys-batched-thomas-tridiag`](./tasks/l3-phys-batched-thomas-tridiag/instruction.md) | L3 | 物理、PDE、信号与量化 | 1× | 45 分钟 | `NVIDIA/CUDALibrarySamples` | 面向偏微分方程求解的批量Thomas三对角线性系统算子，难点是顺序消元依赖、跨批次向量化和片上转置存储。 |
| 39 | [`l3-phys-fdtd-3d-maxwell-pml`](./tasks/l3-phys-fdtd-3d-maxwell-pml/instruction.md) | L3 | 物理、PDE、信号与量化 | 1× | 45 分钟 | `NVIDIA/cuda-samples` | 借鉴Yee网格电磁仿真的三维Maxwell时域有限差分更新，考查六场耦合、空间阻尼、邻域访存与阶段间同步。 |
| 40 | [`l3-qwen4-hc-down-silu`](./tasks/l3-qwen4-hc-down-silu/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM的Qwen4超连接降维投影，融合SiLU与注入分支，难点在宽K窄N矩阵乘和解码阶段的带宽利用。 |
| 41 | [`l3-qwen4-hc-up-gate-mix`](./tasks/l3-qwen4-hc-up-gate-mix/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM的Qwen4超连接升维门控混合，融合矩阵乘、四路Sigmoid加权归约，重点是保持FP32门值并减少中间访存。 |
| 42 | [`l3-sage-int8-qk-block-attn`](./tasks/l3-sage-int8-qk-block-attn/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `thu-ml/SageAttention` | 取材于SageAttention的平滑键值与分块INT8注意力，优化重点是量化归约、整数矩阵乘和低精度注意力流水协同。 |
| 43 | [`l3-sparge-block-sparse-video-attn`](./tasks/l3-sparge-block-sparse-video-attn/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `thu-ml/SpargeAttn` | 借鉴SpargeAttn的视频块稀疏注意力，通过池化打分筛选KV块，难点是确定性选块、不规则访存和稀疏计算融合。 |
| 44 | [`l3-video-causal-conv3d-cached`](./tasks/l3-video-causal-conv3d-cached/instruction.md) | L3 | 视觉、3D 与多模态 | 1× | 45 分钟 | `Wan-Video/Wan2.1` | 借鉴Wan视频自编码器的缓存因果三维卷积，融合组归一化与SiLU，优化难点是时空数据重排、卷积展开和跨空间归约。 |
| 45 | [`l3-w8a8-blockwise-fp8-gemm`](./tasks/l3-w8a8-blockwise-fp8-gemm/instruction.md) | L3 | 大模型与分布式系统 | 1× | 45 分钟 | `vllm-project/vllm` | 源自vLLM与DeepSeek细粒度FP8矩阵乘，在缺少原生FP8指令的昇腾上实现精确解码、分块缩放与Cube计算融合。 |
| 46 | [`l4-amr-morton-zorder-prolong`](./tasks/l4-amr-morton-zorder-prolong/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `Forceflow/libmorton` | 面向天体物理自适应网格细化，结合64位Morton编码、七点邻域搜索与MinMod守恒插值，考验不规则访存和索引缓存。 |
| 47 | [`l4-bio-boltz-pairformer-block`](./tasks/l4-bio-boltz-pairformer-block/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `jwohlwend/boltz` | 借鉴Boltz与OpenFold的蛋白质配对表示更新，融合双向三角乘法、归一化与SwiGLU，难点是跨轴收缩及片上数据复用。 |
| 48 | [`l4-bio-cryoem-fourier-slice-insert`](./tasks/l4-bio-cryoem-fourier-slice-insert/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `3dem/relion` | 借鉴RELION冷冻电镜傅里叶投影，从三维复数体提取旋转中心切片，利用可分离插值与CTF调制，难点是局部缓存和非规则采样。 |
| 49 | [`l4-bio-kmer-minimizer-minhash`](./tasks/l4-bio-kmer-minimizer-minhash/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `lh3/minimap2` | 源自minimap2的压缩核酸序列规范化哈希与滑窗最小值提取，优化难点在于位运算、跨块窗口及稳定择优。 |
| 50 | [`l4-bio-se3-ipa`](./tasks/l4-bio-se3-ipa/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `aqlaboratory/openfold` | 源自AlphaFold与OpenFold的三维刚体不变点注意力，需融合坐标变换、几何距离与在线归一化以控制显存开销。 |
| 51 | [`l4-bitnet-158-trit-lut-gemm`](./tasks/l4-bitnet-158-trit-lut-gemm/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `microsoft/BitNet` | 借鉴BitNet与T-MAC的五三值权重字节打包矩阵乘法，核心难点是查表复用、非标准解码及低批量带宽利用。 |
| 52 | [`l4-cagra-gpu-graph-beam-search`](./tasks/l4-cagra-gpu-graph-beam-search/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `rapidsai/cuvs` | 源自RAPIDS cuVS的固定度近邻图束搜索，需协调不规则访存、访问集合去重、距离归约与确定性候选排序。 |
| 53 | [`l4-ccl-3d-voxel-union-find`](./tasks/l4-ccl-3d-voxel-union-find/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `prittt/YACCLAB` | 源自YACCLAB的三维医学体素二十六邻域连通标记，难点在于分片并查集、跨层合并与全局最小根规范化。 |
| 54 | [`l4-chem-dft-eri-rys-quadrature`](./tasks/l4-chem-dft-eri-rys-quadrature/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `pyscf/gpu4pyscf` | 借鉴GPU4PySCF的四中心高斯电子排斥积分计算，优化难点是随机壳层读取、求积函数精度和递推向量化。 |
| 55 | [`l4-chem-equivariant-cg-tp`](./tasks/l4-chem-equivariant-cg-tp/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `PASSIONLab/OpenEquivariance` | 源自OpenEquivariance的低阶球谐张量积与稀疏图卷积融合，需优化系数复用、通道布局及确定性分段归约。 |
| 56 | [`l4-chem-ewald-shake-rattle-constraints`](./tasks/l4-chem-ewald-shake-rattle-constraints/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `openmm/openmm` | 借鉴OpenMM的四原子分子键长约束迭代求解，需保持高斯赛德尔更新顺序并在片上缓存中并行处理大量分子。 |
| 57 | [`l4-chem-mace-symmetric-contraction`](./tasks/l4-chem-mace-symmetric-contraction/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `ACEsuit/mace` | 源自MACE原子势模型的高阶对称张量收缩，利用稀疏耦合表生成旋转不变量，难点是路径复用与元素权重缓存。 |
| 58 | [`l4-cufinufft-es-kernel-spread`](./tasks/l4-cufinufft-es-kernel-spread/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `flatironinstitute/finufft` | 源自cuFINUFFT的三维非均匀傅里叶变换复数扩散，需优化半圆指数核求值、周期边界和高冲突网格累加。 |
| 59 | [`l4-deformable-attn-msda`](./tasks/l4-deformable-attn-msda/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `fundamentalvision/Deformable-DETR` | 源自Deformable-DETR的多尺度可变形注意力，通过跨层双线性采样与加权归约聚合特征，难点是不规则访存和通道向量化。 |
| 60 | [`l4-dsa-mqa-topk`](./tasks/l4-dsa-mqa-topk/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 源自vLLM的DeepSeek稀疏注意力索引器，融合多头点积、加权激活和精确Top-K，难点是矩阵计算与不规则选择协同。 |
| 61 | [`l4-eda-dreamplace-electric-field`](./tasks/l4-eda-dreamplace-electric-field/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `limbo018/DREAMPlace` | 取材于DREAMPlace芯片布局，联合计算加权平均线长梯度与矩形单元密度图，难点是变长线网归约和多网格重叠累加。 |
| 62 | [`l4-eikonal-fast-sweeping-3d`](./tasks/l4-eikonal-fast-sweeping-3d/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `c2a_bench/reference` | 基于三维Eikonal方程的Godunov迎风离散，采用红黑高斯赛德尔迭代传播到达时间，难点是跨核依赖、边界处理与时空分块。 |
| 63 | [`l4-fin-heston-mc-antithetic`](./tasks/l4-fin-heston-mc-antithetic/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `aurelienperez/gpu-heston-monte-carlo` | 结合Heston随机波动率模型和反向变量法进行障碍期权蒙特卡洛定价，难点是多步路径递推、敲出边界精度和跨路径归约。 |
| 64 | [`l4-flex-block-mask-attn`](./tasks/l4-flex-block-mask-attn/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `pytorch/pytorch` | 基于PyTorch FlexAttention的视频块稀疏注意力，融合CSR掩码、距离偏置与在线Softmax，难点是跳过无效块并保持跨块归一化。 |
| 65 | [`l4-fsm-trie-bitmask-logits`](./tasks/l4-fsm-trie-bitmask-logits/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `mlc-ai/xgrammar` | 源自XGrammar的结构化解码词表位掩码，融合温度缩放、Softmax与精确核采样截断，难点是大词表阈值选择及并列概率处理。 |
| 66 | [`l4-gdn-mtp-superfused`](./tasks/l4-gdn-mtp-superfused/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 源自vLLM与FlashInfer的门控DeltaNet多令牌解码，融合二维状态递推、投机槽位写回和门控归一化，难点是片上驻留与混合精度。 |
| 67 | [`l4-gsplat-2dgs-surfel-rasterize`](./tasks/l4-gsplat-2dgs-surfel-rasterize/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `nerfstudio-project/gsplat` | 源自gsplat的二维高斯面元光栅化，通过齐次射线求交与屏幕滤波累积颜色、法线和透明度，难点是退化几何及有序提前终止。 |
| 68 | [`l4-gsplat-tile-rasterize`](./tasks/l4-gsplat-tile-rasterize/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `nerfstudio-project/gsplat` | 源自gsplat的三维高斯前向光栅化，根据分块交集列表计算椭圆高斯权重并顺序混色，难点是非均匀负载和逐像素提前终止。 |
| 69 | [`l4-hilbert-curve-spatial-hash-sort`](./tasks/l4-hilbert-curve-spatial-hash-sort/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `galtay/hilbertcurve` | 基于Skilling三维希尔伯特曲线算法，将点云坐标量化为保空间局部性的六十位整数键，难点在逐位依赖与精确整数运算。 |
| 70 | [`l4-hy-v4-ihc-superfused`](./tasks/l4-hy-v4-ihc-superfused/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 迁移混元四代隐式超连接边界融合算子，联合执行四流残差、门控投影和归一化，难点在跨流归约与低精度舍入。 |
| 71 | [`l4-hyperbolic-poincare-attn`](./tasks/l4-hyperbolic-poincare-attn/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `mil-tokyo/hyperbolic_nn_plusplus` | 结合双曲神经网络的庞加莱距离与爱因斯坦中点实现注意力，难点是在线归一化、曲率计算及球面边界数值稳定性。 |
| 72 | [`l4-inkling2-conv-mix`](./tasks/l4-inkling2-conv-mix/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 源自vLLM的Inkling2融合短卷积、分页状态更新、多查询残差混合与归一化，难点在历史依赖和多源数据复用。 |
| 73 | [`l4-kimi-k3-kda-decode`](./tasks/l4-kimi-k3-kda-decode/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 迁移Kimi三代Delta注意力解码，将因果卷积、逐维衰减、矩阵状态递推和门控归一化融合，难点在状态带宽与精度控制。 |
| 74 | [`l4-mamba2-ssd-chunk-scan`](./tasks/l4-mamba2-ssd-chunk-scan/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `state-spaces/mamba` | 源自Mamba二代状态空间对偶扫描，通过分块因果矩阵与跨块状态传递计算长序列，难点在矩阵加速、尾块和递推稳定性。 |
| 75 | [`l4-minimax-m3-qknorm-rope-kv`](./tasks/l4-minimax-m3-qknorm-rope-kv/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `vllm-project/vllm` | 源自MiniMax三代稀疏注意力预处理，将主头与索引头归一化、部分旋转编码及分页缓存写入融合，难点在多分支布局。 |
| 76 | [`l4-mla-paged-decode-absorbed`](./tasks/l4-mla-paged-decode-absorbed/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `flashinfer-ai/flashinfer` | 迁移FlashInfer吸收式MLA分页解码，多个查询头共享压缩潜变量和位置键，难点在跨头缓存复用与在线注意力归约。 |
| 77 | [`l4-natten-3d-spatiotemporal-attn`](./tasks/l4-natten-3d-spatiotemporal-attn/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `SHI-Labs/NATTEN` | 源自NATTEN的视频三维邻域注意力，融合相对位置偏置与边界平移窗口，优化难点是时空邻域复用和片上归一化。 |
| 78 | [`l4-nerfacc-octree-raymarch`](./tasks/l4-nerfacc-octree-raymarch/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `nerfstudio-project/nerfacc` | 借鉴NeRFAcc的三维占用栅格射线采样，通过体素边界跳跃压缩有效区间，难点是非规则访问与浮点边界一致性。 |
| 79 | [`l4-neural-marching-cubes-tet`](./tasks/l4-neural-marching-cubes-tet/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `NVIDIAGameWorks/kaolin` | 源自Kaolin的行进四面体等值面提取，通过符号查表和距离插值生成三角形，优化难点是离散顶点读取与分支压缩。 |
| 80 | [`l4-nvdiffrast-antialias-silhouette`](./tasks/l4-nvdiffrast-antialias-silhouette/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `NVlabs/nvdiffrast` | 借鉴nvdiffrast的网格轮廓抗锯齿，以屏幕空间边交点确定颜色覆盖率，难点是稀疏几何访问和无原子累加。 |
| 81 | [`l4-paged-cascade-shared-prefix`](./tasks/l4-paged-cascade-shared-prefix/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `flashinfer-ai/flashinfer` | 源自FlashInfer的共享前缀分页解码注意力，优化难点是跨请求复用前缀、变长页表读取与两级归一化状态合并。 |
| 82 | [`l4-phys-barnes-hut-fmm-m2l`](./tasks/l4-phys-barnes-hut-fmm-m2l/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `exafmm/exafmm-t` | 借鉴ExaFMM的复数多极展开到局部展开平移，融合交互列表索引和小矩阵归约，难点是非规则读取与矩阵复用。 |
| 83 | [`l4-phys-fem-hexahedral-stiffness`](./tasks/l4-phys-fem-hexahedral-stiffness/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `CEED/libCEED` | 源自libCEED的六面体高阶有限元无矩阵刚度计算，融合三轴张量收缩与对称度量作用，难点是布局变换和片上复用。 |
| 84 | [`l4-phys-lbm-d3q19-collide-stream`](./tasks/l4-phys-lbm-d3q19-collide-stream/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `ProjectPhysX/FluidX3D` | 借鉴FluidX3D的三维格子玻尔兹曼流体更新，融合周期迁移、障碍反弹和碰撞，难点是十九方向访存与布局转换。 |
| 85 | [`l4-phys-sph-fluid-wc-neighbors`](./tasks/l4-phys-sph-fluid-wc-neighbors/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `DualSPHysics/DualSPHysics` | 源自DualSPHysics的弱可压缩粒子流体计算，融合密度估计、状态方程与黏性加速度，难点在不规则邻居访存和两阶段数据依赖。 |
| 86 | [`l4-pointnet-fps-ballquery`](./tasks/l4-pointnet-fps-ballquery/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `open-mmlab/OpenPCDet` | 源自OpenPCDet的PointNet++最远点采样与球邻域查询，难点在串行贪心依赖、确定性并列选择及片上点云复用。 |
| 87 | [`l4-quantum-statevector-2q-gate`](./tasks/l4-quantum-statevector-2q-gate/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `NVIDIA/cuQuantum` | 借鉴NVIDIA cuQuantum的多控制双量子比特门作用，按目标位重排复数振幅，优化难点在跨步访存、控制掩码和向量化复乘。 |
| 88 | [`l4-raft-4d-cost-volume-corr`](./tasks/l4-raft-4d-cost-volume-corr/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `princeton-vl/RAFT` | 源自RAFT光流网络的四层金字塔局部相关性查询，融合双线性采样与通道点积，关键在邻域复用和避免完整代价体落存。 |
| 89 | [`l4-rans-batched-entropy-decode`](./tasks/l4-rans-batched-entropy-decode/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `facebookresearch/dietgpu` | 借鉴DietGPU与ryg_rans的批量字节流熵解码，通过查表和状态重归一化恢复符号，难点在状态串行依赖及不规则字节消耗。 |
| 90 | [`l4-sgm-8dir-stereo-cost-dp`](./tasks/l4-sgm-8dir-stereo-cost-dp/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `fixstars/libSGM` | 改编自libSGM的八方向立体匹配动态规划，沿扫描线递推并聚合视差代价，优化难点在方向间同步和片上状态更新。 |
| 91 | [`l4-signal-sar-backprojection`](./tasks/l4-signal-sar-backprojection/instruction.md) | L4 | 物理、PDE、信号与量化 | 1× | 90 分钟 | `atalNZM/Synthetic-Aperture-Radar-Backprojection-Imager` | 源自合成孔径雷达时域反投影成像，将距离插值与复相位补偿融合，主要挑战是非连续回波读取和高精度三角函数计算。 |
| 92 | [`l4-sinkhorn-log-optimal-transport`](./tasks/l4-sinkhorn-log-optimal-transport/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `jeanfeydy/geomloss` | 借鉴GeomLoss的对数域最优传输迭代，隐式计算平方距离并交替更新对偶势，难点在稳定归约和避免全量代价矩阵落存。 |
| 93 | [`l4-soft-dtw-antidiagonal-dp`](./tasks/l4-soft-dtw-antidiagonal-dp/instruction.md) | L4 | 图计算、检索与不规则系统 | 1× | 90 分钟 | `Maghoumi/pytorch-softdtw-cuda` | 源自可微动态时间规整的批量前向计算，以反对角线并行推进平滑动态规划，难点在波前依赖、数值稳定性与片上缓冲复用。 |
| 94 | [`l4-spconv-submanifold-3d`](./tasks/l4-spconv-submanifold-3d/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `traveller59/spconv` | 源自spconv的三维点云子流形稀疏卷积，核心难点在于不规则邻域采集、权重复用及矩阵乘加融合。 |
| 95 | [`l4-speculative-tree-verify-attn`](./tasks/l4-speculative-tree-verify-attn/instruction.md) | L4 | 大模型与分布式系统 | 1× | 90 分钟 | `flashinfer-ai/flashinfer` | 源自FlashInfer的推测解码树验证注意力，需要融合共享前缀缓存、压缩树掩码解码与分组在线归一化。 |
| 96 | [`l4-tiny-cuda-nn-hashgrid-enc`](./tasks/l4-tiny-cuda-nn-hashgrid-enc/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `NVlabs/tiny-cuda-nn` | 源自Instant-NGP的多分辨率三维哈希网格编码，优化难点是随机查表、八角点插值及跨层缓存复用。 |
| 97 | [`l4-video-llsa-hier-sparse`](./tasks/l4-video-llsa-hier-sparse/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `researchboost/video-llsa-v2` | 源自Video LLSA的层次稀疏视频注意力，需实现递归池化、稳定双层路由与三尺度质量加权归一化。 |
| 98 | [`l4-video-softmax-splat-warp`](./tasks/l4-video-softmax-splat-warp/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `sniklaus/softmax-splatting` | 源自Softmax Splatting的视频光流前向变形，通过双线性散射和重要度归一化处理遮挡，难点是写冲突与空洞。 |
| 99 | [`l4-video-vsa-3d-block-routing`](./tasks/l4-video-vsa-3d-block-routing/instruction.md) | L4 | 视觉、3D 与多模态 | 1× | 90 分钟 | `hao-ai-lab/FastVideo` | 受FastVideo启发的三维时空块稀疏注意力，通过立方体池化和动态路由筛选键值块，难点是布局重排与矩阵计算融合。 |
| 100 | [`l4-viterbi-log-crf-beam-decode`](./tasks/l4-viterbi-log-crf-beam-decode/instruction.md) | L4 | 生物、基因组与分子科学 | 1× | 90 分钟 | `nanoporetech/dorado` | 借鉴Dorado纳米孔测序解码的稀疏转移维特比算子，难点是串行动态规划、确定性平局处理及设备端精确回溯。 |
| 101 | [`l5-dcp-context-parallel-lse`](./tasks/l5-dcp-context-parallel-lse/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `flashinfer-ai/flashinfer` | 受FlashInfer启发的四卡上下文并行注意力归并，利用稳定对数求和整合分片输出，难点是跨卡通信重叠与全掩码处理。 |
| 102 | [`l5-dp4-fused-adamw-reducescatter`](./tasks/l5-dp4-fused-adamw-reducescatter/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `pytorch/pytorch` | 源自PyTorch分片训练的四卡AdamW更新，融合梯度归约散射、主权重和动量更新及参数聚集，难点是通信与访存重叠。 |
| 103 | [`l5-dp4-grad-clip-global-norm`](./tasks/l5-dp4-grad-clip-global-norm/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `pytorch/pytorch` | 源自FSDP与Megatron训练中的分片梯度裁剪，融合非有限值检测、全局范数归约和缩放，难点是零主机同步与高带宽访问。 |
| 104 | [`l5-ep4-moe-a2a-grouped-gemm`](./tasks/l5-ep4-moe-a2a-grouped-gemm/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `deepseek-ai/DeepEP` | 融合DeepEP式四卡专家路由与门控矩阵乘法，执行SwiGLU及加权回传，难点是负载不均、动态分组与通信计算协同。 |
| 105 | [`l5-ep4-moe-dispatch-combine`](./tasks/l5-ep4-moe-dispatch-combine/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `vllm-project/vllm` | 源自DeepEP与vLLM的四卡专家并行路由算子，融合令牌分发、专家仿射激活与加权回收，难点是不均衡通信及访存优化。 |
| 106 | [`l5-pp4-halo-3d-stencil-cfd`](./tasks/l5-pp4-halo-3d-stencil-cfd/instruction.md) | L5 | 物理、PDE、信号与量化 | 4× | 120 分钟 | `NVIDIA/multi-gpu-programming-models` | 借鉴NVIDIA多GPU雅可比计算的周期三维二十七点模板，沿深度切片交换边界，优化难点是通信重叠、非对齐访存和周期回绕。 |
| 107 | [`l5-sp4-mamba2-state-pass`](./tasks/l5-sp4-mamba2-state-pass/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `state-spaces/mamba` | 源自Mamba-2结构化状态空间模型的序列并行状态传递，跨卡前缀递推后校正局部输出，难点是状态复用、衰减精度与通信调度。 |
| 108 | [`l5-tp4-allgather-gemm-swiglu`](./tasks/l5-tp4-allgather-gemm-swiglu/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `vllm-project/vllm` | 借鉴vLLM集合通信与门控激活内核，四卡聚合序列分片后执行双投影及SwiGLU，难点是矩阵计算、向量激活和通信流水重叠。 |
| 109 | [`l5-tp4-fused-moe-ar-norm`](./tasks/l5-tp4-fused-moe-ar-norm/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `flashinfer-ai/flashinfer` | 取材于FlashInfer与TensorRT-LLM的专家输出融合路径，四卡完成加权归约、残差更新和均方根归一化，难点是削减中间访存。 |
| 110 | [`l5-tp4-gemm-allreduce-rms`](./tasks/l5-tp4-gemm-allreduce-rms/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `flashinfer-ai/flashinfer & vllm-project/vllm` | 源自FlashInfer与vLLM的张量并行线性层后处理，四卡融合矩阵乘、全归约、残差更新及归一化，难点是跨计算单元通信重叠。 |
| 111 | [`l5-tp4-gemm-reducescatter-swiglu`](./tasks/l5-tp4-gemm-reducescatter-swiglu/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `vllm-project/vllm` | 借鉴vLLM张量与序列并行切换路径，矩阵乘后执行归约散射并在本卡融合残差归一化，难点是分片布局和通信流水调度。 |
| 112 | [`l5-tp4-layernorm-allgather-quant`](./tasks/l5-tp4-layernorm-allgather-quant/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `vllm-project/vllm` | 源自vLLM推理量化流程，融合残差更新、RMSNorm与逐行INT8量化，通过四卡压缩AllGather降低通信和显存开销。 |
| 113 | [`l5-tp4-ring-flash-attention`](./tasks/l5-tp4-ring-flash-attention/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `zhuzilin/ring-flash-attention` | 源自Ring FlashAttention的四卡上下文并行非因果注意力，跨序列分片在线更新Softmax，难点是稳定累积、分块矩阵乘与通信重叠。 |
| 114 | [`l5-tp4-vocab-parallel-cross-entropy`](./tasks/l5-tp4-vocab-parallel-cross-entropy/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `NVIDIA/Megatron-LM` | 源自Megatron-LM的大词表并行交叉熵，在四卡分片上融合稳定指数归约与目标提取，难点是减少显存读取和跨卡同步。 |
| 115 | [`l5-ulysses-sp4-alltoall-qkv`](./tasks/l5-ulysses-sp4-alltoall-qkv/instruction.md) | L5 | 大模型与分布式系统 | 4× | 120 分钟 | `flashinfer-ai/flashinfer` | 源自DeepSpeed-Ulysses序列并行机制，融合四卡全交换、注意力头重排与旋转位置编码，难点在于通信重叠和访存优化。 |

</details>

---

## 引用

如果在研究或评测工作中使用了 **C2A-Kernel-Bench**，欢迎按如下格式引用：

```bibtex
@misc{c2a_kernel_bench_2026,
  title  = {C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration},
  author = {C2A-Kernel-Bench Authors},
  year   = {2026},
  url    = {https://github.com/TinyTigerPan/C2A-Kernel-Bench}
}
```
