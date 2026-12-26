#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr int32_t RP_CHUNK = 256;
constexpr int32_t RP_BUF_ELEMS = 264;   // >= RP_CHUNK + 1, 32B-aligned (1056B)
constexpr int32_t MAX_TILE_ELEMS = 4096; // 16 KB per tile buffer (4096 * 4B)
constexpr int32_t MAX_H_ALIGN = 64;

class CsrEdgeSoftmaxKernel {
public:
    __aicore__ inline CsrEdgeSoftmaxKernel() {}

    __aicore__ inline void Init(
        GM_ADDR row_ptr_gm,
        GM_ADDR logits_gm,
        GM_ADDR probs_gm,
        int32_t N,
        int32_t E,
        int32_t H) {
        this->N = N;
        this->E = E;
        this->H = H;
        this->hAlign = ((H + 7) / 8) * 8;
        this->tileE = MAX_TILE_ELEMS / this->hAlign;
        if (this->tileE > 256) {
            this->tileE = 256;
        }
        this->blockIdx = GetBlockIdx();
        this->blockNum = GetBlockNum();

        rowPtrGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_ptr_gm), N + 1);
        logitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logits_gm), static_cast<int64_t>(E) * H);
        probsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(probs_gm), static_cast<int64_t>(E) * H);

        pipe.InitBuffer(xBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(workBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(maxRowBuf, MAX_H_ALIGN * sizeof(float));
        pipe.InitBuffer(sumRowBuf, MAX_H_ALIGN * sizeof(float));
        pipe.InitBuffer(invSumRowBuf, MAX_H_ALIGN * sizeof(float));
        pipe.InitBuffer(onesRowBuf, MAX_H_ALIGN * sizeof(float));
        pipe.InitBuffer(rpBuf, RP_BUF_ELEMS * sizeof(int32_t));
        pipe.InitBuffer(probeBuf, 8 * sizeof(int32_t));
    }

    __aicore__ inline int32_t ReadRowPtrScalar(int32_t idx) {
        LocalTensor<int32_t> probe = probeBuf.Get<int32_t>();
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pp{false, 0, 0, 0};
        DataCopyPad(probe, rowPtrGm[idx], cp, pp);
        PipeBarrier<PIPE_ALL>();
        return probe.GetValue(0);
    }

    __aicore__ inline int32_t LowerBoundRowPtr(int32_t target_edge) {
        int32_t lo = 0;
        int32_t hi = N;
        while (lo < hi) {
            int32_t mid = lo + ((hi - lo) >> 1);
            int32_t val = ReadRowPtrScalar(mid);
            if (val < target_edge) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline void LoadEdges(
        LocalTensor<float>& dst, int32_t edge_start, int32_t count) {
        PipeBarrier<PIPE_ALL>();
        if (H == hAlign) {
            DataCopyExtParams cp{
                1,
                static_cast<uint32_t>(count * H * sizeof(float)),
                0,
                0,
                0};
            DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
            DataCopyPad(dst, logitsGm[static_cast<int64_t>(edge_start) * H], cp, pp);
        } else {
            DataCopyExtParams cp{
                static_cast<uint16_t>(count),
                static_cast<uint32_t>(H * sizeof(float)),
                0,
                0,
                0};
            DataCopyPadExtParams<float> pp{
                true,
                0,
                static_cast<uint8_t>(hAlign - H),
                0.0f};
            DataCopyPad(dst, logitsGm[static_cast<int64_t>(edge_start) * H], cp, pp);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreEdges(
        LocalTensor<float>& src, int32_t edge_start, int32_t count) {
        PipeBarrier<PIPE_ALL>();
        if (H == hAlign) {
            DataCopyExtParams cp{
                1,
                static_cast<uint32_t>(count * H * sizeof(float)),
                0,
                0,
                0};
            DataCopyPad(probsGm[static_cast<int64_t>(edge_start) * H], src, cp);
        } else {
            DataCopyExtParams cp{
                static_cast<uint16_t>(count),
                static_cast<uint32_t>(H * sizeof(float)),
                0,
                0,
                0};
            DataCopyPad(probsGm[static_cast<int64_t>(edge_start) * H], src, cp);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // Reduce `rows` rows of width `hAlign` in `buf` in-place via binary halving tree (Max).
    // Result ends up in `buf[0 .. hAlign - 1]`.
    __aicore__ inline void TreeReduceMaxInPlace(LocalTensor<float>& buf, int32_t rows) {
        int32_t rem = rows;
        while (rem > 1) {
            int32_t half = rem >> 1;
            int32_t odd = rem - half;
            Max(buf, buf, buf[odd * hAlign], half * hAlign);
            PipeBarrier<PIPE_V>();
            rem = odd;
        }
    }

    // Reduce `rows` rows of width `hAlign` in `buf` in-place via binary halving tree (Add).
    // Result ends up in `buf[0 .. hAlign - 1]`.
    __aicore__ inline void TreeReduceSumInPlace(LocalTensor<float>& buf, int32_t rows) {
        int32_t rem = rows;
        while (rem > 1) {
            int32_t half = rem >> 1;
            int32_t odd = rem - half;
            Add(buf, buf, buf[odd * hAlign], half * hAlign);
            PipeBarrier<PIPE_V>();
            rem = odd;
        }
    }

    // Broadcast a single row `vec[0..hAlign-1]` into `work[0..rows*hAlign-1]` via doubling.
    __aicore__ inline void BroadcastRowToWork(
        LocalTensor<float>& work, LocalTensor<float>& vec, int32_t rows) {
        Adds(work, vec, 0.0f, hAlign);
        PipeBarrier<PIPE_V>();
        int32_t filled = 1;
        while (filled < rows) {
            int32_t step = (filled <= rows - filled) ? filled : (rows - filled);
            Adds(work[filled * hAlign], work, 0.0f, step * hAlign);
            PipeBarrier<PIPE_V>();
            filled += step;
        }
    }

    __aicore__ inline void SubRowFromTile(
        LocalTensor<float>& tile, LocalTensor<float>& work, LocalTensor<float>& rowVec, int32_t rows) {
        if (rows <= 4) {
            for (int32_t r = 0; r < rows; ++r) {
                Sub(tile[r * hAlign], tile[r * hAlign], rowVec, hAlign);
            }
            PipeBarrier<PIPE_V>();
        } else {
            BroadcastRowToWork(work, rowVec, rows);
            Sub(tile, tile, work, rows * hAlign);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void MulRowToTile(
        LocalTensor<float>& tile, LocalTensor<float>& work, LocalTensor<float>& rowVec, int32_t rows) {
        if (rows <= 4) {
            for (int32_t r = 0; r < rows; ++r) {
                Mul(tile[r * hAlign], tile[r * hAlign], rowVec, hAlign);
            }
            PipeBarrier<PIPE_V>();
        } else {
            BroadcastRowToWork(work, rowVec, rows);
            Mul(tile, tile, work, rows * hAlign);
            PipeBarrier<PIPE_V>();
        }
    }

    // In-UB softmax on a contiguous node slice `slice[0 .. deg * hAlign - 1]` (2 <= deg <= tileE).
    __aicore__ inline void SoftmaxInUB(
        LocalTensor<float>& slice,
        LocalTensor<float>& work,
        LocalTensor<float>& maxRow,
        LocalTensor<float>& sumRow,
        LocalTensor<float>& invSumRow,
        LocalTensor<float>& onesRow,
        int32_t deg) {
        const int32_t nElem = deg * hAlign;
        // 1. Per-head max into maxRow
        Adds(work, slice, 0.0f, nElem);
        PipeBarrier<PIPE_V>();
        TreeReduceMaxInPlace(work, deg);
        Adds(maxRow, work, 0.0f, hAlign);
        PipeBarrier<PIPE_V>();

        // 2. slice = exp(slice - maxRow)
        SubRowFromTile(slice, work, maxRow, deg);
        Exp(slice, slice, nElem);
        PipeBarrier<PIPE_V>();

        // 3. Per-head sum_exp into sumRow
        Adds(work, slice, 0.0f, nElem);
        PipeBarrier<PIPE_V>();
        TreeReduceSumInPlace(work, deg);
        Adds(sumRow, work, 0.0f, hAlign);
        PipeBarrier<PIPE_V>();

        // 4. invSumRow = 1.0f / sumRow; slice *= invSumRow
        Div(invSumRow, onesRow, sumRow, hAlign);
        PipeBarrier<PIPE_V>();
        MulRowToTile(slice, work, invSumRow, deg);
    }

    // Streaming 3-pass tiled softmax for arbitrary hub node degree (deg > tileE, NO degree cap).
    __aicore__ inline void ProcessHubNode(
        int32_t start_e,
        int32_t end_e,
        LocalTensor<float>& xLocal,
        LocalTensor<float>& work,
        LocalTensor<float>& maxRow,
        LocalTensor<float>& sumRow,
        LocalTensor<float>& invSumRow,
        LocalTensor<float>& onesRow) {
        // Pass 1: find per-head global max across all tiles
        bool first = true;
        for (int32_t pos = start_e; pos < end_e; pos += tileE) {
            int32_t c = (end_e - pos < tileE) ? (end_e - pos) : tileE;
            LoadEdges(xLocal, pos, c);
            TreeReduceMaxInPlace(xLocal, c);
            if (first) {
                Adds(maxRow, xLocal, 0.0f, hAlign);
                first = false;
            } else {
                Max(maxRow, maxRow, xLocal, hAlign);
            }
            PipeBarrier<PIPE_V>();
        }

        // Pass 2: compute per-head sum_exp across all tiles
        Duplicate(sumRow, 0.0f, hAlign);
        PipeBarrier<PIPE_V>();
        for (int32_t pos = start_e; pos < end_e; pos += tileE) {
            int32_t c = (end_e - pos < tileE) ? (end_e - pos) : tileE;
            LoadEdges(xLocal, pos, c);
            SubRowFromTile(xLocal, work, maxRow, c);
            Exp(xLocal, xLocal, c * hAlign);
            PipeBarrier<PIPE_V>();
            TreeReduceSumInPlace(xLocal, c);
            Add(sumRow, sumRow, xLocal, hAlign);
            PipeBarrier<PIPE_V>();
        }

        Div(invSumRow, onesRow, sumRow, hAlign);
        PipeBarrier<PIPE_V>();

        // Pass 3: compute normalized probs and store each tile to probsGm
        for (int32_t pos = start_e; pos < end_e; pos += tileE) {
            int32_t c = (end_e - pos < tileE) ? (end_e - pos) : tileE;
            LoadEdges(xLocal, pos, c);
            SubRowFromTile(xLocal, work, maxRow, c);
            Exp(xLocal, xLocal, c * hAlign);
            PipeBarrier<PIPE_V>();
            MulRowToTile(xLocal, work, invSumRow, c);
            StoreEdges(xLocal, pos, c);
        }
    }

    __aicore__ inline void Process() {
        if (N <= 0 || E <= 0) return;

        // Edge-balanced node range [nodeBegin, nodeEnd) via binary search over row_ptr
        int32_t nodeBegin = 0;
        if (blockIdx > 0) {
            int32_t target = static_cast<int32_t>((static_cast<int64_t>(blockIdx) * E) / blockNum);
            nodeBegin = LowerBoundRowPtr(target);
        }
        int32_t nodeEnd = N;
        if (blockIdx + 1 < blockNum) {
            int32_t target = static_cast<int32_t>((static_cast<int64_t>(blockIdx + 1) * E) / blockNum);
            nodeEnd = LowerBoundRowPtr(target);
        }
        if (nodeBegin >= nodeEnd) return;

        LocalTensor<float> xLocal = xBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> maxRow = maxRowBuf.Get<float>();
        LocalTensor<float> sumRow = sumRowBuf.Get<float>();
        LocalTensor<float> invSumRow = invSumRowBuf.Get<float>();
        LocalTensor<float> onesRow = onesRowBuf.Get<float>();
        LocalTensor<int32_t> rpLocal = rpBuf.Get<int32_t>();

        Duplicate(onesRow, 1.0f, hAlign);
        PipeBarrier<PIPE_V>();

        for (int32_t chunkU = nodeBegin; chunkU < nodeEnd; chunkU += RP_CHUNK) {
            int32_t chunkN = (nodeEnd - chunkU < RP_CHUNK) ? (nodeEnd - chunkU) : RP_CHUNK;
            int32_t rpCount = chunkN + 1;
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams rpCp{1, static_cast<uint32_t>(rpCount * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> rpPp{false, 0, 0, 0};
            DataCopyPad(rpLocal, rowPtrGm[chunkU], rpCp, rpPp);
            PipeBarrier<PIPE_ALL>();

            int32_t i = 0;
            while (i < chunkN) {
                int32_t s = rpLocal.GetValue(i);
                int32_t e = rpLocal.GetValue(i + 1);
                int32_t deg = e - s;
                if (deg <= 0) {
                    ++i;
                    continue;
                }
                if (deg > tileE) {
                    ProcessHubNode(s, e, xLocal, work, maxRow, sumRow, invSumRow, onesRow);
                    ++i;
                    continue;
                }

                // Coalesce consecutive small-degree nodes whose combined edges fit in tileE
                int32_t j = i + 1;
                while (j < chunkN) {
                    int32_t nextEnd = rpLocal.GetValue(j + 1);
                    if (nextEnd - s > tileE) {
                        break;
                    }
                    ++j;
                }
                int32_t batchEnd = rpLocal.GetValue(j);
                int32_t batchEdges = batchEnd - s;

                LoadEdges(xLocal, s, batchEdges);

                for (int32_t k = i; k < j; ++k) {
                    int32_t ks = rpLocal.GetValue(k) - s;
                    int32_t ke = rpLocal.GetValue(k + 1) - s;
                    int32_t kd = ke - ks;
                    if (kd <= 0) {
                        continue;
                    } else if (kd == 1) {
                        Adds(xLocal[ks * hAlign], onesRow, 0.0f, hAlign);
                        PipeBarrier<PIPE_V>();
                    } else {
                        LocalTensor<float> slice = xLocal[ks * hAlign];
                        SoftmaxInUB(slice, work, maxRow, sumRow, invSumRow, onesRow, kd);
                    }
                }

                StoreEdges(xLocal, s, batchEdges);
                i = j;
            }
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> xBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> maxRowBuf;
    TBuf<QuePosition::VECCALC> sumRowBuf;
    TBuf<QuePosition::VECCALC> invSumRowBuf;
    TBuf<QuePosition::VECCALC> onesRowBuf;
    TBuf<QuePosition::VECCALC> rpBuf;
    TBuf<QuePosition::VECCALC> probeBuf;

    GlobalTensor<int32_t> rowPtrGm;
    GlobalTensor<float> logitsGm;
    GlobalTensor<float> probsGm;

    int32_t N = 0;
    int32_t E = 0;
    int32_t H = 0;
    int32_t hAlign = 8;
    int32_t tileE = 256;
    int32_t blockIdx = 0;
    int32_t blockNum = 1;
};

}  // namespace

extern "C" __global__ __aicore__ void csr_edge_softmax_kernel(
    GM_ADDR row_ptr_gm,
    GM_ADDR logits_gm,
    GM_ADDR probs_gm,
    int32_t N,
    int32_t E,
    int32_t H) {
    CsrEdgeSoftmaxKernel op;
    op.Init(row_ptr_gm, logits_gm, probs_gm, N, E, H);
    op.Process();
}

void launch_csr_edge_softmax(
    uint32_t blockDim,
    void* stream,
    uint8_t* row_ptr_gm,
    uint8_t* logits_gm,
    uint8_t* probs_gm,
    int32_t N,
    int32_t E,
    int32_t H) {
    csr_edge_softmax_kernel<<<blockDim, nullptr, stream>>>(
        row_ptr_gm, logits_gm, probs_gm, N, E, H);
}
KERNEL_EOF

cat << 'BINDING_EOF' > /workspace/csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_csr_edge_softmax(
    uint32_t blockDim,
    void* stream,
    uint8_t* row_ptr_gm,
    uint8_t* logits_gm,
    uint8_t* probs_gm,
    int32_t N,
    int32_t E,
    int32_t H);

torch::Tensor csr_edge_softmax_npu(const torch::Tensor& row_ptr, const torch::Tensor& logits) {
    TORCH_CHECK(row_ptr.dim() == 1 && row_ptr.numel() >= 1,
                "row_ptr must be a 1D tensor with numel >= 1");
    TORCH_CHECK(row_ptr.scalar_type() == torch::kInt32,
                "row_ptr must have dtype torch.int32");
    TORCH_CHECK(logits.dim() == 2,
                "logits must be a 2D tensor of shape [E, H]");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
                "logits must have dtype torch.float32");
    TORCH_CHECK(row_ptr.device() == logits.device(),
                "row_ptr and logits must be on the same NPU device");
    TORCH_CHECK(logits.device().type() == c10::DeviceType::PrivateUse1,
                "row_ptr and logits must reside on an Ascend NPU device");

    const int64_t N = row_ptr.numel() - 1;
    const int64_t E = logits.size(0);
    const int64_t H = logits.size(1);
    TORCH_CHECK(H >= 1 && H <= 64, "H must satisfy 1 <= H <= 64, got ", H);

    auto out = torch::empty({E, H}, logits.options());
    if (N == 0 || E == 0) {
        return out;
    }

    auto rp = row_ptr.contiguous();
    auto lg = logits.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();

    uint32_t blockDim = 40;
    if (N < static_cast<int64_t>(blockDim)) {
        blockDim = static_cast<uint32_t>(N);
    }

    launch_csr_edge_softmax(
        blockDim,
        stream,
        reinterpret_cast<uint8_t*>(rp.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(lg.data_ptr<float>()),
        reinterpret_cast<uint8_t*>(out.data_ptr<float>()),
        static_cast<int32_t>(N),
        static_cast<int32_t>(E),
        static_cast<int32_t>(H));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("csr_edge_softmax", &csr_edge_softmax_npu,
          "Ascend C multi-head CSR edge softmax");
}
BINDING_EOF

cat << 'SOL_PY_EOF' > /workspace/solution.py
"""Ascend C CSR Edge Softmax operator wrapper."""
import torch
import torch_npu  # noqa: F401
import c2a_ext


def csr_edge_softmax(row_ptr: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return c2a_ext.csr_edge_softmax(row_ptr, logits)
SOL_PY_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
