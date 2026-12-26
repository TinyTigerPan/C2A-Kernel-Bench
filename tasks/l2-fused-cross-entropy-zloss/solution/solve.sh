#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle for Fused Online Cross-Entropy + Z-Loss.
// Tiles along V (TILE_V=4096) in a single pass per row, reading targets via DataCopyPad,
// using Ascend C vector Exp/Ln/ReduceMax/ReduceSum (zero host <cmath>), and partitioning
// rows in contiguous 8-row-aligned chunks across cores to avoid any output false sharing.
constexpr int32_t TILE_V = 4096;
constexpr int32_t ROW_CHUNK = 64;

class FusedCrossEntropyZLossOracle {
public:
    __aicore__ inline FusedCrossEntropyZLossOracle() {}

    __aicore__ inline void Init(
        GM_ADDR logits, GM_ADDR targets,
        GM_ADDR loss_out, GM_ADDR lse_out,
        int64_t M, int64_t V,
        float z_loss_weight, int64_t ignore_index) {
        this->M = M;
        this->V = V;
        this->zLossWeight = z_loss_weight;
        this->ignoreIndex = ignore_index;

        logitsGm.SetGlobalBuffer((__gm__ bfloat16_t*)logits, M * V);
        targetsGm.SetGlobalBuffer((__gm__ int64_t*)targets, M);
        lossGm.SetGlobalBuffer((__gm__ float*)loss_out, M);
        lseGm.SetGlobalBuffer((__gm__ float*)lse_out, M);

        pipe.InitBuffer(tgtBuf, ROW_CHUNK * sizeof(int64_t));
        pipe.InitBuffer(lossOutBuf, ROW_CHUNK * sizeof(float));
        pipe.InitBuffer(lseOutBuf, ROW_CHUNK * sizeof(float));

        pipe.InitBuffer(bfBuf, TILE_V * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(scalarBuf, 64 * sizeof(float));
    }

    __aicore__ inline float DeviceExp(LocalTensor<float>& sBuf, float x) {
        Duplicate(sBuf, x, 8);
        PipeBarrier<PIPE_V>();
        Exp(sBuf, sBuf, 8);
        PipeBarrier<PIPE_ALL>();
        return sBuf.GetValue(0);
    }

    __aicore__ inline float DeviceLn(LocalTensor<float>& sBuf, float x) {
        Duplicate(sBuf, x, 8);
        PipeBarrier<PIPE_V>();
        Ln(sBuf, sBuf, 8);
        PipeBarrier<PIPE_ALL>();
        return sBuf.GetValue(0);
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous 8-row-aligned partitioning (32-byte aligned output slices)
        int64_t totalGroups = (M + 7) / 8;
        int64_t groupsPerCore = (totalGroups + coreNum - 1) / coreNum;
        int64_t mStart = coreIdx * groupsPerCore * 8;
        int64_t mEnd = mStart + groupsPerCore * 8;
        if (mEnd > M) mEnd = M;
        if (mStart >= mEnd) return;

        LocalTensor<int64_t> tgtUb = tgtBuf.Get<int64_t>();
        LocalTensor<float> lossOutUb = lossOutBuf.Get<float>();
        LocalTensor<float> lseOutUb = lseOutBuf.Get<float>();
        LocalTensor<bfloat16_t> bfUb = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> fUb = fBuf.Get<float>();
        LocalTensor<float> workUb = workBuf.Get<float>();
        LocalTensor<float> redUb = redBuf.Get<float>();
        LocalTensor<float> sUb = scalarBuf.Get<float>();

        for (int64_t base = mStart; base < mEnd; base += ROW_CHUNK) {
            int32_t chunk = static_cast<int32_t>((mEnd - base < ROW_CHUNK) ? (mEnd - base) : ROW_CHUNK);

            // Load targets via DataCopyPad (guaranteed GM coherency)
            DataCopyExtParams tgtIn{1, static_cast<uint32_t>(chunk * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> tgtPad{false, 0, 0, 0};
            DataCopyPad(tgtUb, targetsGm[base], tgtIn, tgtPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t r = 0; r < chunk; ++r) {
                int64_t tgt = tgtUb.GetValue(r);
                if (tgt == ignoreIndex) {
                    lossOutUb.SetValue(r, 0.0f);
                    lseOutUb.SetValue(r, 0.0f);
                    continue;
                }

                int64_t rowBase = (base + r) * V;
                float curMax = 0.0f;
                float curSum = 0.0f;
                float tgtVal = 0.0f;

                for (int64_t off = 0; off < V; off += TILE_V) {
                    int32_t len = static_cast<int32_t>((V - off < TILE_V) ? (V - off) : TILE_V);
                    if (len == TILE_V && (rowBase % 16 == 0)) {
                        DataCopy(bfUb, logitsGm[rowBase + off], len);
                    } else {
                        DataCopyExtParams logIn{1, static_cast<uint32_t>(len * sizeof(bfloat16_t)), 0, 0, 0};
                        DataCopyPadExtParams<bfloat16_t> logPad{false, 0, 0, 0};
                        DataCopyPad(bfUb, logitsGm[rowBase + off], logIn, logPad);
                    }
                    PipeBarrier<PIPE_ALL>();

                    Cast(fUb, bfUb, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_ALL>();

                    if (tgt >= off && tgt < off + len) {
                        tgtVal = fUb.GetValue(static_cast<int32_t>(tgt - off));
                    }

                    ReduceMax<float>(redUb, fUb, workUb, len, false);
                    PipeBarrier<PIPE_ALL>();
                    float tileMax = redUb.GetValue(0);

                    float newMax = (off == 0) ? tileMax : ((tileMax > curMax) ? tileMax : curMax);
                    if (off > 0 && newMax > curMax) {
                        curSum *= DeviceExp(sUb, curMax - newMax);
                    }

                    Adds(fUb, fUb, -newMax, len);
                    PipeBarrier<PIPE_V>();
                    Exp(fUb, fUb, len);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(redUb, fUb, workUb, len);
                    PipeBarrier<PIPE_ALL>();
                    curSum += redUb.GetValue(0);
                    curMax = newMax;
                }

                float lse = curMax + DeviceLn(sUb, curSum);
                float loss = (lse - tgtVal) + zLossWeight * lse * lse;
                lossOutUb.SetValue(r, loss);
                lseOutUb.SetValue(r, lse);
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outP{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPad(lossGm[base], lossOutUb, outP);
            DataCopyPad(lseGm[base], lseOutUb, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tgtBuf, lossOutBuf, lseOutBuf;
    TBuf<TPosition::VECCALC> bfBuf, fBuf, workBuf, redBuf, scalarBuf;
    GlobalTensor<bfloat16_t> logitsGm;
    GlobalTensor<int64_t> targetsGm;
    GlobalTensor<float> lossGm, lseGm;
    int64_t M, V;
    float zLossWeight;
    int64_t ignoreIndex;
};

extern "C" __global__ __aicore__ void fused_cross_entropy_zloss_kernel(
    GM_ADDR logits, GM_ADDR targets,
    GM_ADDR loss_out, GM_ADDR lse_out,
    int64_t M, int64_t V,
    float z_loss_weight, int64_t ignore_index) {
    FusedCrossEntropyZLossOracle op;
    op.Init(logits, targets, loss_out, lse_out, M, V, z_loss_weight, ignore_index);
    op.Process();
}

void launch_fused_cross_entropy_zloss(
    uint32_t blockDim, void* stream,
    void* logits, void* targets,
    void* loss_out, void* lse_out,
    int64_t M, int64_t V,
    float z_loss_weight, int64_t ignore_index) {
    fused_cross_entropy_zloss_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(logits), reinterpret_cast<uint8_t*>(targets),
        reinterpret_cast<uint8_t*>(loss_out), reinterpret_cast<uint8_t*>(lse_out),
        M, V, z_loss_weight, ignore_index);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_fused_cross_entropy_zloss(
    uint32_t blockDim, void* stream,
    void* logits, void* targets,
    void* loss_out, void* lse_out,
    int64_t M, int64_t V,
    float z_loss_weight, int64_t ignore_index);

std::tuple<torch::Tensor, torch::Tensor> fused_cross_entropy_zloss_op(
    torch::Tensor logits, torch::Tensor targets,
    double z_loss_weight, int64_t ignore_index) {
    int64_t M = logits.size(0);
    int64_t V = logits.size(1);
    auto opts = logits.options().dtype(torch::kFloat32);
    auto loss_out = torch::empty({M}, opts);
    auto lse_out  = torch::empty({M}, opts);
    if (M == 0 || V == 0) {
        return std::make_tuple(loss_out, lse_out);
    }
    auto logits_c = logits.contiguous();
    auto targets_c = targets.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_groups = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_groups, 40));
    launch_fused_cross_entropy_zloss(
        blockDim, stream,
        logits_c.data_ptr(), targets_c.data_ptr(),
        loss_out.data_ptr(), lse_out.data_ptr(),
        M, V, static_cast<float>(z_loss_weight), ignore_index);
    return std::make_tuple(loss_out, lse_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fused_cross_entropy_zloss", &fused_cross_entropy_zloss_op, "Ascend C Fused Cross-Entropy + Z-Loss");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def fused_cross_entropy_zloss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_weight: float = 1e-4,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.fused_cross_entropy_zloss(
        logits, targets, float(z_loss_weight), int(ignore_index)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
