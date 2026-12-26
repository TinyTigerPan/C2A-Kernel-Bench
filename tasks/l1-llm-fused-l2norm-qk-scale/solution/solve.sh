#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_D = 1024;
constexpr int32_t MAX_TILE_ELEMS = 8192;
constexpr int32_t MAX_BATCH_HEADS = 32;

class FusedQkRmsNormScaleOracle {
public:
    __aicore__ inline FusedQkRmsNormScaleOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR q_weight, GM_ADDR k_weight,
        GM_ADDR q_out, GM_ADDR k_out,
        int64_t M, int64_t Hq, int64_t Hk, int64_t D,
        float scale, float eps) {
        this->totalQ = M * Hq;
        this->totalK = M * Hk;
        this->D = D;
        this->scale = scale;
        this->eps = eps;

        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, totalQ * D);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, totalK * D);
        qwGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_weight, D);
        kwGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_weight, D);
        qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out, totalQ * D);
        kOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_out, totalK * D);

        pipe.InitBuffer(bfBuf, MAX_TILE_ELEMS * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(sqBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(qwBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(kwBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(wBfBuf, MAX_D * sizeof(bfloat16_t));
        pipe.InitBuffer(workBuf, MAX_D * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(msBuf, MAX_BATCH_HEADS * sizeof(float));
        pipe.InitBuffer(rsBuf, MAX_BATCH_HEADS * sizeof(float));
    }

    __aicore__ inline void ProcessTensor(
        GlobalTensor<bfloat16_t>& srcGm,
        GlobalTensor<bfloat16_t>& dstGm,
        LocalTensor<float>& wF,
        int64_t totalHeads,
        int64_t coreIdx,
        int64_t coreNum) {
        if (totalHeads == 0) return;

        int64_t baseH = totalHeads / coreNum;
        int64_t remH = totalHeads % coreNum;
        int64_t hStart = coreIdx * baseH + (coreIdx < remH ? coreIdx : remH);
        int64_t hCount = baseH + (coreIdx < remH ? 1 : 0);
        if (hCount <= 0) return;

        int32_t dInt = static_cast<int32_t>(D);
        int32_t batchHeads = MAX_TILE_ELEMS / dInt;
        if (batchHeads > MAX_BATCH_HEADS) batchHeads = MAX_BATCH_HEADS;
        if (batchHeads < 1) batchHeads = 1;

        LocalTensor<bfloat16_t> bf = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> f = fBuf.Get<float>();
        LocalTensor<float> sq = sqBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> ms = msBuf.Get<float>();
        LocalTensor<float> rs = rsBuf.Get<float>();

        float invD = 1.0f / static_cast<float>(D);

        for (int64_t offH = 0; offH < hCount; offH += batchHeads) {
            int32_t cur = static_cast<int32_t>((hCount - offH < batchHeads) ? (hCount - offH) : batchHeads);
            int32_t elems = cur * dInt;
            int64_t gmOff = (hStart + offH) * D;

            DataCopy(bf, srcGm[gmOff], elems);
            PipeBarrier<PIPE_ALL>();

            Cast(f, bf, RoundMode::CAST_NONE, elems);
            PipeBarrier<PIPE_V>();

            Mul(sq, f, f, elems);
            PipeBarrier<PIPE_V>();

            for (int32_t h = 0; h < cur; ++h) {
                ReduceSum<float>(red, sq[h * dInt], work, dInt);
                PipeBarrier<PIPE_ALL>();
                float meanSqEps = red.GetValue(0) * invD + eps;
                ms.SetValue(h, meanSqEps);
                PipeBarrier<PIPE_ALL>();
            }
            // Pad unused lanes of 8-aligned vector for safe Rsqrt
            int32_t curAligned = ((cur + 7) / 8) * 8;
            for (int32_t h = cur; h < curAligned; ++h) {
                ms.SetValue(h, 1.0f);
            }
            PipeBarrier<PIPE_ALL>();

            Rsqrt(rs, ms, curAligned);
            PipeBarrier<PIPE_ALL>();

            for (int32_t h = 0; h < cur; ++h) {
                float r = rs.GetValue(h);
                float m = ms.GetValue(h);
                r = r * (1.5f - 0.5f * m * r * r);
                PipeBarrier<PIPE_ALL>();
                Muls(f[h * dInt], f[h * dInt], r, dInt);
                PipeBarrier<PIPE_V>();
                Mul(f[h * dInt], f[h * dInt], wF, dInt);
                PipeBarrier<PIPE_V>();
            }

            Cast(bf, f, RoundMode::CAST_RINT, elems);
            PipeBarrier<PIPE_ALL>();

            DataCopy(dstGm[gmOff], bf, elems);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int32_t dInt = static_cast<int32_t>(D);

        LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
        LocalTensor<float> qwF = qwBuf.Get<float>();
        LocalTensor<float> kwF = kwBuf.Get<float>();

        // Preload q_weight * scale and k_weight into UB once per AI Core
        DataCopy(wBf, qwGm[0], dInt);
        PipeBarrier<PIPE_ALL>();
        Cast(qwF, wBf, RoundMode::CAST_NONE, dInt);
        PipeBarrier<PIPE_V>();
        Muls(qwF, qwF, scale, dInt);
        PipeBarrier<PIPE_V>();

        DataCopy(wBf, kwGm[0], dInt);
        PipeBarrier<PIPE_ALL>();
        Cast(kwF, wBf, RoundMode::CAST_NONE, dInt);
        PipeBarrier<PIPE_V>();

        ProcessTensor(qGm, qOutGm, qwF, totalQ, coreIdx, coreNum);
        ProcessTensor(kGm, kOutGm, kwF, totalK, coreIdx, coreNum);
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fBuf, sqBuf;
    TBuf<TPosition::VECCALC> qwBuf, kwBuf, wBfBuf;
    TBuf<TPosition::VECCALC> workBuf, redBuf, msBuf, rsBuf;
    GlobalTensor<bfloat16_t> qGm, kGm, qwGm, kwGm, qOutGm, kOutGm;
    int64_t totalQ, totalK, D;
    float scale, eps;
};

extern "C" __global__ __aicore__ void fused_qk_rmsnorm_scale_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR q_weight, GM_ADDR k_weight,
    GM_ADDR q_out, GM_ADDR k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps) {
    FusedQkRmsNormScaleOracle op;
    op.Init(q, k, q_weight, k_weight, q_out, k_out, M, Hq, Hk, D, scale, eps);
    op.Process();
}

void launch_fused_qk_rmsnorm_scale(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* q_weight, void* k_weight,
    void* q_out, void* k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps) {
    fused_qk_rmsnorm_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(q_weight), reinterpret_cast<uint8_t*>(k_weight),
        reinterpret_cast<uint8_t*>(q_out), reinterpret_cast<uint8_t*>(k_out),
        M, Hq, Hk, D, scale, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def fused_qk_rmsnorm_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.fused_qk_rmsnorm_scale(
        q.contiguous(), k.contiguous(),
        q_weight.contiguous(), k_weight.contiguous(),
        float(scale), float(eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
