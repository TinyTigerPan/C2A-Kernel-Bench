#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_H = 512;
constexpr int32_t MAX_H = 8192;

class FusedAddRmsNormInt8QuantOracle {
public:
    __aicore__ inline FusedAddRmsNormInt8QuantOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
        GM_ADDR q_out, GM_ADDR scale_out, GM_ADDR x_res_out,
        int64_t M, int64_t H, float eps) {
        int64_t total = M * H;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, total);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual, total);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight, H);
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_out, total);
        scaleGm.SetGlobalBuffer((__gm__ float*)scale_out, M);
        xResGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_res_out, total);
        this->M = M;
        this->H = H;
        this->eps = eps;

        pipe.InitBuffer(bf0Buf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(bfOutBuf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE_H * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE_H * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_H * sizeof(float));
        pipe.InitBuffer(i32Buf, TILE_H * sizeof(int32_t));
        pipe.InitBuffer(h16Buf, TILE_H * sizeof(half));
        pipe.InitBuffer(i8Buf, TILE_H * sizeof(int8_t));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
        pipe.InitBuffer(yRowBuf, MAX_H * sizeof(float));
        pipe.InitBuffer(wRowBuf, MAX_H * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous 8-row-aligned partitioning across cores eliminates all 32B scaleGm sharing
        int64_t totalGroups = (M + 7) / 8;
        int64_t baseG = totalGroups / coreNum;
        int64_t remG = totalGroups % coreNum;
        int64_t gStart = coreIdx * baseG + (coreIdx < remG ? coreIdx : remG);
        int64_t gCount = baseG + (coreIdx < remG ? 1 : 0);
        int64_t rowStart = gStart * 8;
        int64_t rowEnd = rowStart + gCount * 8;
        if (rowEnd > M) rowEnd = M;
        if (rowStart >= rowEnd) return;

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bfOut = bfOutBuf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<int32_t> i32 = i32Buf.Get<int32_t>();
        LocalTensor<half> h16 = h16Buf.Get<half>();
        LocalTensor<int8_t> i8 = i8Buf.Get<int8_t>();
        LocalTensor<float> sc = scBuf.Get<float>();
        LocalTensor<float> yRow = yRowBuf.Get<float>();
        LocalTensor<float> wRow = wRowBuf.Get<float>();

        // Preload weight [H] into UB once per AI Core
        for (int64_t off = 0; off < H; off += TILE_H) {
            int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
            DataCopy(bf0, wGm[off], len);
            PipeBarrier<PIPE_ALL>();
            Cast(wRow[off], bf0, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
        }

        float invH = 1.0f / static_cast<float>(H);
        DataCopyExtParams cp1f{1, 4, 0, 0, 0};

        for (int64_t row = rowStart; row < rowEnd; ++row) {
            int64_t rowBase = row * H;

            // Pass 1: x_res = bf16(x + residual), store x_res, keep exact bf16-rounded FP32 in yRow, sum squares
            float sumSq = 0.0f;
            for (int64_t off = 0; off < H; off += TILE_H) {
                int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                DataCopy(bf0, xGm[rowBase + off], len);
                DataCopy(bf1, resGm[rowBase + off], len);
                PipeBarrier<PIPE_ALL>();

                Cast(f0, bf0, RoundMode::CAST_NONE, len);
                Cast(f1, bf1, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();

                Add(f0, f0, f1, len);
                PipeBarrier<PIPE_V>();

                Cast(bfOut, f0, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                DataCopy(xResGm[rowBase + off], bfOut, len);

                Cast(yRow[off], bfOut, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();

                Mul(f1, yRow[off], yRow[off], len);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(f0, f1, work, len);
                PipeBarrier<PIPE_ALL>();
                sumSq += f0.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }

            float meanSqEps = sumSq * invH + eps;
            Duplicate(f0, meanSqEps, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(f1, f0, 8);
            PipeBarrier<PIPE_ALL>();
            float rmsInv = f1.GetValue(0);
            rmsInv = rmsInv * (1.5f - 0.5f * meanSqEps * rmsInv * rmsInv);
            PipeBarrier<PIPE_ALL>();

            // Pass 2: y = x_res * rmsInv * weight in yRow, track row absmax
            float rowMax = 0.0f;
            for (int64_t off = 0; off < H; off += TILE_H) {
                int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                Muls(f0, yRow[off], rmsInv, len);
                PipeBarrier<PIPE_V>();
                Mul(yRow[off], f0, wRow[off], len);
                PipeBarrier<PIPE_V>();
                Abs(f1, yRow[off], len);
                PipeBarrier<PIPE_V>();
                ReduceMax<float>(f0, f1, work, len, false);
                PipeBarrier<PIPE_ALL>();
                float tMax = f0.GetValue(0);
                if (tMax > rowMax) rowMax = tMax;
                PipeBarrier<PIPE_ALL>();
            }

            float clampedMax = (rowMax < 1e-6f) ? 1e-6f : rowMax;
            float scale = clampedMax / 127.0f;
            float invScale = 127.0f / clampedMax;

            sc.SetValue(0, scale);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(scaleGm[row], sc, cp1f);
            PipeBarrier<PIPE_ALL>();

            // Pass 3: quantize yRow to int8 and write to GM
            for (int64_t off = 0; off < H; off += TILE_H) {
                int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                Muls(f0, yRow[off], invScale, len);
                PipeBarrier<PIPE_V>();
                Mins(f0, f0, 127.0f, len);
                PipeBarrier<PIPE_V>();
                Maxs(f0, f0, -127.0f, len);
                PipeBarrier<PIPE_V>();
                Cast(i32, f0, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_V>();
                Cast(f0, i32, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Cast(h16, f0, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
                Cast(i8, h16, RoundMode::CAST_RINT, len);
                PipeBarrier<PIPE_ALL>();
                if ((len & 31) == 0) {
                    DataCopy(qGm[rowBase + off], i8, len);
                } else {
                    DataCopyExtParams cpi8{1, static_cast<uint32_t>(len), 0, 0, 0};
                    DataCopyPad(qGm[rowBase + off], i8, cpi8);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, bfOutBuf;
    TBuf<TPosition::VECCALC> f0Buf, f1Buf, workBuf;
    TBuf<TPosition::VECCALC> i32Buf, h16Buf, i8Buf, scBuf;
    TBuf<TPosition::VECCALC> yRowBuf, wRowBuf;
    GlobalTensor<bfloat16_t> xGm, resGm, wGm, xResGm;
    GlobalTensor<int8_t> qGm;
    GlobalTensor<float> scaleGm;
    int64_t M, H;
    float eps;
};

extern "C" __global__ __aicore__ void fused_add_rmsnorm_int8_quant_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR q_out, GM_ADDR scale_out, GM_ADDR x_res_out,
    int64_t M, int64_t H, float eps) {
    FusedAddRmsNormInt8QuantOracle op;
    op.Init(x, residual, weight, q_out, scale_out, x_res_out, M, H, eps);
    op.Process();
}

void launch_fused_add_rmsnorm_int8_quant(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps) {
    fused_add_rmsnorm_int8_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(weight), reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(scale_out), reinterpret_cast<uint8_t*>(x_res_out),
        M, H, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def fused_add_rmsnorm_int8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.fused_add_rmsnorm_int8_quant(
        x.contiguous(), residual.contiguous(), weight.contiguous(), float(eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
