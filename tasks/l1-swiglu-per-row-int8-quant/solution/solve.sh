#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_D = 512;
constexpr int32_t MAX_D = 16384;

class SwigluPerRowInt8QuantOracle {
public:
    __aicore__ inline SwigluPerRowInt8QuantOracle() {}

    __aicore__ inline void Init(
        GM_ADDR gate_up, GM_ADDR q_out, GM_ADDR scale_out,
        int64_t M, int64_t D) {
        gateUpGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate_up, M * 2 * D);
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_out, M * D);
        scaleGm.SetGlobalBuffer((__gm__ float*)scale_out, M);
        this->M = M;
        this->D = D;

        pipe.InitBuffer(bf0Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, TILE_D * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(f2Buf, TILE_D * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_D * sizeof(float));
        pipe.InitBuffer(i32Buf, TILE_D * sizeof(int32_t));
        pipe.InitBuffer(h16Buf, TILE_D * sizeof(half));
        pipe.InitBuffer(i8Buf, TILE_D * sizeof(int8_t));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
        pipe.InitBuffer(actRowBuf, MAX_D * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous 8-row-aligned partitioning across cores eliminates 32B scaleGm sharing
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
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> f2 = f2Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<int32_t> i32 = i32Buf.Get<int32_t>();
        LocalTensor<half> h16 = h16Buf.Get<half>();
        LocalTensor<int8_t> i8 = i8Buf.Get<int8_t>();
        LocalTensor<float> sc = scBuf.Get<float>();
        LocalTensor<float> actRow = actRowBuf.Get<float>();

        DataCopyExtParams cp1f{1, 4, 0, 0, 0};

        for (int64_t row = rowStart; row < rowEnd; ++row) {
            int64_t gateBase = row * (2 * D);
            int64_t upBase = gateBase + D;
            int64_t outBase = row * D;

            // Pass 1: compute act = silu(gate) * up into UB-resident actRow, track row absmax
            float rowMax = 0.0f;
            for (int64_t off = 0; off < D; off += TILE_D) {
                int32_t len = static_cast<int32_t>((D - off < TILE_D) ? (D - off) : TILE_D);
                DataCopy(bf0, gateUpGm[gateBase + off], len);
                DataCopy(bf1, gateUpGm[upBase + off], len);
                PipeBarrier<PIPE_ALL>();

                Cast(f0, bf0, RoundMode::CAST_NONE, len);  // gate
                Cast(f1, bf1, RoundMode::CAST_NONE, len);  // up
                PipeBarrier<PIPE_V>();

                Muls(f2, f0, -1.0f, len);
                PipeBarrier<PIPE_V>();
                Mins(f2, f2, 80.0f, len);
                PipeBarrier<PIPE_V>();
                Exp(f2, f2, len);
                PipeBarrier<PIPE_V>();
                Adds(f2, f2, 1.0f, len);
                PipeBarrier<PIPE_V>();
                Div(f0, f0, f2, len);
                PipeBarrier<PIPE_V>();
                Mul(actRow[off], f0, f1, len);
                PipeBarrier<PIPE_V>();

                Abs(f2, actRow[off], len);
                PipeBarrier<PIPE_V>();
                ReduceMax<float>(f0, f2, work, len, false);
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

            // Pass 2: quantize actRow to int8 and write to GM
            for (int64_t off = 0; off < D; off += TILE_D) {
                int32_t len = static_cast<int32_t>((D - off < TILE_D) ? (D - off) : TILE_D);
                Muls(f0, actRow[off], invScale, len);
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
                    DataCopy(qGm[outBase + off], i8, len);
                } else {
                    DataCopyExtParams cpi8{1, static_cast<uint32_t>(len), 0, 0, 0};
                    DataCopyPad(qGm[outBase + off], i8, cpi8);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf;
    TBuf<TPosition::VECCALC> f0Buf, f1Buf, f2Buf, workBuf;
    TBuf<TPosition::VECCALC> i32Buf, h16Buf, i8Buf, scBuf;
    TBuf<TPosition::VECCALC> actRowBuf;
    GlobalTensor<bfloat16_t> gateUpGm;
    GlobalTensor<int8_t> qGm;
    GlobalTensor<float> scaleGm;
    int64_t M, D;
};

extern "C" __global__ __aicore__ void swiglu_per_row_int8_quant_kernel(
    GM_ADDR gate_up, GM_ADDR q_out, GM_ADDR scale_out,
    int64_t M, int64_t D) {
    SwigluPerRowInt8QuantOracle op;
    op.Init(gate_up, q_out, scale_out, M, D);
    op.Process();
}

void launch_swiglu_per_row_int8_quant(
    uint32_t blockDim, void* stream,
    void* gate_up, void* q_out, void* scale_out,
    int64_t M, int64_t D) {
    swiglu_per_row_int8_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate_up),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(scale_out),
        M, D);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def swiglu_per_row_int8_quant(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.swiglu_per_row_int8_quant(gate_up.contiguous())
SOL_EOF

bash build.sh
python3 dev_bench.py
