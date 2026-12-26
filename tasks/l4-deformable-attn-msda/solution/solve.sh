#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: per-(b, q, m) contiguous C-channel DataCopy
// bursts + vector Axpy accumulation across L levels x P points (zero <cmath>!).
// Leaves substantial headroom for query-tiled loc/weight prefetching, upper-level
// pyramid UB caching, and MTE2/V double-buffering.
constexpr int32_t MAX_C = 128;
constexpr int32_t MAX_LP = 64;

__aicore__ inline int32_t floor_i32(float x) {
    int32_t i = static_cast<int32_t>(x);
    if (static_cast<float>(i) > x) i -= 1;
    return i;
}

class MsdaOracle {
public:
    __aicore__ inline MsdaOracle() {}
    __aicore__ inline void Init(
        GM_ADDR value, GM_ADDR spatial_shapes, GM_ADDR level_start_index,
        GM_ADDR sampling_locations, GM_ADDR attention_weights, GM_ADDR output,
        int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C) {
        int64_t totalQM = B * Q * M;
        valGm.SetGlobalBuffer((__gm__ float*)value, B * S * M * C);
        shapesGm.SetGlobalBuffer((__gm__ int64_t*)spatial_shapes, L * 2);
        startsGm.SetGlobalBuffer((__gm__ int64_t*)level_start_index, L);
        locGm.SetGlobalBuffer((__gm__ float*)sampling_locations, totalQM * L * P * 2);
        attGm.SetGlobalBuffer((__gm__ float*)attention_weights, totalQM * L * P);
        outGm.SetGlobalBuffer((__gm__ float*)output, totalQM * C);
        this->B = B; this->S = S; this->Q = Q;
        this->M = M; this->L = L; this->P = P; this->C = C;

        pipe.InitBuffer(shapesBuf, 32 * sizeof(int64_t));
        pipe.InitBuffer(startsBuf, 16 * sizeof(int64_t));
        pipe.InitBuffer(locBuf, MAX_LP * 2 * sizeof(float));
        pipe.InitBuffer(attBuf, MAX_LP * sizeof(float));
        pipe.InitBuffer(accBuf, MAX_C * sizeof(float));
        pipe.InitBuffer(tmpBuf, MAX_C * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalQM = B * Q * M;
        int32_t LP = L * P;
        int64_t qidStride = static_cast<int64_t>(M) * C;

        LocalTensor<int64_t> shapesL = shapesBuf.Get<int64_t>();
        LocalTensor<int64_t> startsL = startsBuf.Get<int64_t>();
        LocalTensor<float> locL = locBuf.Get<float>();
        LocalTensor<float> attL = attBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();

        DataCopyExtParams cpSh{1, static_cast<uint32_t>(L * 2 * sizeof(int64_t)), 0, 0, 0};
        DataCopyExtParams cpSt{1, static_cast<uint32_t>(L * sizeof(int64_t)), 0, 0, 0};
        DataCopyPadExtParams<int64_t> padI64{false, 0, 0, 0};
        DataCopyPad(shapesL, shapesGm, cpSh, padI64);
        DataCopyPad(startsL, startsGm, cpSt, padI64);
        PipeBarrier<PIPE_ALL>();

        int32_t shArr[16], swArr[16];
        int64_t stArr[16];
        for (int32_t l = 0; l < L; ++l) {
            shArr[l] = static_cast<int32_t>(shapesL.GetValue(l * 2 + 0));
            swArr[l] = static_cast<int32_t>(shapesL.GetValue(l * 2 + 1));
            stArr[l] = startsL.GetValue(l);
        }

        DataCopyExtParams cpLoc{1, static_cast<uint32_t>(LP * 2 * sizeof(float)), 0, 0, 0};
        DataCopyExtParams cpAtt{1, static_cast<uint32_t>(LP * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};

        for (int64_t qm = coreIdx; qm < totalQM; qm += coreNum) {
            int32_t m = static_cast<int32_t>(qm % M);
            int64_t b = (qm / M) / Q;
            int64_t valBatchBase = b * S * qidStride + static_cast<int64_t>(m) * C;

            DataCopyPad(locL, locGm[qm * LP * 2], cpLoc, padF);
            DataCopyPad(attL, attGm[qm * LP], cpAtt, padF);
            Duplicate(acc, 0.0f, C);
            PipeBarrier<PIPE_ALL>();

            int32_t lpIdx = 0;
            for (int32_t l = 0; l < L; ++l) {
                int32_t sh = shArr[l];
                int32_t sw = swArr[l];
                int64_t lvlBase = valBatchBase + stArr[l] * qidStride;
                int64_t hStride = static_cast<int64_t>(sw) * qidStride;
                for (int32_t p = 0; p < P; ++p) {
                    float locW = locL.GetValue(lpIdx * 2 + 0);
                    float locH = locL.GetValue(lpIdx * 2 + 1);
                    float wAtt = attL.GetValue(lpIdx);
                    lpIdx += 1;

                    float hIm = locH * static_cast<float>(sh) - 0.5f;
                    float wIm = locW * static_cast<float>(sw) - 0.5f;
                    if (hIm > -1.0f && wIm > -1.0f && hIm < static_cast<float>(sh) && wIm < static_cast<float>(sw)) {
                        int32_t hLow = floor_i32(hIm);
                        int32_t wLow = floor_i32(wIm);
                        int32_t hHigh = hLow + 1;
                        int32_t wHigh = wLow + 1;
                        float lh = hIm - static_cast<float>(hLow);
                        float lw = wIm - static_cast<float>(wLow);
                        float hh = 1.0f - lh;
                        float hw = 1.0f - lw;

                        if (hLow >= 0 && wLow >= 0) {
                            int64_t ptr = lvlBase + static_cast<int64_t>(hLow) * hStride + static_cast<int64_t>(wLow) * qidStride;
                            DataCopy(tmp, valGm[ptr], C);
                            PipeBarrier<PIPE_ALL>();
                            Axpy(acc, tmp, hh * hw * wAtt, C);
                            PipeBarrier<PIPE_V>();
                        }
                        if (hLow >= 0 && wHigh < sw) {
                            int64_t ptr = lvlBase + static_cast<int64_t>(hLow) * hStride + static_cast<int64_t>(wHigh) * qidStride;
                            DataCopy(tmp, valGm[ptr], C);
                            PipeBarrier<PIPE_ALL>();
                            Axpy(acc, tmp, hh * lw * wAtt, C);
                            PipeBarrier<PIPE_V>();
                        }
                        if (hHigh < sh && wLow >= 0) {
                            int64_t ptr = lvlBase + static_cast<int64_t>(hHigh) * hStride + static_cast<int64_t>(wLow) * qidStride;
                            DataCopy(tmp, valGm[ptr], C);
                            PipeBarrier<PIPE_ALL>();
                            Axpy(acc, tmp, lh * hw * wAtt, C);
                            PipeBarrier<PIPE_V>();
                        }
                        if (hHigh < sh && wHigh < sw) {
                            int64_t ptr = lvlBase + static_cast<int64_t>(hHigh) * hStride + static_cast<int64_t>(wHigh) * qidStride;
                            DataCopy(tmp, valGm[ptr], C);
                            PipeBarrier<PIPE_ALL>();
                            Axpy(acc, tmp, lh * lw * wAtt, C);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[qm * C], acc, C);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> shapesBuf, startsBuf, locBuf, attBuf, accBuf, tmpBuf;
    GlobalTensor<float> valGm, locGm, attGm, outGm;
    GlobalTensor<int64_t> shapesGm, startsGm;
    int64_t B, S, Q;
    int32_t M, L, P, C;
};

extern "C" __global__ __aicore__ void deformable_attn_msda_kernel(
    GM_ADDR value, GM_ADDR spatial_shapes, GM_ADDR level_start_index,
    GM_ADDR sampling_locations, GM_ADDR attention_weights, GM_ADDR output,
    int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C) {
    MsdaOracle op;
    op.Init(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, output,
            B, S, Q, M, L, P, C);
    op.Process();
}

void launch_deformable_attn_msda(
    uint32_t blockDim, void* stream,
    void* value, void* spatial_shapes, void* level_start_index,
    void* sampling_locations, void* attention_weights, void* output,
    int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C) {
    deformable_attn_msda_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(value), reinterpret_cast<uint8_t*>(spatial_shapes),
        reinterpret_cast<uint8_t*>(level_start_index), reinterpret_cast<uint8_t*>(sampling_locations),
        reinterpret_cast<uint8_t*>(attention_weights), reinterpret_cast<uint8_t*>(output),
        B, S, Q, M, L, P, C);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def deformable_attn_msda(
    value: torch.Tensor,
    spatial_shapes: torch.Tensor,
    level_start_index: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.deformable_attn_msda(
        value.contiguous(), spatial_shapes.contiguous(), level_start_index.contiguous(),
        sampling_locations.contiguous(), attention_weights.contiguous(),
    )

SOL_EOF

bash build.sh
python3 dev_bench.py
