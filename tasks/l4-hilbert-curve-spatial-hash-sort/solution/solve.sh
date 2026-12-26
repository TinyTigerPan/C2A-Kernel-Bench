#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t P_TILE = 2048;

__aicore__ inline uint64_t split3_20(uint32_t a) {
    uint64_t x = a & 0x1fffffu;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8))  & 0x100f00f00f00f00fULL;
    x = (x | (x << 4))  & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

class Hilbert3dOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR points, GM_ADDR aabb_min, GM_ADDR aabb_max, GM_ADDR hilbert_keys,
        int32_t N_, int32_t bits_) {
        N = N_;
        bits = bits_;
        ptsGm.SetGlobalBuffer((__gm__ float*)points, static_cast<uint32_t>(N) * 3);
        minGm.SetGlobalBuffer((__gm__ float*)aabb_min, 3);
        maxGm.SetGlobalBuffer((__gm__ float*)aabb_max, 3);
        outGm.SetGlobalBuffer((__gm__ int64_t*)hilbert_keys, static_cast<uint32_t>(N));

        pipe.InitBuffer(ptsBuf, P_TILE * 3 * sizeof(float));
        pipe.InitBuffer(outBuf, P_TILE * sizeof(int64_t));
        pipe.InitBuffer(boxBuf, 16 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalTiles = (N + P_TILE - 1) / P_TILE;

        LocalTensor<float> ptsUb = ptsBuf.Get<float>();
        LocalTensor<int64_t> outUb = outBuf.Get<int64_t>();
        LocalTensor<float> boxUb = boxBuf.Get<float>();

        DataCopyExtParams boxParams{1, 3 * sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> fPad{false, 0, 0, 0};
        DataCopyPad(boxUb[0], minGm, boxParams, fPad);
        DataCopyPad(boxUb[8], maxGm, boxParams, fPad);
        PipeBarrier<PIPE_ALL>();

        float mn0 = boxUb.GetValue(0), mn1 = boxUb.GetValue(1), mn2 = boxUb.GetValue(2);
        float ex0 = boxUb.GetValue(8) - mn0;
        float ex1 = boxUb.GetValue(9) - mn1;
        float ex2 = boxUb.GetValue(10) - mn2;
        float scale = static_cast<float>(1 << bits);
        uint32_t max_c = (1u << bits) - 1u;
        uint32_t M = 1u << (bits - 1);

        for (int32_t tid = coreIdx; tid < totalTiles; tid += coreNum) {
            int32_t pStart = tid * P_TILE;
            int32_t pCnt = N - pStart;
            if (pCnt > P_TILE) pCnt = P_TILE;

            DataCopyExtParams inParams{1, static_cast<uint32_t>(pCnt * 3 * sizeof(float)), 0, 0, 0};
            DataCopyPad(ptsUb, ptsGm[static_cast<int64_t>(pStart) * 3], inParams, fPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < pCnt; ++i) {
                float u0 = (ptsUb.GetValue(i * 3 + 0) - mn0) / ex0;
                float u1 = (ptsUb.GetValue(i * 3 + 1) - mn1) / ex1;
                float u2 = (ptsUb.GetValue(i * 3 + 2) - mn2) / ex2;
                if (u0 < 0.0f) u0 = 0.0f; else if (u0 > 1.0f) u0 = 1.0f;
                if (u1 < 0.0f) u1 = 0.0f; else if (u1 > 1.0f) u1 = 1.0f;
                if (u2 < 0.0f) u2 = 0.0f; else if (u2 > 1.0f) u2 = 1.0f;

                int32_t q0 = static_cast<int32_t>(u0 * scale);
                int32_t q1 = static_cast<int32_t>(u1 * scale);
                int32_t q2 = static_cast<int32_t>(u2 * scale);
                uint32_t x0 = static_cast<uint32_t>(q0 < 0 ? 0 : q0);
                uint32_t x1 = static_cast<uint32_t>(q1 < 0 ? 0 : q1);
                uint32_t x2 = static_cast<uint32_t>(q2 < 0 ? 0 : q2);
                if (x0 > max_c) x0 = max_c;
                if (x1 > max_c) x1 = max_c;
                if (x2 > max_c) x2 = max_c;

                // Skilling (2004) 3D AxestoTranspose Gray-code Hilbert transformation
                for (uint32_t Q = M; Q > 1u; Q >>= 1) {
                    uint32_t P = Q - 1u;
                    if (x0 & Q) {
                        x0 ^= P;
                    }
                    if (x1 & Q) {
                        x0 ^= P;
                    } else {
                        uint32_t t1 = (x0 ^ x1) & P;
                        x0 ^= t1;
                        x1 ^= t1;
                    }
                    if (x2 & Q) {
                        x0 ^= P;
                    } else {
                        uint32_t t2 = (x0 ^ x2) & P;
                        x0 ^= t2;
                        x2 ^= t2;
                    }
                }
                x1 ^= x0;
                x2 ^= x1;
                uint32_t t = 0u;
                for (uint32_t Q = M; Q > 1u; Q >>= 1) {
                    if (x2 & Q) t ^= (Q - 1u);
                }
                x0 ^= t;
                x1 ^= t;
                x2 ^= t;

                uint64_t key = (split3_20(x0) << 2) | (split3_20(x1) << 1) | split3_20(x2);
                outUb.SetValue(i, static_cast<int64_t>(key));
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParams{1, static_cast<uint32_t>(pCnt * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(outGm[pStart], outUb, outParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> ptsBuf, outBuf, boxBuf;
    GlobalTensor<float> ptsGm, minGm, maxGm;
    GlobalTensor<int64_t> outGm;
    int32_t N, bits;
};

extern "C" __global__ __aicore__ void hilbert_3d_kernel(
    GM_ADDR points, GM_ADDR aabb_min, GM_ADDR aabb_max, GM_ADDR hilbert_keys,
    int32_t N, int32_t bits) {
    Hilbert3dOracle op;
    op.Init(points, aabb_min, aabb_max, hilbert_keys, N, bits);
    op.Process();
}

void launch_hilbert_3d(
    uint32_t blockDim, void* stream,
    void* points, void* aabb_min, void* aabb_max, void* hilbert_keys,
    int32_t N, int32_t bits) {
    hilbert_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(points),
        reinterpret_cast<uint8_t*>(aabb_min),
        reinterpret_cast<uint8_t*>(aabb_max),
        reinterpret_cast<uint8_t*>(hilbert_keys),
        N, bits);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def hilbert_curve_spatial_hash(
    points: torch.Tensor, aabb_min: torch.Tensor, aabb_max: torch.Tensor, bits: int = 20) -> torch.Tensor:
    return c2a_ext.hilbert_curve_spatial_hash(points, aabb_min, aabb_max, bits)
SOL_EOF

bash build.sh
python3 dev_bench.py
