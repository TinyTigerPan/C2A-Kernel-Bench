#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline for 3D Submanifold Sparse Convolution:
// Tiles output voxels in TILE_N=32 chunks across 40 AI Cores, loads W[k] ONCE
// per active offset k into UB (reused across all active voxels in the tile!),
// accumulates in FP32 UB via Axpy, and writes BF16 out with zero intermediate HBM buffers!
// Leaves huge headroom for Cube Matmul Gather-GEMM-Scatter grouped by offset k!
constexpr int32_t TILE_N = 32;
constexpr int32_t MAX_C = 128;

class SpConvSubm3DOracle {
public:
    __aicore__ inline SpConvSubm3DOracle() {}
    __aicore__ inline void Init(
        GM_ADDR features, GM_ADDR weight, GM_ADDR bias, GM_ADDR neighbor_idx, GM_ADDR out,
        int32_t N, int32_t C_in, int32_t C_out) {
        featGm.SetGlobalBuffer((__gm__ bfloat16_t*)features, static_cast<int64_t>(N) * C_in);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight, static_cast<int64_t>(27) * C_in * C_out);
        biasGm.SetGlobalBuffer((__gm__ bfloat16_t*)bias, C_out);
        nbrGm.SetGlobalBuffer((__gm__ int32_t*)neighbor_idx, static_cast<int64_t>(N) * 27);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, static_cast<int64_t>(N) * C_out);
        this->N = N; this->C_in = C_in; this->C_out = C_out;

        pipe.InitBuffer(outAccBuf, TILE_N * MAX_C * sizeof(float));       // 16 KB
        pipe.InitBuffer(outBfBuf, TILE_N * MAX_C * sizeof(bfloat16_t));   // 8 KB
        pipe.InitBuffer(nbrBuf, TILE_N * 32 * sizeof(int32_t));           // 4 KB
        pipe.InitBuffer(wBfBuf, MAX_C * MAX_C * sizeof(bfloat16_t));      // 32 KB
        pipe.InitBuffer(wF32Buf, MAX_C * MAX_C * sizeof(float));          // 64 KB
        pipe.InitBuffer(featBfBuf, MAX_C * sizeof(bfloat16_t));           // 256 B
        pipe.InitBuffer(featF32Buf, MAX_C * sizeof(float));               // 512 B
        pipe.InitBuffer(biasBfBuf, MAX_C * sizeof(bfloat16_t));           // 256 B
        pipe.InitBuffer(biasF32Buf, MAX_C * sizeof(float));               // 512 B
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t numTiles = (N + TILE_N - 1) / TILE_N;

        LocalTensor<float> outAcc = outAccBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();
        LocalTensor<int32_t> nbrL = nbrBuf.Get<int32_t>();
        LocalTensor<bfloat16_t> wBf = wBfBuf.Get<bfloat16_t>();
        LocalTensor<float> wF32 = wF32Buf.Get<float>();
        LocalTensor<bfloat16_t> featBf = featBfBuf.Get<bfloat16_t>();
        LocalTensor<float> featF32 = featF32Buf.Get<float>();
        LocalTensor<bfloat16_t> biasBf = biasBfBuf.Get<bfloat16_t>();
        LocalTensor<float> biasF32 = biasF32Buf.Get<float>();

        DataCopy(biasBf, biasGm[0], C_out);
        PipeBarrier<PIPE_ALL>();
        Cast(biasF32, biasBf, RoundMode::CAST_NONE, C_out);
        PipeBarrier<PIPE_V>();

        DataCopyPadExtParams<int32_t> padI{false, 0, 0, -1};
        int32_t wSize = C_in * C_out;

        for (int32_t tile = coreIdx; tile < numTiles; tile += coreNum) {
            int32_t n0 = tile * TILE_N;
            int32_t curN = (n0 + TILE_N <= N) ? TILE_N : (N - n0);

            DataCopyExtParams dpNbr{1, static_cast<uint32_t>(curN * 27 * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(nbrL, nbrGm[static_cast<int64_t>(n0) * 27], dpNbr, padI);
            for (int32_t t = 0; t < curN; ++t) {
                Adds(outAcc[t * C_out], biasF32, 0.0f, C_out);
            }
            PipeBarrier<PIPE_ALL>();

            for (int32_t k = 0; k < 27; ++k) {
                bool anyActive = false;
                for (int32_t t = 0; t < curN; ++t) {
                    if (nbrL.GetValue(t * 27 + k) >= 0) {
                        anyActive = true;
                        break;
                    }
                }
                if (!anyActive) continue;

                DataCopy(wBf, wGm[static_cast<int64_t>(k) * wSize], wSize);
                PipeBarrier<PIPE_ALL>();
                Cast(wF32, wBf, RoundMode::CAST_NONE, wSize);
                PipeBarrier<PIPE_V>();

                for (int32_t t = 0; t < curN; ++t) {
                    int32_t nb = nbrL.GetValue(t * 27 + k);
                    if (nb < 0) continue;
                    DataCopy(featBf, featGm[static_cast<int64_t>(nb) * C_in], C_in);
                    PipeBarrier<PIPE_ALL>();
                    Cast(featF32, featBf, RoundMode::CAST_NONE, C_in);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t ci = 0; ci < C_in; ++ci) {
                        float fv = featF32.GetValue(ci);
                        Axpy(outAcc[t * C_out], wF32[ci * C_out], fv, C_out);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            Cast(outBf, outAcc, RoundMode::CAST_RINT, curN * C_out);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[static_cast<int64_t>(n0) * C_out], outBf, curN * C_out);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> outAccBuf, outBfBuf, nbrBuf, wBfBuf, wF32Buf, featBfBuf, featF32Buf, biasBfBuf, biasF32Buf;
    GlobalTensor<bfloat16_t> featGm, wGm, biasGm, outGm;
    GlobalTensor<int32_t> nbrGm;
    int32_t N, C_in, C_out;
};

extern "C" __global__ __aicore__ void spconv_submanifold_3d_kernel(
    GM_ADDR features, GM_ADDR weight, GM_ADDR bias, GM_ADDR neighbor_idx, GM_ADDR out,
    int32_t N, int32_t C_in, int32_t C_out) {
    SpConvSubm3DOracle op;
    op.Init(features, weight, bias, neighbor_idx, out, N, C_in, C_out);
    op.Process();
}

void launch_spconv_submanifold_3d(
    uint32_t blockDim, void* stream,
    void* features, void* weight, void* bias, void* neighbor_idx, void* out,
    int32_t N, int32_t C_in, int32_t C_out) {
    spconv_submanifold_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(features), reinterpret_cast<uint8_t*>(weight),
        reinterpret_cast<uint8_t*>(bias), reinterpret_cast<uint8_t*>(neighbor_idx),
        reinterpret_cast<uint8_t*>(out), N, C_in, C_out);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def spconv_submanifold_3d(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    neighbor_idx: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.spconv_submanifold_3d(
        features.contiguous(), weight.contiguous(), bias.contiguous(), neighbor_idx.contiguous(),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
