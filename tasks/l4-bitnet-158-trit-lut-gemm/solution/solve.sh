#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t K_TILE = 160;   // 32 groups of 5 trits
constexpr int32_t G_TILE = 32;    // 32 packed bytes per tile
constexpr int32_t LUT_N  = 243;   // 3^5 states
constexpr int32_t N_CHUNK = 8;    // 8 channels gathered at once (8*32 = 256 bytes)
constexpr int32_t N_TILE_MAX = 256; // max channels accumulated in UB at once

class BitNetTritLutOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR w_packed, GM_ADDR w_scale, GM_ADDR out,
        int64_t M, int64_t N, int64_t K) {
        int64_t K5 = K / 5;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, M * K);
        wGm.SetGlobalBuffer((__gm__ uint8_t*)w_packed, N * K5);
        sGm.SetGlobalBuffer((__gm__ float*)w_scale, N);
        oGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, M * N);
        this->M = M; this->N = N; this->K = K; this->K5 = K5;

        // Total UB ~ 40 KB (well inside 192 KB)
        pipe.InitBuffer(lutBuf,    LUT_N * G_TILE * sizeof(float));     // 31,104 B
        pipe.InitBuffer(xBf16Buf,  K_TILE * sizeof(bfloat16_t));        // 320 B
        pipe.InitBuffer(xF32Buf,   K_TILE * sizeof(float));             // 640 B
        pipe.InitBuffer(xvBuf,     5 * G_TILE * sizeof(float));         // 640 B
        pipe.InitBuffer(wU8Buf,    N_CHUNK * G_TILE * sizeof(uint8_t)); // 256 B
        pipe.InitBuffer(wHalfBuf,  N_CHUNK * G_TILE * sizeof(half));    // 512 B
        pipe.InitBuffer(wOffBuf,   N_CHUNK * G_TILE * sizeof(int32_t)); // 1024 B
        pipe.InitBuffer(gOffBuf,   N_CHUNK * G_TILE * sizeof(int32_t)); // 1024 B
        pipe.InitBuffer(valsBuf,   N_CHUNK * G_TILE * sizeof(float));   // 1024 B
        pipe.InitBuffer(sum8Buf,   N_CHUNK * sizeof(float));            // 32 B
        pipe.InitBuffer(accBuf,    N_TILE_MAX * sizeof(float));         // 1024 B
        pipe.InitBuffer(scaleBuf,  N_TILE_MAX * sizeof(float));         // 1024 B
        pipe.InitBuffer(outBfBuf,  N_TILE_MAX * sizeof(bfloat16_t));    // 512 B
    }

    __aicore__ inline void BuildLut32(
        LocalTensor<float>& xF32,
        LocalTensor<float>& xv,
        LocalTensor<float>& lut) {
        // De-interleave 160 activations into 5 aligned 32-float vectors
        for (int32_t g = 0; g < G_TILE; ++g) {
            xv.SetValue(0 * G_TILE + g, xF32.GetValue(g * 5 + 0));
            xv.SetValue(1 * G_TILE + g, xF32.GetValue(g * 5 + 1));
            xv.SetValue(2 * G_TILE + g, xF32.GetValue(g * 5 + 2));
            xv.SetValue(3 * G_TILE + g, xF32.GetValue(g * 5 + 3));
            xv.SetValue(4 * G_TILE + g, xF32.GetValue(g * 5 + 4));
        }
        PipeBarrier<PIPE_ALL>();

        // Ternary tree expansion in pure 32-wide SIMD: 1 -> 3 -> 9 -> 27 -> 81 -> 243
        // b = sum_{i=0..4} (t_i + 1) * 3^i => digit 0: -x_i, digit 1: 0, digit 2: +x_i
        Duplicate(lut, 0.0f, G_TILE);
        PipeBarrier<PIPE_V>();
        int32_t p = 1;
        for (int32_t i = 0; i < 5; ++i) {
            LocalTensor<float> xi = xv[i * G_TILE];
            for (int32_t j = 0; j < p; ++j) {
                Add(lut[(2 * p + j) * G_TILE], lut[j * G_TILE], xi, G_TILE);
                Adds(lut[(1 * p + j) * G_TILE], lut[j * G_TILE], 0.0f, G_TILE);
                Sub(lut[j * G_TILE], lut[j * G_TILE], xi, G_TILE);
            }
            PipeBarrier<PIPE_V>();
            p *= 3;
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();

        LocalTensor<float> lut = lutBuf.Get<float>();
        LocalTensor<bfloat16_t> xBf16 = xBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> xF32 = xF32Buf.Get<float>();
        LocalTensor<float> xv = xvBuf.Get<float>();
        LocalTensor<uint8_t> wU8 = wU8Buf.Get<uint8_t>();
        LocalTensor<half> wHalf = wHalfBuf.Get<half>();
        LocalTensor<int32_t> wI32 = wOffBuf.Get<int32_t>();
        LocalTensor<uint32_t> wU32 = wOffBuf.Get<uint32_t>();
        LocalTensor<int32_t> gOff = gOffBuf.Get<int32_t>();
        LocalTensor<float> vals = valsBuf.Get<float>();
        LocalTensor<float> sum8 = sum8Buf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> scale = scaleBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf = outBfBuf.Get<bfloat16_t>();

        // Precompute group byte offsets: gOff[dn * 32 + g] = g * 4
        for (int32_t dn = 0; dn < N_CHUNK; ++dn) {
            for (int32_t g = 0; g < G_TILE; ++g) {
                gOff.SetValue(dn * G_TILE + g, g * 4);
            }
        }
        PipeBarrier<PIPE_ALL>();

        // Partition output tiles of (m, nTile) of size up to N_TILE_MAX (16-aligned!)
        // Choose tile size so we maximize parallelism across all 40 cores AND amortize LUT build
        int64_t nTileSize = N_TILE_MAX;
        int64_t minTilesPerM = (40 + M - 1) / M;
        int64_t targetN = ((N / minTilesPerM) / 16) * 16;
        if (targetN < 16) targetN = 16;
        if (targetN < nTileSize) nTileSize = targetN;

        int64_t nTiles = (N + nTileSize - 1) / nTileSize;
        int64_t totalTasks = M * nTiles;

        for (int64_t tid = cid; tid < totalTasks; tid += cnum) {
            int64_t m = tid / nTiles;
            int64_t nt = tid % nTiles;
            int64_t nStart = nt * nTileSize;
            int64_t curN = N - nStart;
            if (curN > nTileSize) curN = nTileSize;
            int64_t curN_pad8 = ((curN + 7) / 8) * 8;

            Duplicate(acc, 0.0f, static_cast<int32_t>(curN_pad8));
            PipeBarrier<PIPE_V>();

            for (int64_t k0 = 0; k0 < K; k0 += K_TILE) {
                int64_t g0 = k0 / 5;
                DataCopy(xBf16, xGm[m * K + k0], K_TILE);
                PipeBarrier<PIPE_ALL>();
                Cast(xF32, xBf16, RoundMode::CAST_NONE, K_TILE);
                PipeBarrier<PIPE_ALL>();

                BuildLut32(xF32, xv, lut);

                for (int64_t dn0 = 0; dn0 < curN; dn0 += N_CHUNK) {
                    int64_t chunk = curN - dn0;
                    if (chunk > N_CHUNK) chunk = N_CHUNK;
                    for (int64_t c = 0; c < chunk; ++c) {
                        DataCopy(wU8[c * G_TILE], wGm[(nStart + dn0 + c) * K5 + g0], G_TILE);
                    }
                    PipeBarrier<PIPE_ALL>();

                    int32_t elems = static_cast<int32_t>(chunk * G_TILE);
                    Cast(wHalf, wU8, RoundMode::CAST_NONE, elems);
                    PipeBarrier<PIPE_V>();
                    Cast(wI32, wHalf, RoundMode::CAST_RINT, elems);
                    PipeBarrier<PIPE_V>();
                    // byte offset into lut[243][32]: b * 128 + g * 4
                    ShiftLeft(wI32, wI32, 7, elems);
                    PipeBarrier<PIPE_V>();
                    Add(wI32, wI32, gOff, elems);
                    PipeBarrier<PIPE_V>();

                    Gather(vals, lut, wU32, 0u, static_cast<uint32_t>(elems));
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(sum8, vals, G_TILE, static_cast<int32_t>(chunk), 1, 1, 4);
                    PipeBarrier<PIPE_V>();
                    Add(acc[dn0], acc[dn0], sum8, static_cast<int32_t>(chunk));
                    PipeBarrier<PIPE_V>();
                }
            }

            // Apply per-channel scale, cast to BF16, write out[m, nStart : nStart + curN]
            DataCopy(scale, sGm[nStart], static_cast<int32_t>(curN_pad8));
            PipeBarrier<PIPE_ALL>();
            Mul(acc, acc, scale, static_cast<int32_t>(curN_pad8));
            PipeBarrier<PIPE_V>();
            Cast(outBf, acc, RoundMode::CAST_RINT, static_cast<int32_t>(curN_pad8));
            PipeBarrier<PIPE_ALL>();
            DataCopy(oGm[m * N + nStart], outBf, static_cast<int32_t>(curN));
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> lutBuf, xBf16Buf, xF32Buf, xvBuf;
    TBuf<TPosition::VECCALC> wU8Buf, wHalfBuf, wOffBuf, gOffBuf, valsBuf, sum8Buf;
    TBuf<TPosition::VECCALC> accBuf, scaleBuf, outBfBuf;
    GlobalTensor<bfloat16_t> xGm, oGm;
    GlobalTensor<uint8_t> wGm;
    GlobalTensor<float> sGm;
    int64_t M, N, K, K5;
};

extern "C" __global__ __aicore__ void bitnet_trit_lut_gemm_kernel(
    GM_ADDR x, GM_ADDR w_packed, GM_ADDR w_scale, GM_ADDR out,
    int64_t M, int64_t N, int64_t K) {
    BitNetTritLutOracle op;
    op.Init(x, w_packed, w_scale, out, M, N, K);
    op.Process();
}

void launch_bitnet_trit_lut_gemm(
    uint32_t blockDim, void* stream,
    void* x, void* w_packed, void* w_scale, void* out,
    int64_t M, int64_t N, int64_t K) {
    bitnet_trit_lut_gemm_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(w_packed),
        reinterpret_cast<uint8_t*>(w_scale), reinterpret_cast<uint8_t*>(out),
        M, N, K);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def forward(x: torch.Tensor, w_packed: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    return c2a_ext.bitnet_158_trit_gemm_forward(x, w_packed, w_scale)
SOL_EOF

bash build.sh
python3 dev_bench.py
