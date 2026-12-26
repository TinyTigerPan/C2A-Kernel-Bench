#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline for Instant-NGP 3D Hash-Grid Encoding:
// Tiles points in chunks of TILE_N=256 (3 KB coords + 32 KB out in UB) and
// stages hash-table slices of CHUNK_E=8192 entries (64 KB) in UB via sequential
// DataCopy so random 8-corner prime-XOR hash lookups hit UB instead of HBM!
// Total UB = ~100 KB (< 192 KB). Zero GlobalTensor::GetValue() calls, zero <cmath>.
constexpr int32_t TILE_N = 256;
constexpr int32_t CHUNK_E = 8192; // 8192 * 2 floats * 4B = 64 KB
constexpr int32_t MAX_L = 16;

class HashGridOracle {
public:
    __aicore__ inline HashGridOracle() {}
    __aicore__ inline void Init(
        GM_ADDR coords, GM_ADDR embeddings, GM_ADDR resolutions, GM_ADDR out,
        int32_t N, int32_t L, int32_t T_hash) {
        coordsGm.SetGlobalBuffer((__gm__ float*)coords, static_cast<int64_t>(N) * 3);
        embGm.SetGlobalBuffer((__gm__ float*)embeddings, static_cast<int64_t>(L) * T_hash * 2);
        resGm.SetGlobalBuffer((__gm__ int32_t*)resolutions, L);
        outGm.SetGlobalBuffer((__gm__ float*)out, static_cast<int64_t>(N) * L * 2);
        this->N = N; this->L = L; this->T_hash = T_hash;

        pipe.InitBuffer(coordsBuf, TILE_N * 3 * sizeof(float));          // 3 KB
        pipe.InitBuffer(outBuf, TILE_N * MAX_L * 2 * sizeof(float));     // 32 KB
        pipe.InitBuffer(tableBuf, CHUNK_E * 2 * sizeof(float));          // 64 KB
        pipe.InitBuffer(resBuf, 64 * sizeof(int32_t));                   // 256 B
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t numTiles = (N + TILE_N - 1) / TILE_N;

        LocalTensor<float> coordsL = coordsBuf.Get<float>();
        LocalTensor<float> outL = outBuf.Get<float>();
        LocalTensor<float> tableL = tableBuf.Get<float>();
        LocalTensor<int32_t> resL = resBuf.Get<int32_t>();

        DataCopyExtParams dpRes{1, static_cast<uint32_t>(L * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padRes{false, 0, 0, 0};
        DataCopyPad(resL, resGm[0], dpRes, padRes);
        PipeBarrier<PIPE_ALL>();

        float scales[MAX_L];
        for (int32_t l = 0; l < L; ++l) {
            scales[l] = static_cast<float>(resL.GetValue(l) - 1);
        }

        uint32_t mask = static_cast<uint32_t>(T_hash - 1);
        int32_t outStride = L * 2;

        for (int32_t tile = coreIdx; tile < numTiles; tile += coreNum) {
            int32_t n0 = tile * TILE_N;
            int32_t curN = (n0 + TILE_N <= N) ? TILE_N : (N - n0);

            DataCopyExtParams dpCoords{1, static_cast<uint32_t>(curN * 3 * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padF{false, 0, 0, 0.0f};
            DataCopyPad(coordsL, coordsGm[static_cast<int64_t>(n0) * 3], dpCoords, padF);
            Duplicate(outL, 0.0f, TILE_N * MAX_L * 2);
            PipeBarrier<PIPE_ALL>();

            for (int32_t l = 0; l < L; ++l) {
                float sc = scales[l];
                int64_t lvlBase = static_cast<int64_t>(l) * T_hash * 2;
                for (int32_t c0 = 0; c0 < T_hash; c0 += CHUNK_E) {
                    int32_t cLen = (c0 + CHUNK_E <= T_hash) ? CHUNK_E : (T_hash - c0);
                    DataCopy(tableL, embGm[lvlBase + static_cast<int64_t>(c0) * 2], cLen * 2);
                    PipeBarrier<PIPE_ALL>();

                    uint32_t u0 = static_cast<uint32_t>(c0);
                    uint32_t u1 = static_cast<uint32_t>(c0 + cLen);
                    for (int32_t i = 0; i < curN; ++i) {
                        float px = coordsL.GetValue(i * 3 + 0) * sc;
                        float py = coordsL.GetValue(i * 3 + 1) * sc;
                        float pz = coordsL.GetValue(i * 3 + 2) * sc;

                        int32_t ix_s = static_cast<int32_t>(px);
                        if (static_cast<float>(ix_s) > px) --ix_s;
                        int32_t iy_s = static_cast<int32_t>(py);
                        if (static_cast<float>(iy_s) > py) --iy_s;
                        int32_t iz_s = static_cast<int32_t>(pz);
                        if (static_cast<float>(iz_s) > pz) --iz_s;

                        float fx = px - static_cast<float>(ix_s);
                        float fy = py - static_cast<float>(iy_s);
                        float fz = pz - static_cast<float>(iz_s);
                        float ox = 1.0f - fx, oy = 1.0f - fy, oz = 1.0f - fz;

                        uint32_t ix = static_cast<uint32_t>(ix_s);
                        uint32_t iy = static_cast<uint32_t>(iy_s);
                        uint32_t iz = static_cast<uint32_t>(iz_s);

                        uint32_t hy0 = iy * 2654435761u;
                        uint32_t hy1 = (iy + 1u) * 2654435761u;
                        uint32_t hz0 = iz * 805459861u;
                        uint32_t hz1 = (iz + 1u) * 805459861u;

                        float a0 = outL.GetValue(i * outStride + l * 2 + 0);
                        float a1 = outL.GetValue(i * outStride + l * 2 + 1);

                        uint32_t h;
                        float w;
                        // Corner 000
                        h = (ix ^ hy0 ^ hz0) & mask;
                        if (h >= u0 && h < u1) { w = ox * oy * oz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 100
                        h = ((ix + 1u) ^ hy0 ^ hz0) & mask;
                        if (h >= u0 && h < u1) { w = fx * oy * oz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 010
                        h = (ix ^ hy1 ^ hz0) & mask;
                        if (h >= u0 && h < u1) { w = ox * fy * oz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 110
                        h = ((ix + 1u) ^ hy1 ^ hz0) & mask;
                        if (h >= u0 && h < u1) { w = fx * fy * oz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 001
                        h = (ix ^ hy0 ^ hz1) & mask;
                        if (h >= u0 && h < u1) { w = ox * oy * fz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 101
                        h = ((ix + 1u) ^ hy0 ^ hz1) & mask;
                        if (h >= u0 && h < u1) { w = fx * oy * fz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 011
                        h = (ix ^ hy1 ^ hz1) & mask;
                        if (h >= u0 && h < u1) { w = ox * fy * fz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }
                        // Corner 111
                        h = ((ix + 1u) ^ hy1 ^ hz1) & mask;
                        if (h >= u0 && h < u1) { w = fx * fy * fz; uint32_t lh = (h - u0) << 1; a0 += w * tableL.GetValue(lh); a1 += w * tableL.GetValue(lh + 1); }

                        outL.SetValue(i * outStride + l * 2 + 0, a0);
                        outL.SetValue(i * outStride + l * 2 + 1, a1);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }

            DataCopyExtParams dpOut{1, static_cast<uint32_t>(curN * outStride * sizeof(float)), 0, 0, 0};
            DataCopyPad(outGm[static_cast<int64_t>(n0) * outStride], outL, dpOut);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> coordsBuf, outBuf, tableBuf, resBuf;
    GlobalTensor<float> coordsGm, embGm, outGm;
    GlobalTensor<int32_t> resGm;
    int32_t N, L, T_hash;
};

extern "C" __global__ __aicore__ void hashgrid_encode_kernel(
    GM_ADDR coords, GM_ADDR embeddings, GM_ADDR resolutions, GM_ADDR out,
    int32_t N, int32_t L, int32_t T_hash) {
    HashGridOracle op;
    op.Init(coords, embeddings, resolutions, out, N, L, T_hash);
    op.Process();
}

void launch_hashgrid_encode(
    uint32_t blockDim, void* stream,
    void* coords, void* embeddings, void* resolutions, void* out,
    int32_t N, int32_t L, int32_t T_hash) {
    hashgrid_encode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(embeddings),
        reinterpret_cast<uint8_t*>(resolutions), reinterpret_cast<uint8_t*>(out),
        N, L, T_hash);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def hashgrid_encode(
    coords: torch.Tensor,
    embeddings: torch.Tensor,
    resolutions: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.hashgrid_encode(
        coords.contiguous(), embeddings.contiguous(), resolutions.contiguous(),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
