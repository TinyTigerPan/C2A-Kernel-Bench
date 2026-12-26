#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t CHUNK = 256;

class MarchingTetrahedraKernel {
public:
    __aicore__ inline MarchingTetrahedraKernel() {}

    __aicore__ inline void Init(
        GM_ADDR verts, GM_ADDR sdf, GM_ADDR tets,
        GM_ADDR tri_verts, GM_ADDR tri_counts,
        int64_t V, int64_t T) {
        vertsGm.SetGlobalBuffer((__gm__ float*)verts, V * 3);
        sdfGm.SetGlobalBuffer((__gm__ float*)sdf, V);
        tetsGm.SetGlobalBuffer((__gm__ int32_t*)tets, T * 4);
        triVertsGm.SetGlobalBuffer((__gm__ float*)tri_verts, T * 18);
        triCountsGm.SetGlobalBuffer((__gm__ int32_t*)tri_counts, T);
        this->V = V;
        this->T = T;

        pipe.InitBuffer(tetsBuf, CHUNK * 4 * sizeof(int32_t));
        pipe.InitBuffer(outVertsBuf, CHUNK * 18 * sizeof(float));
        pipe.InitBuffer(outCountsBuf, CHUNK * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        LocalTensor<int32_t> tetsLoc = tetsBuf.Get<int32_t>();
        LocalTensor<float> outVertsLoc = outVertsBuf.Get<float>();
        LocalTensor<int32_t> outCountsLoc = outCountsBuf.Get<int32_t>();

        const int8_t numTris[16] = {
            0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0
        };
        const int8_t triTable[16][6] = {
            {-1, -1, -1, -1, -1, -1},
            { 1,  0,  2, -1, -1, -1},
            { 4,  0,  3, -1, -1, -1},
            { 1,  4,  2,  1,  3,  4},
            { 3,  1,  5, -1, -1, -1},
            { 2,  3,  0,  2,  5,  3},
            { 1,  4,  0,  1,  5,  4},
            { 4,  2,  5, -1, -1, -1},
            { 4,  5,  2, -1, -1, -1},
            { 4,  1,  0,  4,  5,  1},
            { 3,  2,  0,  3,  5,  2},
            { 1,  3,  5, -1, -1, -1},
            { 4,  1,  2,  4,  3,  1},
            { 3,  0,  4, -1, -1, -1},
            { 2,  0,  1, -1, -1, -1},
            {-1, -1, -1, -1, -1, -1}
        };
        const int8_t edgeV0[6] = {0, 0, 0, 1, 1, 2};
        const int8_t edgeV1[6] = {1, 2, 3, 2, 3, 3};

        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        for (int64_t off = coreIdx * CHUNK; off < T; off += coreNum * CHUNK) {
            int32_t n = static_cast<int32_t>((T - off < CHUNK) ? (T - off) : CHUNK);
            int32_t outFloatPad = ((n * 18 + 63) / 64) * 64;

            DataCopyExtParams tCp{1, static_cast<uint32_t>(n * 4 * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(tetsLoc, tetsGm[off * 4], tCp, padI32);
            Duplicate(outVertsLoc, 0.0f, outFloatPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < n; ++i) {
                int32_t v0 = tetsLoc.GetValue(i * 4 + 0);
                int32_t v1 = tetsLoc.GetValue(i * 4 + 1);
                int32_t v2 = tetsLoc.GetValue(i * 4 + 2);
                int32_t v3 = tetsLoc.GetValue(i * 4 + 3);

                float s[4];
                s[0] = sdfGm.GetValue(v0);
                s[1] = sdfGm.GetValue(v1);
                s[2] = sdfGm.GetValue(v2);
                s[3] = sdfGm.GetValue(v3);

                int32_t code = ((s[0] > 0.0f) ? 1 : 0)
                             | ((s[1] > 0.0f) ? 2 : 0)
                             | ((s[2] > 0.0f) ? 4 : 0)
                             | ((s[3] > 0.0f) ? 8 : 0);

                int32_t ntri = static_cast<int32_t>(numTris[code]);
                outCountsLoc.SetValue(i, ntri);
                if (ntri == 0) continue;

                int32_t vid[4] = {v0, v1, v2, v3};
                float px[4], py[4], pz[4], sa[4];
                for (int32_t k = 0; k < 4; ++k) {
                    int64_t b3 = static_cast<int64_t>(vid[k]) * 3;
                    px[k] = vertsGm.GetValue(b3 + 0);
                    py[k] = vertsGm.GetValue(b3 + 1);
                    pz[k] = vertsGm.GetValue(b3 + 2);
                    sa[k] = (s[k] >= 0.0f) ? s[k] : -s[k];
                }

                int32_t corners = ntri * 3;
                int32_t base = i * 18;
                for (int32_t c = 0; c < corners; ++c) {
                    int32_t e = static_cast<int32_t>(triTable[code][c]);
                    int32_t a = static_cast<int32_t>(edgeV0[e]);
                    int32_t b = static_cast<int32_t>(edgeV1[e]);
                    float denom = sa[a] + sa[b];
                    if (denom < 1e-12f) denom = 1e-12f;
                    float invD = 1.0f / denom;
                    float wa = sa[b] * invD;
                    float wb = sa[a] * invD;
                    outVertsLoc.SetValue(base + c * 3 + 0, wa * px[a] + wb * px[b]);
                    outVertsLoc.SetValue(base + c * 3 + 1, wa * py[a] + wb * py[b]);
                    outVertsLoc.SetValue(base + c * 3 + 2, wa * pz[a] + wb * pz[b]);
                }
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams vOutCp{1, static_cast<uint32_t>(n * 18 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams cOutCp{1, static_cast<uint32_t>(n * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(triVertsGm[off * 18], outVertsLoc, vOutCp);
            DataCopyPad(triCountsGm[off], outCountsLoc, cOutCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tetsBuf, outVertsBuf, outCountsBuf;
    GlobalTensor<float> vertsGm, sdfGm, triVertsGm;
    GlobalTensor<int32_t> tetsGm, triCountsGm;
    int64_t V, T;
};

extern "C" __global__ __aicore__ void marching_tetrahedra_kernel(
    GM_ADDR verts, GM_ADDR sdf, GM_ADDR tets,
    GM_ADDR tri_verts, GM_ADDR tri_counts,
    int64_t V, int64_t T) {
    MarchingTetrahedraKernel op;
    op.Init(verts, sdf, tets, tri_verts, tri_counts, V, T);
    op.Process();
}

void launch_marching_tetrahedra(
    uint32_t blockDim, void* stream,
    void* verts, void* sdf, void* tets,
    void* tri_verts, void* tri_counts,
    int64_t V, int64_t T) {
    marching_tetrahedra_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(verts), reinterpret_cast<uint8_t*>(sdf),
        reinterpret_cast<uint8_t*>(tets), reinterpret_cast<uint8_t*>(tri_verts),
        reinterpret_cast<uint8_t*>(tri_counts), V, T);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def marching_tetrahedra_extract(
    verts: torch.Tensor,
    sdf: torch.Tensor,
    tets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.marching_tetrahedra_extract(
        verts.contiguous(),
        sdf.contiguous(),
        tets.contiguous(),
    )
SOL_EOF

bash build.sh
