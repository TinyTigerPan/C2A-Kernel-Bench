#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_NG = 96;
constexpr int32_t CHUNK = 512;

__aicore__ inline int32_t fast_floor(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (x < static_cast<float>(i)) ? (i - 1) : i;
}

__aicore__ inline int32_t wrap_mod(int32_t i, int32_t Ng) {
    int32_t r = i % Ng;
    return (r < 0) ? (r + Ng) : r;
}

__aicore__ inline void bspline4_weights(float u, float w[4]) {
    float u2 = u * u;
    float u3 = u2 * u;
    float om = 1.0f - u;
    constexpr float inv6 = 0.16666666666666666f;
    w[0] = (om * om * om) * inv6;
    w[1] = (3.0f * u3 - 6.0f * u2 + 4.0f) * inv6;
    w[2] = (-3.0f * u3 + 3.0f * u2 + 3.0f * u + 1.0f) * inv6;
    w[3] = u3 * inv6;
}

class PmeBsplineSpreadKernel {
public:
    __aicore__ inline PmeBsplineSpreadKernel() {}

    __aicore__ inline void Init(
        GM_ADDR coords, GM_ADDR charges, GM_ADDR grid,
        int32_t M, int32_t Ng) {
        coordGm.SetGlobalBuffer((__gm__ float*)coords, static_cast<int64_t>(M) * 3);
        qGm.SetGlobalBuffer((__gm__ float*)charges, M);
        gridGm.SetGlobalBuffer((__gm__ float*)grid, static_cast<int64_t>(Ng) * Ng * Ng);
        this->M = M;
        this->Ng = Ng;

        pipe.InitBuffer(planeBuf, MAX_NG * MAX_NG * sizeof(float)); // 36 KB
        pipe.InitBuffer(coordBuf, CHUNK * 3 * sizeof(float));       // 6 KB
        pipe.InitBuffer(qBuf, CHUNK * sizeof(float));               // 2 KB
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> plane = planeBuf.Get<float>();
        LocalTensor<float> coordLoc = coordBuf.Get<float>();
        LocalTensor<float> qLoc = qBuf.Get<float>();

        int32_t planeElems = Ng * Ng;
        int32_t planePad = ((planeElems + 63) / 64) * 64;

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyExtParams planeOutCp{1, static_cast<uint32_t>(planeElems * sizeof(float)), 0, 0, 0};

        // Partition contiguous axis-0 slices across 40 AIV cores:
        // zero float atomic races, 100% deterministic, single contiguous HBM writeback per slice.
        for (int32_t ix = coreIdx; ix < Ng; ix += coreNum) {
            Duplicate(plane, 0.0f, planePad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t off = 0; off < M; off += CHUNK) {
                int32_t n = (M - off < CHUNK) ? (M - off) : CHUNK;
                DataCopyExtParams cCp{1, static_cast<uint32_t>(n * 3 * sizeof(float)), 0, 0, 0};
                DataCopyExtParams qCp{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
                DataCopyPad(coordLoc, coordGm[static_cast<int64_t>(off) * 3], cCp, padF32);
                DataCopyPad(qLoc, qGm[off], qCp, padF32);
                PipeBarrier<PIPE_ALL>();

                for (int32_t m = 0; m < n; ++m) {
                    float cx = coordLoc.GetValue(m * 3 + 0);
                    int32_t fx = fast_floor(cx);
                    int32_t ix0 = wrap_mod(fx, Ng);
                    int32_t dx = ix - ix0;
                    if (dx < 0) dx += Ng;
                    if (dx >= 4) continue;

                    float q = qLoc.GetValue(m);
                    if (q == 0.0f) continue;

                    float ux = cx - static_cast<float>(fx);
                    float wx_arr[4];
                    bspline4_weights(ux, wx_arr);
                    float qx = q * wx_arr[dx];

                    float cy = coordLoc.GetValue(m * 3 + 1);
                    float cz = coordLoc.GetValue(m * 3 + 2);
                    int32_t fy = fast_floor(cy);
                    int32_t fz = fast_floor(cz);
                    int32_t iy0 = wrap_mod(fy, Ng);
                    int32_t iz0 = wrap_mod(fz, Ng);

                    float wy[4], wz[4];
                    bspline4_weights(cy - static_cast<float>(fy), wy);
                    bspline4_weights(cz - static_cast<float>(fz), wz);

                    int32_t iy[4], iz[4];
                    for (int32_t d = 0; d < 4; ++d) {
                        int32_t a = iy0 + d; iy[d] = (a >= Ng) ? (a - Ng) : a;
                        int32_t b = iz0 + d; iz[d] = (b >= Ng) ? (b - Ng) : b;
                    }

                    for (int32_t dy = 0; dy < 4; ++dy) {
                        float qxy = qx * wy[dy];
                        int32_t row = iy[dy] * Ng;
                        for (int32_t dz = 0; dz < 4; ++dz) {
                            int32_t idx = row + iz[dz];
                            plane.SetValue(idx, plane.GetValue(idx) + qxy * wz[dz]);
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            DataCopyPad(gridGm[static_cast<int64_t>(ix) * planeElems], plane, planeOutCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> planeBuf, coordBuf, qBuf;
    GlobalTensor<float> coordGm, qGm, gridGm;
    int32_t M, Ng;
};

extern "C" __global__ __aicore__ void pme_bspline_spread_kernel(
    GM_ADDR coords, GM_ADDR charges, GM_ADDR grid,
    int32_t M, int32_t Ng) {
    PmeBsplineSpreadKernel op;
    op.Init(coords, charges, grid, M, Ng);
    op.Process();
}

void launch_pme_bspline_spread(
    uint32_t blockDim, void* stream,
    void* coords, void* charges, void* grid,
    int32_t M, int32_t Ng) {
    pme_bspline_spread_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(coords), reinterpret_cast<uint8_t*>(charges),
        reinterpret_cast<uint8_t*>(grid), M, Ng);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def pme_bspline_spread(
    coords: torch.Tensor,
    charges: torch.Tensor,
    grid_size: int = 32,
) -> torch.Tensor:
    return c2a_ext.pme_bspline_spread(
        coords.contiguous(),
        charges.contiguous(),
        int(grid_size),
    )
SOL_EOF

bash build.sh
