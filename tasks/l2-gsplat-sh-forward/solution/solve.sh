#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline: TILE_N=64 Gaussians per block, vectorizes
// 16 SH basis polynomials & normalization in 64-lane FP32 SIMD, with simple
// scalar AoS<->SoA unpack/pack in UB (leaving GatherMask/double-buffer headroom).
constexpr int32_t TILE_N = 64;

class GsplatSHForwardOracle {
public:
    __aicore__ inline GsplatSHForwardOracle() {}
    __aicore__ inline void Init(GM_ADDR dirs, GM_ADDR coeffs, GM_ADDR colors, int64_t N) {
        dirsGm.SetGlobalBuffer((__gm__ float*)dirs, N * 3);
        coeffsGm.SetGlobalBuffer((__gm__ float*)coeffs, N * 48);
        colorsGm.SetGlobalBuffer((__gm__ float*)colors, N * 3);
        this->N = N;

        pipe.InitBuffer(dirsBuf, TILE_N * 3 * sizeof(float));
        pipe.InitBuffer(coeffsBuf, TILE_N * 48 * sizeof(float));
        pipe.InitBuffer(outBuf, TILE_N * 3 * sizeof(float));
        pipe.InitBuffer(xBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(yBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(zBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(t0Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(t1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(t2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(z2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(fc1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(fs1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(fc2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(fs2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp0BBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp0CBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp1BBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(basisBuf, 16 * TILE_N * sizeof(float));
        pipe.InitBuffer(rBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(gBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(bBuf, TILE_N * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numTiles = (N + TILE_N - 1) / TILE_N;

        LocalTensor<float> dirsL = dirsBuf.Get<float>();
        LocalTensor<float> coeffsL = coeffsBuf.Get<float>();
        LocalTensor<float> outL = outBuf.Get<float>();
        LocalTensor<float> x = xBuf.Get<float>();
        LocalTensor<float> y = yBuf.Get<float>();
        LocalTensor<float> z = zBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> t2 = t2Buf.Get<float>();
        LocalTensor<float> z2 = z2Buf.Get<float>();
        LocalTensor<float> fc1 = fc1Buf.Get<float>();
        LocalTensor<float> fs1 = fs1Buf.Get<float>();
        LocalTensor<float> fc2 = fc2Buf.Get<float>();
        LocalTensor<float> fs2 = fs2Buf.Get<float>();
        LocalTensor<float> tmp0B = tmp0BBuf.Get<float>();
        LocalTensor<float> tmp0C = tmp0CBuf.Get<float>();
        LocalTensor<float> tmp1B = tmp1BBuf.Get<float>();
        LocalTensor<float> basis = basisBuf.Get<float>();
        LocalTensor<float> accR = rBuf.Get<float>();
        LocalTensor<float> accG = gBuf.Get<float>();
        LocalTensor<float> accB = bBuf.Get<float>();

        for (int64_t tile = coreIdx; tile < numTiles; tile += coreNum) {
            int64_t start = tile * TILE_N;
            int32_t cnt = static_cast<int32_t>((N - start < TILE_N) ? (N - start) : TILE_N);

            if (cnt == TILE_N) {
                DataCopy(dirsL, dirsGm[start * 3], TILE_N * 3);
                DataCopy(coeffsL, coeffsGm[start * 48], TILE_N * 48);
            } else {
                DataCopyExtParams dpD{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyExtParams dpC{1, static_cast<uint32_t>(cnt * 48 * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padP{false, 0, 0, 0.0f};
                DataCopyPad(dirsL, dirsGm[start * 3], dpD, padP);
                DataCopyPad(coeffsL, coeffsGm[start * 48], dpC, padP);
            }
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                x.SetValue(i, dirsL.GetValue(i * 3 + 0));
                y.SetValue(i, dirsL.GetValue(i * 3 + 1));
                z.SetValue(i, dirsL.GetValue(i * 3 + 2));
            }
            for (int32_t i = cnt; i < TILE_N; ++i) {
                x.SetValue(i, 1.0f); y.SetValue(i, 0.0f); z.SetValue(i, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();

            // Normalize dirs via vector Rsqrt + 1 Newton-Raphson step
            Mul(t0, x, x, TILE_N);
            Mul(t1, y, y, TILE_N);
            Mul(t2, z, z, TILE_N);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, t1, TILE_N);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, t2, TILE_N);
            PipeBarrier<PIPE_V>();
            Maxs(t0, t0, 1e-12f, TILE_N);
            PipeBarrier<PIPE_V>();
            Rsqrt(t1, t0, TILE_N);
            PipeBarrier<PIPE_V>();
            // NR: t1 = t1 * (1.5 - 0.5 * t0 * t1 * t1)
            Mul(t2, t1, t1, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(t2, t2, t0, TILE_N);
            PipeBarrier<PIPE_V>();
            Muls(t2, t2, -0.5f, TILE_N);
            PipeBarrier<PIPE_V>();
            Adds(t2, t2, 1.5f, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(t1, t1, t2, TILE_N);
            PipeBarrier<PIPE_V>();

            Mul(x, x, t1, TILE_N);
            Mul(y, y, t1, TILE_N);
            Mul(z, z, t1, TILE_N);
            PipeBarrier<PIPE_V>();

            // Evaluate 16 SH basis vectors in UB
            Duplicate(basis[0 * TILE_N], 0.2820947917738781f, TILE_N);
            Muls(basis[1 * TILE_N], y, -0.48860251190292f, TILE_N);
            Muls(basis[2 * TILE_N], z,  0.48860251190292f, TILE_N);
            Muls(basis[3 * TILE_N], x, -0.48860251190292f, TILE_N);

            Mul(z2, z, z, TILE_N);
            Muls(tmp0B, z, -1.092548430592079f, TILE_N);
            Mul(t0, x, x, TILE_N);
            Mul(t1, y, y, TILE_N);
            Mul(t2, x, y, TILE_N);
            PipeBarrier<PIPE_V>();
            Sub(fc1, t0, t1, TILE_N);
            Muls(fs1, t2, 2.0f, TILE_N);
            PipeBarrier<PIPE_V>();

            Muls(basis[4 * TILE_N], fs1, 0.5462742152960395f, TILE_N);
            Mul(basis[5 * TILE_N], tmp0B, y, TILE_N);
            Muls(t0, z2, 0.9461746957575601f, TILE_N);
            PipeBarrier<PIPE_V>();
            Adds(basis[6 * TILE_N], t0, -0.3153915652525201f, TILE_N);
            Mul(basis[7 * TILE_N], tmp0B, x, TILE_N);
            Muls(basis[8 * TILE_N], fc1, 0.5462742152960395f, TILE_N);

            Muls(t0, z2, -2.285228997322329f, TILE_N);
            Muls(tmp1B, z, 1.445305721320277f, TILE_N);
            Mul(t1, x, fc1, TILE_N);
            Mul(t2, y, fs1, TILE_N);
            PipeBarrier<PIPE_V>();
            Adds(tmp0C, t0, 0.4570457994644658f, TILE_N);
            Sub(fc2, t1, t2, TILE_N);
            Mul(t1, x, fs1, TILE_N);
            Mul(t2, y, fc1, TILE_N);
            PipeBarrier<PIPE_V>();
            Add(fs2, t1, t2, TILE_N);
            PipeBarrier<PIPE_V>();

            Muls(basis[9 * TILE_N], fs2, -0.5900435899266435f, TILE_N);
            Mul(basis[10 * TILE_N], tmp1B, fs1, TILE_N);
            Mul(basis[11 * TILE_N], tmp0C, y, TILE_N);
            Muls(t0, z2, 1.865881662950577f, TILE_N);
            PipeBarrier<PIPE_V>();
            Adds(t0, t0, -1.119528997770346f, TILE_N);
            PipeBarrier<PIPE_V>();
            Mul(basis[12 * TILE_N], z, t0, TILE_N);
            Mul(basis[13 * TILE_N], tmp0C, x, TILE_N);
            Mul(basis[14 * TILE_N], tmp1B, fc1, TILE_N);
            Muls(basis[15 * TILE_N], fc2, -0.5900435899266435f, TILE_N);
            PipeBarrier<PIPE_ALL>();

            // Contract 16 SH basis terms with RGB coeffs
            Duplicate(accR, 0.5f, TILE_N);
            Duplicate(accG, 0.5f, TILE_N);
            Duplicate(accB, 0.5f, TILE_N);
            PipeBarrier<PIPE_V>();

            for (int32_t k = 0; k < 16; ++k) {
                for (int32_t i = 0; i < cnt; ++i) {
                    int32_t base = i * 48 + k * 3;
                    t0.SetValue(i, coeffsL.GetValue(base + 0));
                    t1.SetValue(i, coeffsL.GetValue(base + 1));
                    t2.SetValue(i, coeffsL.GetValue(base + 2));
                }
                PipeBarrier<PIPE_ALL>();
                Mul(t0, t0, basis[k * TILE_N], TILE_N);
                Mul(t1, t1, basis[k * TILE_N], TILE_N);
                Mul(t2, t2, basis[k * TILE_N], TILE_N);
                PipeBarrier<PIPE_V>();
                Add(accR, accR, t0, TILE_N);
                Add(accG, accG, t1, TILE_N);
                Add(accB, accB, t2, TILE_N);
                PipeBarrier<PIPE_ALL>();
            }

            Maxs(accR, accR, 0.0f, TILE_N);
            Maxs(accG, accG, 0.0f, TILE_N);
            Maxs(accB, accB, 0.0f, TILE_N);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                outL.SetValue(i * 3 + 0, accR.GetValue(i));
                outL.SetValue(i * 3 + 1, accG.GetValue(i));
                outL.SetValue(i * 3 + 2, accB.GetValue(i));
            }
            PipeBarrier<PIPE_ALL>();

            if (cnt == TILE_N) {
                DataCopy(colorsGm[start * 3], outL, TILE_N * 3);
            } else {
                DataCopyExtParams dpO{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(colorsGm[start * 3], outL, dpO);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> dirsBuf, coeffsBuf, outBuf;
    TBuf<TPosition::VECCALC> xBuf, yBuf, zBuf, t0Buf, t1Buf, t2Buf;
    TBuf<TPosition::VECCALC> z2Buf, fc1Buf, fs1Buf, fc2Buf, fs2Buf, tmp0BBuf, tmp0CBuf, tmp1BBuf;
    TBuf<TPosition::VECCALC> basisBuf, rBuf, gBuf, bBuf;
    GlobalTensor<float> dirsGm, coeffsGm, colorsGm;
    int64_t N;
};

extern "C" __global__ __aicore__ void gsplat_sh_forward_kernel(
    GM_ADDR dirs, GM_ADDR coeffs, GM_ADDR colors, int64_t N) {
    GsplatSHForwardOracle op;
    op.Init(dirs, coeffs, colors, N);
    op.Process();
}

void launch_gsplat_sh_forward(
    uint32_t blockDim, void* stream,
    void* dirs, void* coeffs, void* colors, int64_t N) {
    gsplat_sh_forward_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(dirs), reinterpret_cast<uint8_t*>(coeffs),
        reinterpret_cast<uint8_t*>(colors), N);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def gsplat_sh_forward(dirs: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    return c2a_ext.gsplat_sh_forward(dirs.contiguous(), coeffs.contiguous())

SOL_EOF

bash build.sh
python3 dev_bench.py
