#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_NX = 256;
constexpr float BIG_VAL = 1e30f;

class EikonalRedBlackHalfKernel {
public:
    __aicore__ inline EikonalRedBlackHalfKernel() {}
    __aicore__ inline void Init(
        GM_ADDR T_in, GM_ADDR T_out, GM_ADDR slowness,
        int32_t NZ, int32_t NY, int32_t NX, int32_t color) {
        uint64_t total = (uint64_t)NZ * NY * NX;
        tInGm.SetGlobalBuffer((__gm__ float*)T_in, total);
        tOutGm.SetGlobalBuffer((__gm__ float*)T_out, total);
        slGm.SetGlobalBuffer((__gm__ float*)slowness, total);

        this->NZ = NZ;
        this->NY = NY;
        this->NX = NX;
        this->color = color;

        int32_t bytes = MAX_NX * sizeof(float); // 1 KB each
        pipe.InitBuffer(tOldBuf, bytes);
        pipe.InitBuffer(hBuf, bytes);
        pipe.InitBuffer(h2Buf, bytes);
        pipe.InitBuffer(txLBuf, bytes);
        pipe.InitBuffer(txRBuf, bytes);
        pipe.InitBuffer(tyLBuf, bytes);
        pipe.InitBuffer(tyRBuf, bytes);
        pipe.InitBuffer(tzLBuf, bytes);
        pipe.InitBuffer(tzRBuf, bytes);
        pipe.InitBuffer(txBuf, bytes);
        pipe.InitBuffer(tyBuf, bytes);
        pipe.InitBuffer(tzBuf, bytes);
        pipe.InitBuffer(aBuf, bytes);
        pipe.InitBuffer(bBuf, bytes);
        pipe.InitBuffer(cBuf, bytes);
        pipe.InitBuffer(uBuf, bytes);
        pipe.InitBuffer(vBuf, bytes);
        pipe.InitBuffer(wBuf, bytes);
        pipe.InitBuffer(t1Buf, bytes);
        pipe.InitBuffer(t2Buf, bytes);
        pipe.InitBuffer(t3Buf, bytes);
        pipe.InitBuffer(d1Buf, bytes);
        pipe.InitBuffer(d2Buf, bytes);
        pipe.InitBuffer(d3Buf, bytes);
        pipe.InitBuffer(candBuf, bytes);
        pipe.InitBuffer(outBuf, bytes);
        pipe.InitBuffer(cmp1Buf, MAX_NX / 8);
        pipe.InitBuffer(cmp2Buf, MAX_NX / 8);
        pipe.InitBuffer(evenMaskBuf, MAX_NX / 8);
        pipe.InitBuffer(oddMaskBuf, MAX_NX / 8);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> tOld = tOldBuf.Get<float>();
        LocalTensor<float> h = hBuf.Get<float>();
        LocalTensor<float> h2 = h2Buf.Get<float>();
        LocalTensor<float> txL = txLBuf.Get<float>();
        LocalTensor<float> txR = txRBuf.Get<float>();
        LocalTensor<float> tyL = tyLBuf.Get<float>();
        LocalTensor<float> tyR = tyRBuf.Get<float>();
        LocalTensor<float> tzL = tzLBuf.Get<float>();
        LocalTensor<float> tzR = tzRBuf.Get<float>();
        LocalTensor<float> tx = txBuf.Get<float>();
        LocalTensor<float> ty = tyBuf.Get<float>();
        LocalTensor<float> tz = tzBuf.Get<float>();
        LocalTensor<float> a = aBuf.Get<float>();
        LocalTensor<float> b = bBuf.Get<float>();
        LocalTensor<float> c = cBuf.Get<float>();
        LocalTensor<float> u = uBuf.Get<float>();
        LocalTensor<float> v = vBuf.Get<float>();
        LocalTensor<float> w = wBuf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> t2 = t2Buf.Get<float>();
        LocalTensor<float> t3 = t3Buf.Get<float>();
        LocalTensor<float> d1 = d1Buf.Get<float>();
        LocalTensor<float> d2 = d2Buf.Get<float>();
        LocalTensor<float> d3 = d3Buf.Get<float>();
        LocalTensor<float> cand = candBuf.Get<float>();
        LocalTensor<float> tOut = outBuf.Get<float>();
        LocalTensor<uint8_t> cmp1 = cmp1Buf.Get<uint8_t>();
        LocalTensor<uint8_t> cmp2 = cmp2Buf.Get<uint8_t>();
        LocalTensor<uint8_t> evenMask = evenMaskBuf.Get<uint8_t>();
        LocalTensor<uint8_t> oddMask = oddMaskBuf.Get<uint8_t>();

        int32_t n_pad = ((NX + 63) / 64) * 64;
        for (int32_t i = 0; i < n_pad / 8; ++i) {
            evenMask.SetValue(i, (uint8_t)0x55u);
            oddMask.SetValue(i, (uint8_t)0xAAu);
        }
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams rowParams{1, static_cast<uint32_t>(NX * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

        int32_t totalRows = NZ * NY;
        uint64_t plane = (uint64_t)NY * NX;

        for (int32_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t z = row / NY;
            int32_t y = row - z * NY;
            uint64_t off = (uint64_t)row * NX;

            Duplicate(tOld, BIG_VAL, n_pad);
            Duplicate(h, 1.0f, n_pad);
            Duplicate(tyL, BIG_VAL, n_pad);
            Duplicate(tyR, BIG_VAL, n_pad);
            Duplicate(tzL, BIG_VAL, n_pad);
            Duplicate(tzR, BIG_VAL, n_pad);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(tOld, tInGm[off], rowParams, padF32);
            DataCopyPad(h, slGm[off], rowParams, padF32);
            if (y > 0)      DataCopyPad(tyL, tInGm[off - NX], rowParams, padF32);
            if (y + 1 < NY) DataCopyPad(tyR, tInGm[off + NX], rowParams, padF32);
            if (z > 0)      DataCopyPad(tzL, tInGm[off - plane], rowParams, padF32);
            if (z + 1 < NZ) DataCopyPad(tzR, tInGm[off + plane], rowParams, padF32);
            PipeBarrier<PIPE_ALL>();

            // Build shifted x-neighbors in UB
            txL.SetValue(0, BIG_VAL);
            for (int32_t x = 1; x < NX; ++x) {
                txL.SetValue(x, tOld.GetValue(x - 1));
            }
            for (int32_t x = 0; x + 1 < NX; ++x) {
                txR.SetValue(x, tOld.GetValue(x + 1));
            }
            txR.SetValue(NX - 1, BIG_VAL);
            for (int32_t x = NX; x < n_pad; ++x) {
                txL.SetValue(x, BIG_VAL);
                txR.SetValue(x, BIG_VAL);
            }
            PipeBarrier<PIPE_ALL>();

            // Axis minima
            Min(tx, txL, txR, n_pad);
            Min(ty, tyL, tyR, n_pad);
            Min(tz, tzL, tzR, n_pad);
            PipeBarrier<PIPE_V>();

            // 3-element sorting network: (tx, ty, tz) -> a <= b <= c
            Min(u, tx, ty, n_pad);
            Max(v, tx, ty, n_pad);
            PipeBarrier<PIPE_V>();
            Min(a, u, tz, n_pad);
            Max(w, u, tz, n_pad);
            PipeBarrier<PIPE_V>();
            Min(b, v, w, n_pad);
            Max(c, v, w, n_pad);
            PipeBarrier<PIPE_V>();

            // 1D: t1 = a + h
            Add(t1, a, h, n_pad);
            Mul(h2, h, h, n_pad);
            Sub(d1, a, b, n_pad);  // dab
            Sub(d2, b, c, n_pad);  // dbc
            Sub(d3, a, c, n_pad);  // dac
            PipeBarrier<PIPE_V>();

            Mul(d1, d1, d1, n_pad); // dab^2
            Mul(d2, d2, d2, n_pad); // dbc^2
            Mul(d3, d3, d3, n_pad); // dac^2
            PipeBarrier<PIPE_V>();

            // 2D: t2 = 0.5 * (a + b + sqrt(max(0, 2*h^2 - dab^2)))
            Muls(t2, h2, 2.0f, n_pad);
            PipeBarrier<PIPE_V>();
            Sub(t2, t2, d1, n_pad);
            PipeBarrier<PIPE_V>();
            Maxs(t2, t2, 0.0f, n_pad);
            PipeBarrier<PIPE_V>();
            Sqrt(t2, t2, n_pad);
            PipeBarrier<PIPE_V>();
            Add(t2, t2, a, n_pad);
            PipeBarrier<PIPE_V>();
            Add(t2, t2, b, n_pad);
            PipeBarrier<PIPE_V>();
            Muls(t2, t2, 0.5f, n_pad);

            // 3D: t3 = (a + b + c + sqrt(max(0, 3*h^2 - dab^2 - dbc^2 - dac^2))) / 3
            Muls(t3, h2, 3.0f, n_pad);
            PipeBarrier<PIPE_V>();
            Sub(t3, t3, d1, n_pad);
            PipeBarrier<PIPE_V>();
            Sub(t3, t3, d2, n_pad);
            PipeBarrier<PIPE_V>();
            Sub(t3, t3, d3, n_pad);
            PipeBarrier<PIPE_V>();
            Maxs(t3, t3, 0.0f, n_pad);
            PipeBarrier<PIPE_V>();
            Sqrt(t3, t3, n_pad);
            PipeBarrier<PIPE_V>();
            Add(t3, t3, a, n_pad);
            PipeBarrier<PIPE_V>();
            Add(t3, t3, b, n_pad);
            PipeBarrier<PIPE_V>();
            Add(t3, t3, c, n_pad);
            PipeBarrier<PIPE_V>();
            Muls(t3, t3, 0.3333333333333333f, n_pad);
            PipeBarrier<PIPE_V>();

            // Branchless Godunov upwind selection
            Compare(cmp2, t2, c, CMPMODE::LE, n_pad);
            Compare(cmp1, t1, b, CMPMODE::LE, n_pad);
            PipeBarrier<PIPE_V>();
            Select(cand, cmp2, t2, t3, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
            PipeBarrier<PIPE_V>();
            Select(cand, cmp1, t1, cand, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
            PipeBarrier<PIPE_V>();
            Min(cand, tOld, cand, n_pad);
            PipeBarrier<PIPE_V>();

            // Checkerboard Red/Black mask selection
            if (((y + z + color) & 1) == 0) {
                Select(tOut, evenMask, cand, tOld, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
            } else {
                Select(tOut, oddMask, cand, tOld, SELMODE::VSEL_TENSOR_TENSOR_MODE, n_pad);
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(tOutGm[off], tOut, rowParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tOldBuf, hBuf, h2Buf, txLBuf, txRBuf, tyLBuf, tyRBuf, tzLBuf, tzRBuf;
    TBuf<TPosition::VECCALC> txBuf, tyBuf, tzBuf, aBuf, bBuf, cBuf, uBuf, vBuf, wBuf;
    TBuf<TPosition::VECCALC> t1Buf, t2Buf, t3Buf, d1Buf, d2Buf, d3Buf, candBuf, outBuf;
    TBuf<TPosition::VECCALC> cmp1Buf, cmp2Buf, evenMaskBuf, oddMaskBuf;
    GlobalTensor<float> tInGm, tOutGm, slGm;
    int32_t NZ, NY, NX, color;
};

extern "C" __global__ __aicore__ void eikonal_redblack_half_kernel(
    GM_ADDR T_in, GM_ADDR T_out, GM_ADDR slowness,
    int32_t NZ, int32_t NY, int32_t NX, int32_t color) {
    EikonalRedBlackHalfKernel op;
    op.Init(T_in, T_out, slowness, NZ, NY, NX, color);
    op.Process();
}

void launch_eikonal_redblack_half(
    uint32_t blockDim, void* stream,
    void* T_in, void* T_out, void* slowness,
    int32_t NZ, int32_t NY, int32_t NX, int32_t color) {
    eikonal_redblack_half_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(T_in), reinterpret_cast<uint8_t*>(T_out),
        reinterpret_cast<uint8_t*>(slowness), NZ, NY, NX, color);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def eikonal_redblack_3d(
    T_init: torch.Tensor,
    slowness: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    return c2a_ext.eikonal_redblack_3d(
        T_init.contiguous(),
        slowness.contiguous(),
        int(n_iters),
    )
SOL_EOF

bash build.sh
