#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Ascend C 3D Yee-Grid FDTD Maxwell Curl + Spatially Varying PML Leapfrog:
// Pure FP32 vector execution along X (TILE_X = 256) across 40 AI Cores over (z, y) scanlines.
// Two back-to-back stream-ordered kernels: H^{n+1/2} forward curl, then E^{n+1} backward curl.
constexpr int32_t TILE_X = 256;

class FdtdUpdateH {
public:
    __aicore__ inline FdtdUpdateH() {}
    __aicore__ inline void Init(
        GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx, GM_ADDR Hy, GM_ADDR Hz,
        GM_ADDR da_h, GM_ADDR db_h, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
        int32_t NZ, int32_t NY, int32_t NX) {
        int64_t total = static_cast<int64_t>(NZ) * NY * NX;
        exGm.SetGlobalBuffer((__gm__ float*)Ex, total);
        eyGm.SetGlobalBuffer((__gm__ float*)Ey, total);
        ezGm.SetGlobalBuffer((__gm__ float*)Ez, total);
        hxGm.SetGlobalBuffer((__gm__ float*)Hx, total);
        hyGm.SetGlobalBuffer((__gm__ float*)Hy, total);
        hzGm.SetGlobalBuffer((__gm__ float*)Hz, total);
        daGm.SetGlobalBuffer((__gm__ float*)da_h, total);
        dbGm.SetGlobalBuffer((__gm__ float*)db_h, total);
        hxNGm.SetGlobalBuffer((__gm__ float*)Hx_new, total);
        hyNGm.SetGlobalBuffer((__gm__ float*)Hy_new, total);
        hzNGm.SetGlobalBuffer((__gm__ float*)Hz_new, total);
        this->NZ = NZ; this->NY = NY; this->NX = NX;

        int32_t bytes = TILE_X * sizeof(float);
        pipe.InitBuffer(exBuf, bytes);   pipe.InitBuffer(eyBuf, bytes);   pipe.InitBuffer(ezBuf, bytes);
        pipe.InitBuffer(hxBuf, bytes);   pipe.InitBuffer(hyBuf, bytes);   pipe.InitBuffer(hzBuf, bytes);
        pipe.InitBuffer(daBuf, bytes);   pipe.InitBuffer(dbBuf, bytes);
        pipe.InitBuffer(exZpBuf, bytes); pipe.InitBuffer(eyZpBuf, bytes);
        pipe.InitBuffer(exYpBuf, bytes); pipe.InitBuffer(ezYpBuf, bytes);
        pipe.InitBuffer(eyXpBuf, bytes); pipe.InitBuffer(ezXpBuf, bytes);
        pipe.InitBuffer(t0Buf, bytes);   pipe.InitBuffer(t1Buf, bytes);   pipe.InitBuffer(outBuf, bytes);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalRows = NZ * NY;
        int64_t strideZ = static_cast<int64_t>(NY) * NX;

        LocalTensor<float> ex = exBuf.Get<float>(), ey = eyBuf.Get<float>(), ez = ezBuf.Get<float>();
        LocalTensor<float> hx = hxBuf.Get<float>(), hy = hyBuf.Get<float>(), hz = hzBuf.Get<float>();
        LocalTensor<float> da = daBuf.Get<float>(), db = dbBuf.Get<float>();
        LocalTensor<float> exZp = exZpBuf.Get<float>(), eyZp = eyZpBuf.Get<float>();
        LocalTensor<float> exYp = exYpBuf.Get<float>(), ezYp = ezYpBuf.Get<float>();
        LocalTensor<float> eyXp = eyXpBuf.Get<float>(), ezXp = ezXpBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>(), t1 = t1Buf.Get<float>(), out = outBuf.Get<float>();

        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        for (int32_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t z = row / NY;
            int32_t y = row % NY;
            int32_t zp = (z + 1 < NZ) ? (z + 1) : z;
            int32_t yp = (y + 1 < NY) ? (y + 1) : y;

            int64_t rBase   = static_cast<int64_t>(z) * strideZ + static_cast<int64_t>(y) * NX;
            int64_t rZpBase = static_cast<int64_t>(zp) * strideZ + static_cast<int64_t>(y) * NX;
            int64_t rYpBase = static_cast<int64_t>(z) * strideZ + static_cast<int64_t>(yp) * NX;

            for (int32_t x0 = 0; x0 < NX; x0 += TILE_X) {
                int32_t cnt = (x0 + TILE_X <= NX) ? TILE_X : (NX - x0);
                int32_t cntA = ((cnt + 7) / 8) * 8;
                DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};

                DataCopyPad(ex, exGm[rBase + x0], cp, pad);
                DataCopyPad(ey, eyGm[rBase + x0], cp, pad);
                DataCopyPad(ez, ezGm[rBase + x0], cp, pad);
                DataCopyPad(hx, hxGm[rBase + x0], cp, pad);
                DataCopyPad(hy, hyGm[rBase + x0], cp, pad);
                DataCopyPad(hz, hzGm[rBase + x0], cp, pad);
                DataCopyPad(da, daGm[rBase + x0], cp, pad);
                DataCopyPad(db, dbGm[rBase + x0], cp, pad);
                DataCopyPad(exZp, exGm[rZpBase + x0], cp, pad);
                DataCopyPad(eyZp, eyGm[rZpBase + x0], cp, pad);
                DataCopyPad(exYp, exGm[rYpBase + x0], cp, pad);
                DataCopyPad(ezYp, ezGm[rYpBase + x0], cp, pad);

                int32_t cntXp = (x0 + cnt < NX) ? cnt : (cnt - 1);
                if (cntXp > 0) {
                    DataCopyExtParams cpXp{1, static_cast<uint32_t>(cntXp * sizeof(float)), 0, 0, 0};
                    DataCopyPad(eyXp, eyGm[rBase + x0 + 1], cpXp, pad);
                    DataCopyPad(ezXp, ezGm[rBase + x0 + 1], cpXp, pad);
                }
                PipeBarrier<PIPE_ALL>();
                if (x0 + cnt == NX) {
                    eyXp.SetValue(cnt - 1, ey.GetValue(cnt - 1));
                    ezXp.SetValue(cnt - 1, ez.GetValue(cnt - 1));
                    PipeBarrier<PIPE_ALL>();
                }

                // Hx_new = da * Hx - db * ((Ez_yp - Ez) - (Ey_zp - Ey))
                Sub(t0, ezYp, ez, cntA);
                Sub(t1, eyZp, ey, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, da, hx, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, db, t0, cntA);
                PipeBarrier<PIPE_V>();
                Sub(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(hxNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();

                // Hy_new = da * Hy - db * ((Ex_zp - Ex) - (Ez_xp - Ez))
                Sub(t0, exZp, ex, cntA);
                Sub(t1, ezXp, ez, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, da, hy, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, db, t0, cntA);
                PipeBarrier<PIPE_V>();
                Sub(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(hyNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();

                // Hz_new = da * Hz - db * ((Ey_xp - Ey) - (Ex_yp - Ex))
                Sub(t0, eyXp, ey, cntA);
                Sub(t1, exYp, ex, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, da, hz, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, db, t0, cntA);
                PipeBarrier<PIPE_V>();
                Sub(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(hzNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> exBuf, eyBuf, ezBuf, hxBuf, hyBuf, hzBuf, daBuf, dbBuf;
    TBuf<TPosition::VECCALC> exZpBuf, eyZpBuf, exYpBuf, ezYpBuf, eyXpBuf, ezXpBuf;
    TBuf<TPosition::VECCALC> t0Buf, t1Buf, outBuf;
    GlobalTensor<float> exGm, eyGm, ezGm, hxGm, hyGm, hzGm, daGm, dbGm, hxNGm, hyNGm, hzNGm;
    int32_t NZ, NY, NX;
};

class FdtdUpdateE {
public:
    __aicore__ inline FdtdUpdateE() {}
    __aicore__ inline void Init(
        GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
        GM_ADDR ca_e, GM_ADDR cb_e, GM_ADDR Ex_new, GM_ADDR Ey_new, GM_ADDR Ez_new,
        int32_t NZ, int32_t NY, int32_t NX) {
        int64_t total = static_cast<int64_t>(NZ) * NY * NX;
        exGm.SetGlobalBuffer((__gm__ float*)Ex, total);
        eyGm.SetGlobalBuffer((__gm__ float*)Ey, total);
        ezGm.SetGlobalBuffer((__gm__ float*)Ez, total);
        hxGm.SetGlobalBuffer((__gm__ float*)Hx_new, total);
        hyGm.SetGlobalBuffer((__gm__ float*)Hy_new, total);
        hzGm.SetGlobalBuffer((__gm__ float*)Hz_new, total);
        caGm.SetGlobalBuffer((__gm__ float*)ca_e, total);
        cbGm.SetGlobalBuffer((__gm__ float*)cb_e, total);
        exNGm.SetGlobalBuffer((__gm__ float*)Ex_new, total);
        eyNGm.SetGlobalBuffer((__gm__ float*)Ey_new, total);
        ezNGm.SetGlobalBuffer((__gm__ float*)Ez_new, total);
        this->NZ = NZ; this->NY = NY; this->NX = NX;

        int32_t bytes = TILE_X * sizeof(float);
        pipe.InitBuffer(exBuf, bytes);   pipe.InitBuffer(eyBuf, bytes);   pipe.InitBuffer(ezBuf, bytes);
        pipe.InitBuffer(hxBuf, bytes);   pipe.InitBuffer(hyBuf, bytes);   pipe.InitBuffer(hzBuf, bytes);
        pipe.InitBuffer(caBuf, bytes);   pipe.InitBuffer(cbBuf, bytes);
        pipe.InitBuffer(hxZmBuf, bytes); pipe.InitBuffer(hyZmBuf, bytes);
        pipe.InitBuffer(hxYmBuf, bytes); pipe.InitBuffer(hzYmBuf, bytes);
        pipe.InitBuffer(hyXmBuf, bytes); pipe.InitBuffer(hzXmBuf, bytes);
        pipe.InitBuffer(t0Buf, bytes);   pipe.InitBuffer(t1Buf, bytes);   pipe.InitBuffer(outBuf, bytes);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalRows = NZ * NY;
        int64_t strideZ = static_cast<int64_t>(NY) * NX;

        LocalTensor<float> ex = exBuf.Get<float>(), ey = eyBuf.Get<float>(), ez = ezBuf.Get<float>();
        LocalTensor<float> hx = hxBuf.Get<float>(), hy = hyBuf.Get<float>(), hz = hzBuf.Get<float>();
        LocalTensor<float> ca = caBuf.Get<float>(), cb = cbBuf.Get<float>();
        LocalTensor<float> hxZm = hxZmBuf.Get<float>(), hyZm = hyZmBuf.Get<float>();
        LocalTensor<float> hxYm = hxYmBuf.Get<float>(), hzYm = hzYmBuf.Get<float>();
        LocalTensor<float> hyXm = hyXmBuf.Get<float>(), hzXm = hzXmBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>(), t1 = t1Buf.Get<float>(), out = outBuf.Get<float>();

        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        for (int32_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t z = row / NY;
            int32_t y = row % NY;
            int32_t zm = (z > 0) ? (z - 1) : 0;
            int32_t ym = (y > 0) ? (y - 1) : 0;

            int64_t rBase   = static_cast<int64_t>(z) * strideZ + static_cast<int64_t>(y) * NX;
            int64_t rZmBase = static_cast<int64_t>(zm) * strideZ + static_cast<int64_t>(y) * NX;
            int64_t rYmBase = static_cast<int64_t>(z) * strideZ + static_cast<int64_t>(ym) * NX;

            for (int32_t x0 = 0; x0 < NX; x0 += TILE_X) {
                int32_t cnt = (x0 + TILE_X <= NX) ? TILE_X : (NX - x0);
                int32_t cntA = ((cnt + 7) / 8) * 8;
                DataCopyExtParams cp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};

                DataCopyPad(ex, exGm[rBase + x0], cp, pad);
                DataCopyPad(ey, eyGm[rBase + x0], cp, pad);
                DataCopyPad(ez, ezGm[rBase + x0], cp, pad);
                DataCopyPad(hx, hxGm[rBase + x0], cp, pad);
                DataCopyPad(hy, hyGm[rBase + x0], cp, pad);
                DataCopyPad(hz, hzGm[rBase + x0], cp, pad);
                DataCopyPad(ca, caGm[rBase + x0], cp, pad);
                DataCopyPad(cb, cbGm[rBase + x0], cp, pad);
                DataCopyPad(hxZm, hxGm[rZmBase + x0], cp, pad);
                DataCopyPad(hyZm, hyGm[rZmBase + x0], cp, pad);
                DataCopyPad(hxYm, hxGm[rYmBase + x0], cp, pad);
                DataCopyPad(hzYm, hzGm[rYmBase + x0], cp, pad);

                if (x0 > 0) {
                    DataCopyPad(hyXm, hyGm[rBase + x0 - 1], cp, pad);
                    DataCopyPad(hzXm, hzGm[rBase + x0 - 1], cp, pad);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    PipeBarrier<PIPE_ALL>();
                    hyXm.SetValue(0, hy.GetValue(0));
                    hzXm.SetValue(0, hz.GetValue(0));
                    for (int32_t t = 1; t < cnt; ++t) {
                        hyXm.SetValue(t, hy.GetValue(t - 1));
                        hzXm.SetValue(t, hz.GetValue(t - 1));
                    }
                    PipeBarrier<PIPE_ALL>();
                }

                // Ex_new = ca * Ex + cb * ((Hz - Hz_ym) - (Hy - Hy_zm))
                Sub(t0, hz, hzYm, cntA);
                Sub(t1, hy, hyZm, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, ca, ex, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, cb, t0, cntA);
                PipeBarrier<PIPE_V>();
                Add(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(exNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();

                // Ey_new = ca * Ey + cb * ((Hx - Hx_zm) - (Hz - Hz_xm))
                Sub(t0, hx, hxZm, cntA);
                Sub(t1, hz, hzXm, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, ca, ey, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, cb, t0, cntA);
                PipeBarrier<PIPE_V>();
                Add(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(eyNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();

                // Ez_new = ca * Ez + cb * ((Hy - Hy_xm) - (Hx - Hx_ym))
                Sub(t0, hy, hyXm, cntA);
                Sub(t1, hx, hxYm, cntA);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, cntA);
                Mul(out, ca, ez, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t0, cb, t0, cntA);
                PipeBarrier<PIPE_V>();
                Add(out, out, t0, cntA);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(ezNGm[rBase + x0], out, cp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> exBuf, eyBuf, ezBuf, hxBuf, hyBuf, hzBuf, caBuf, cbBuf;
    TBuf<TPosition::VECCALC> hxZmBuf, hyZmBuf, hxYmBuf, hzYmBuf, hyXmBuf, hzXmBuf;
    TBuf<TPosition::VECCALC> t0Buf, t1Buf, outBuf;
    GlobalTensor<float> exGm, eyGm, ezGm, hxGm, hyGm, hzGm, caGm, cbGm, exNGm, eyNGm, ezNGm;
    int32_t NZ, NY, NX;
};

extern "C" __global__ __aicore__ void fdtd_update_h_kernel(
    GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx, GM_ADDR Hy, GM_ADDR Hz,
    GM_ADDR da_h, GM_ADDR db_h, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    FdtdUpdateH op;
    op.Init(Ex, Ey, Ez, Hx, Hy, Hz, da_h, db_h, Hx_new, Hy_new, Hz_new, NZ, NY, NX);
    op.Process();
}

extern "C" __global__ __aicore__ void fdtd_update_e_kernel(
    GM_ADDR Ex, GM_ADDR Ey, GM_ADDR Ez, GM_ADDR Hx_new, GM_ADDR Hy_new, GM_ADDR Hz_new,
    GM_ADDR ca_e, GM_ADDR cb_e, GM_ADDR Ex_new, GM_ADDR Ey_new, GM_ADDR Ez_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    FdtdUpdateE op;
    op.Init(Ex, Ey, Ez, Hx_new, Hy_new, Hz_new, ca_e, cb_e, Ex_new, Ey_new, Ez_new, NZ, NY, NX);
    op.Process();
}

void launch_fdtd_3d_maxwell_pml(
    uint32_t blockDim, void* stream,
    void* Ex, void* Ey, void* Ez, void* Hx, void* Hy, void* Hz,
    void* ca_e, void* cb_e, void* da_h, void* db_h,
    void* Ex_new, void* Ey_new, void* Ez_new,
    void* Hx_new, void* Hy_new, void* Hz_new,
    int32_t NZ, int32_t NY, int32_t NX) {
    fdtd_update_h_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Ex), reinterpret_cast<uint8_t*>(Ey), reinterpret_cast<uint8_t*>(Ez),
        reinterpret_cast<uint8_t*>(Hx), reinterpret_cast<uint8_t*>(Hy), reinterpret_cast<uint8_t*>(Hz),
        reinterpret_cast<uint8_t*>(da_h), reinterpret_cast<uint8_t*>(db_h),
        reinterpret_cast<uint8_t*>(Hx_new), reinterpret_cast<uint8_t*>(Hy_new), reinterpret_cast<uint8_t*>(Hz_new),
        NZ, NY, NX);
    fdtd_update_e_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(Ex), reinterpret_cast<uint8_t*>(Ey), reinterpret_cast<uint8_t*>(Ez),
        reinterpret_cast<uint8_t*>(Hx_new), reinterpret_cast<uint8_t*>(Hy_new), reinterpret_cast<uint8_t*>(Hz_new),
        reinterpret_cast<uint8_t*>(ca_e), reinterpret_cast<uint8_t*>(cb_e),
        reinterpret_cast<uint8_t*>(Ex_new), reinterpret_cast<uint8_t*>(Ey_new), reinterpret_cast<uint8_t*>(Ez_new),
        NZ, NY, NX);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def fdtd_3d_maxwell_pml(
    Ex: torch.Tensor, Ey: torch.Tensor, Ez: torch.Tensor,
    Hx: torch.Tensor, Hy: torch.Tensor, Hz: torch.Tensor,
    ca_e: torch.Tensor, cb_e: torch.Tensor,
    da_h: torch.Tensor, db_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.fdtd_3d_maxwell_pml(Ex, Ey, Ez, Hx, Hy, Hz, ca_e, cb_e, da_h, db_h)
SOL_EOF

bash build.sh
python3 dev_bench.py
