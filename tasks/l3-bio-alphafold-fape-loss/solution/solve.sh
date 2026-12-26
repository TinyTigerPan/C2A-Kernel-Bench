#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_I = 8;
constexpr int32_t TILE_J = 256;

class AlphafoldFapeLossKernel {
public:
    __aicore__ inline AlphafoldFapeLossKernel() {}

    __aicore__ inline void Init(
        GM_ADDR R_pred, GM_ADDR t_pred, GM_ADDR x_pred,
        GM_ADDR R_true, GM_ADDR t_true, GM_ADDR x_true,
        GM_ADDR out, int32_t B, int32_t N, float clamp_dist, float eps) {
        int64_t bn = static_cast<int64_t>(B) * N;
        rpGm.SetGlobalBuffer((__gm__ float*)R_pred, bn * 9);
        tpGm.SetGlobalBuffer((__gm__ float*)t_pred, bn * 3);
        xpGm.SetGlobalBuffer((__gm__ float*)x_pred, bn * 3);
        rtGm.SetGlobalBuffer((__gm__ float*)R_true, bn * 9);
        ttGm.SetGlobalBuffer((__gm__ float*)t_true, bn * 3);
        xtGm.SetGlobalBuffer((__gm__ float*)x_true, bn * 3);
        outGm.SetGlobalBuffer((__gm__ float*)out, bn);

        this->B = B;
        this->N = N;
        this->clampDist = clamp_dist;
        this->eps = eps;

        pipe.InitBuffer(xpRawBuf, TILE_J * 3 * sizeof(float));
        pipe.InitBuffer(xtRawBuf, TILE_J * 3 * sizeof(float));
        pipe.InitBuffer(xpxBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(xpyBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(xpzBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(xtxBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(xtyBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(xtzBuf, TILE_J * sizeof(float));

        pipe.InitBuffer(dpxBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(dpyBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(dpzBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(dtxBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(dtyBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(dtzBuf, TILE_J * sizeof(float));

        pipe.InitBuffer(exBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(eyBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(ezBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(d2Buf, TILE_J * sizeof(float));
        pipe.InitBuffer(tmpBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(accBuf, TILE_I * TILE_J * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_J * sizeof(float));
        pipe.InitBuffer(redBuf, 8 * sizeof(float));
        pipe.InitBuffer(outBuf, TILE_I * sizeof(float));
        pipe.InitBuffer(rpTileBuf, TILE_I * 9 * sizeof(float));
        pipe.InitBuffer(tpTileBuf, TILE_I * 3 * sizeof(float));
        pipe.InitBuffer(rtTileBuf, TILE_I * 9 * sizeof(float));
        pipe.InitBuffer(ttTileBuf, TILE_I * 3 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t tilesPerB = (N + TILE_I - 1) / TILE_I;
        int32_t totalTiles = B * tilesPerB;
        float invNorm = 1.0f / (static_cast<float>(N) * clampDist);

        LocalTensor<float> xpRaw = xpRawBuf.Get<float>();
        LocalTensor<float> xtRaw = xtRawBuf.Get<float>();
        LocalTensor<float> xpx = xpxBuf.Get<float>();
        LocalTensor<float> xpy = xpyBuf.Get<float>();
        LocalTensor<float> xpz = xpzBuf.Get<float>();
        LocalTensor<float> xtx = xtxBuf.Get<float>();
        LocalTensor<float> xty = xtyBuf.Get<float>();
        LocalTensor<float> xtz = xtzBuf.Get<float>();
        LocalTensor<float> dpx = dpxBuf.Get<float>();
        LocalTensor<float> dpy = dpyBuf.Get<float>();
        LocalTensor<float> dpz = dpzBuf.Get<float>();
        LocalTensor<float> dtx = dtxBuf.Get<float>();
        LocalTensor<float> dty = dtyBuf.Get<float>();
        LocalTensor<float> dtz = dtzBuf.Get<float>();
        LocalTensor<float> ex = exBuf.Get<float>();
        LocalTensor<float> ey = eyBuf.Get<float>();
        LocalTensor<float> ez = ezBuf.Get<float>();
        LocalTensor<float> d2 = d2Buf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> outLoc = outBuf.Get<float>();
        LocalTensor<float> rpTile = rpTileBuf.Get<float>();
        LocalTensor<float> tpTile = tpTileBuf.Get<float>();
        LocalTensor<float> rtTile = rtTileBuf.Get<float>();
        LocalTensor<float> ttTile = ttTileBuf.Get<float>();

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

        for (int32_t tileId = coreIdx; tileId < totalTiles; tileId += coreNum) {
            int32_t b = tileId / tilesPerB;
            int32_t i0 = (tileId % tilesPerB) * TILE_I;
            int32_t ti = (N - i0 < TILE_I) ? (N - i0) : TILE_I;

            int64_t frameOff = static_cast<int64_t>(b) * N + i0;
            DataCopyExtParams rCp{1, static_cast<uint32_t>(ti * 9 * sizeof(float)), 0, 0, 0};
            DataCopyExtParams tCp{1, static_cast<uint32_t>(ti * 3 * sizeof(float)), 0, 0, 0};
            DataCopyPad(rpTile, rpGm[frameOff * 9], rCp, padF32);
            DataCopyPad(tpTile, tpGm[frameOff * 3], tCp, padF32);
            DataCopyPad(rtTile, rtGm[frameOff * 9], rCp, padF32);
            DataCopyPad(ttTile, ttGm[frameOff * 3], tCp, padF32);
            Duplicate(acc, 0.0f, ti * TILE_J);
            PipeBarrier<PIPE_ALL>();

            float rp[TILE_I][9], rt[TILE_I][9], tp[TILE_I][3], tt[TILE_I][3];
            for (int32_t u = 0; u < ti; ++u) {
                for (int32_t k = 0; k < 9; ++k) {
                    rp[u][k] = rpTile.GetValue(u * 9 + k);
                    rt[u][k] = rtTile.GetValue(u * 9 + k);
                }
                for (int32_t k = 0; k < 3; ++k) {
                    tp[u][k] = tpTile.GetValue(u * 3 + k);
                    tt[u][k] = ttTile.GetValue(u * 3 + k);
                }
            }

            int64_t atomBase = static_cast<int64_t>(b) * N;
            for (int32_t j0 = 0; j0 < N; j0 += TILE_J) {
                int32_t tj = (N - j0 < TILE_J) ? (N - j0) : TILE_J;
                int32_t tjPad = ((tj + 63) / 64) * 64;

                DataCopyExtParams xCp{1, static_cast<uint32_t>(tj * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(xpRaw, xpGm[(atomBase + j0) * 3], xCp, padF32);
                DataCopyPad(xtRaw, xtGm[(atomBase + j0) * 3], xCp, padF32);
                PipeBarrier<PIPE_ALL>();

                for (int32_t j = 0; j < tj; ++j) {
                    xpx.SetValue(j, xpRaw.GetValue(j * 3 + 0));
                    xpy.SetValue(j, xpRaw.GetValue(j * 3 + 1));
                    xpz.SetValue(j, xpRaw.GetValue(j * 3 + 2));
                    xtx.SetValue(j, xtRaw.GetValue(j * 3 + 0));
                    xty.SetValue(j, xtRaw.GetValue(j * 3 + 1));
                    xtz.SetValue(j, xtRaw.GetValue(j * 3 + 2));
                }
                for (int32_t j = tj; j < tjPad; ++j) {
                    xpx.SetValue(j, 0.0f); xpy.SetValue(j, 0.0f); xpz.SetValue(j, 0.0f);
                    xtx.SetValue(j, 0.0f); xty.SetValue(j, 0.0f); xtz.SetValue(j, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();

                for (int32_t u = 0; u < ti; ++u) {
                    Adds(dpx, xpx, -tp[u][0], tjPad);
                    Adds(dpy, xpy, -tp[u][1], tjPad);
                    Adds(dpz, xpz, -tp[u][2], tjPad);
                    Adds(dtx, xtx, -tt[u][0], tjPad);
                    Adds(dty, xty, -tt[u][1], tjPad);
                    Adds(dtz, xtz, -tt[u][2], tjPad);
                    PipeBarrier<PIPE_V>();

                    // ex = Rp[:,0]^T dp - Rt[:,0]^T dt
                    Muls(ex, dpx, rp[u][0], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ex, dpy, rp[u][3], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ex, dpz, rp[u][6], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ex, dtx, -rt[u][0], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ex, dty, -rt[u][3], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ex, dtz, -rt[u][6], tjPad);

                    // ey = Rp[:,1]^T dp - Rt[:,1]^T dt
                    Muls(ey, dpx, rp[u][1], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ey, dpy, rp[u][4], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ey, dpz, rp[u][7], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ey, dtx, -rt[u][1], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ey, dty, -rt[u][4], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ey, dtz, -rt[u][7], tjPad);

                    // ez = Rp[:,2]^T dp - Rt[:,2]^T dt
                    Muls(ez, dpx, rp[u][2], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ez, dpy, rp[u][5], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ez, dpz, rp[u][8], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ez, dtx, -rt[u][2], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ez, dty, -rt[u][5], tjPad);
                    PipeBarrier<PIPE_V>();
                    Axpy(ez, dtz, -rt[u][8], tjPad);
                    PipeBarrier<PIPE_V>();

                    Mul(d2, ex, ex, tjPad);
                    Mul(tmp, ey, ey, tjPad);
                    PipeBarrier<PIPE_V>();
                    Add(d2, d2, tmp, tjPad);
                    Mul(tmp, ez, ez, tjPad);
                    PipeBarrier<PIPE_V>();
                    Add(d2, d2, tmp, tjPad);
                    PipeBarrier<PIPE_V>();
                    Adds(d2, d2, eps, tjPad);
                    PipeBarrier<PIPE_V>();
                    Sqrt(d2, d2, tjPad);
                    PipeBarrier<PIPE_V>();
                    Mins(d2, d2, clampDist, tjPad);
                    PipeBarrier<PIPE_V>();

                    if (tj < tjPad) {
                        PipeBarrier<PIPE_ALL>();
                        for (int32_t j = tj; j < tjPad; ++j) d2.SetValue(j, 0.0f);
                        PipeBarrier<PIPE_ALL>();
                    }
                    Add(acc[u * TILE_J], acc[u * TILE_J], d2, tjPad);
                    PipeBarrier<PIPE_V>();
                }
            }

            int32_t redLen = (N < TILE_J) ? ((N + 63) / 64) * 64 : TILE_J;
            for (int32_t u = 0; u < ti; ++u) {
                ReduceSum<float>(red, acc[u * TILE_J], work, redLen);
                PipeBarrier<PIPE_ALL>();
                outLoc.SetValue(u, red.GetValue(0) * invNorm);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outCp{1, static_cast<uint32_t>(ti * sizeof(float)), 0, 0, 0};
            DataCopyPad(outGm[frameOff], outLoc, outCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> xpRawBuf, xtRawBuf, xpxBuf, xpyBuf, xpzBuf, xtxBuf, xtyBuf, xtzBuf;
    TBuf<TPosition::VECCALC> dpxBuf, dpyBuf, dpzBuf, dtxBuf, dtyBuf, dtzBuf;
    TBuf<TPosition::VECCALC> exBuf, eyBuf, ezBuf, d2Buf, tmpBuf, accBuf, workBuf, redBuf, outBuf;
    TBuf<TPosition::VECCALC> rpTileBuf, tpTileBuf, rtTileBuf, ttTileBuf;
    GlobalTensor<float> rpGm, tpGm, xpGm, rtGm, ttGm, xtGm, outGm;
    int32_t B, N;
    float clampDist, eps;
};

extern "C" __global__ __aicore__ void alphafold_fape_loss_kernel(
    GM_ADDR R_pred, GM_ADDR t_pred, GM_ADDR x_pred,
    GM_ADDR R_true, GM_ADDR t_true, GM_ADDR x_true,
    GM_ADDR out, int32_t B, int32_t N, float clamp_dist, float eps) {
    AlphafoldFapeLossKernel op;
    op.Init(R_pred, t_pred, x_pred, R_true, t_true, x_true, out, B, N, clamp_dist, eps);
    op.Process();
}

void launch_alphafold_fape_loss(
    uint32_t blockDim, void* stream,
    void* R_pred, void* t_pred, void* x_pred,
    void* R_true, void* t_true, void* x_true,
    void* out, int32_t B, int32_t N, float clamp_dist, float eps) {
    alphafold_fape_loss_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(R_pred), reinterpret_cast<uint8_t*>(t_pred),
        reinterpret_cast<uint8_t*>(x_pred), reinterpret_cast<uint8_t*>(R_true),
        reinterpret_cast<uint8_t*>(t_true), reinterpret_cast<uint8_t*>(x_true),
        reinterpret_cast<uint8_t*>(out), B, N, clamp_dist, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def alphafold_fape_loss(
    R_pred: torch.Tensor,
    t_pred: torch.Tensor,
    x_pred: torch.Tensor,
    R_true: torch.Tensor,
    t_true: torch.Tensor,
    x_true: torch.Tensor,
    clamp_dist: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    return c2a_ext.alphafold_fape_loss(
        R_pred.contiguous(), t_pred.contiguous(), x_pred.contiguous(),
        R_true.contiguous(), t_true.contiguous(), x_true.contiguous(),
        float(clamp_dist), float(eps),
    )
SOL_EOF

bash build.sh
