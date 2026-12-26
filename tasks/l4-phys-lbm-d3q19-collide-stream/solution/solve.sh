#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline for 3D LBM D3Q19 Fused Pull-Streaming + Bounce-Back + BGK Collision:
// Parallelizes (z, y) scanlines across 40 AI Cores, tiles x in chunks of TILE_X=64,
// performs pull-streaming + bounce-back into 19 contiguous UB vectors fLoc[19][TILE_X],
// then executes macroscopic moments, 2nd-order equilibrium, and BGK collision in pure vector FP32 ops!
constexpr int32_t TILE_X = 64;

class LbmD3Q19Oracle {
public:
    __aicore__ inline LbmD3Q19Oracle() {}

    __aicore__ inline void Init(
        GM_ADDR f_in, GM_ADDR solid, GM_ADDR f_out, GM_ADDR rho_out, GM_ADDR vel_out,
        int32_t NZ, int32_t NY, int32_t NX, float omega) {
        int64_t total = static_cast<int64_t>(NZ) * NY * NX;
        fInGm.SetGlobalBuffer((__gm__ float*)f_in, total * 19);
        solidGm.SetGlobalBuffer((__gm__ uint8_t*)solid, total);
        fOutGm.SetGlobalBuffer((__gm__ float*)f_out, total * 19);
        rhoGm.SetGlobalBuffer((__gm__ float*)rho_out, total);
        velGm.SetGlobalBuffer((__gm__ float*)vel_out, total * 3);

        this->NZ = NZ; this->NY = NY; this->NX = NX;
        this->omega = omega;

        pipe.InitBuffer(fLocBuf, 19 * TILE_X * sizeof(float)); // 4.86 KB
        pipe.InitBuffer(fOutSoaBuf, 19 * TILE_X * sizeof(float)); // 4.86 KB
        pipe.InitBuffer(fOutAosBuf, TILE_X * 19 * sizeof(float)); // 4.86 KB
        pipe.InitBuffer(rhoBuf, TILE_X * sizeof(float));
        pipe.InitBuffer(uxBuf, TILE_X * sizeof(float));
        pipe.InitBuffer(uyBuf, TILE_X * sizeof(float));
        pipe.InitBuffer(uzBuf, TILE_X * sizeof(float));
        pipe.InitBuffer(u2Buf, TILE_X * sizeof(float));
        pipe.InitBuffer(t0Buf, TILE_X * sizeof(float));
        pipe.InitBuffer(t1Buf, TILE_X * sizeof(float));
        pipe.InitBuffer(velAosBuf, TILE_X * 3 * sizeof(float));
    }

    __aicore__ inline void Process() {
        static constexpr int32_t CX[19]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
        static constexpr int32_t CY[19]  = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
        static constexpr int32_t CZ[19]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
        static constexpr int32_t OPP[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
        static constexpr float   WQ[19]  = {
            1.0f/3.0f,
            1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
            1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
            1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
        };

        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t totalRows = static_cast<int64_t>(NZ) * NY;

        LocalTensor<float> fLoc = fLocBuf.Get<float>();
        LocalTensor<float> fOutSoa = fOutSoaBuf.Get<float>();
        LocalTensor<float> fOutAos = fOutAosBuf.Get<float>();
        LocalTensor<float> rho = rhoBuf.Get<float>();
        LocalTensor<float> ux = uxBuf.Get<float>();
        LocalTensor<float> uy = uyBuf.Get<float>();
        LocalTensor<float> uz = uzBuf.Get<float>();
        LocalTensor<float> u2 = u2Buf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> velAos = velAosBuf.Get<float>();

        uint8_t isSolid[TILE_X];
        float oneMinusOm = 1.0f - omega;

        for (int64_t row = coreIdx; row < totalRows; row += coreNum) {
            int32_t z = static_cast<int32_t>(row / NY);
            int32_t y = static_cast<int32_t>(row % NY);
            int64_t rowBase = row * NX;

            for (int32_t x0 = 0; x0 < NX; x0 += TILE_X) {
                int32_t cnt = NX - x0;
                if (cnt > TILE_X) cnt = TILE_X;
                int32_t cntAligned = ((cnt + 7) / 8) * 8;

                // Pull-stream with bounce-back into fLoc[q * TILE_X + t]
                for (int32_t t = 0; t < cnt; ++t) {
                    int32_t x = x0 + t;
                    int64_t idx = rowBase + x;
                    uint8_t s = solidGm.GetValue(idx);
                    isSolid[t] = s;
                    if (s != 0) {
                        for (int32_t q = 0; q < 19; ++q) {
                            fLoc.SetValue(q * TILE_X + t, fInGm.GetValue(idx * 19 + q));
                        }
                    } else {
                        for (int32_t q = 0; q < 19; ++q) {
                            int32_t sx = x - CX[q]; if (sx < 0) sx += NX; else if (sx >= NX) sx -= NX;
                            int32_t sy = y - CY[q]; if (sy < 0) sy += NY; else if (sy >= NY) sy -= NY;
                            int32_t sz = z - CZ[q]; if (sz < 0) sz += NZ; else if (sz >= NZ) sz -= NZ;
                            int64_t sidx = (static_cast<int64_t>(sz) * NY + sy) * NX + sx;
                            float val = (solidGm.GetValue(sidx) != 0)
                                ? fInGm.GetValue(idx * 19 + OPP[q])
                                : fInGm.GetValue(sidx * 19 + q);
                            fLoc.SetValue(q * TILE_X + t, val);
                        }
                    }
                }
                for (int32_t t = cnt; t < cntAligned; ++t) {
                    isSolid[t] = 1;
                    for (int32_t q = 0; q < 19; ++q) fLoc.SetValue(q * TILE_X + t, 1.0f / 19.0f);
                }
                PipeBarrier<PIPE_ALL>();

                // Vectorized macroscopic moments: rho = sum_q fLoc[q]
                Duplicate(rho, 0.0f, cntAligned);
                PipeBarrier<PIPE_V>();
                for (int32_t q = 0; q < 19; ++q) {
                    Add(rho, rho, fLoc[q * TILE_X], cntAligned);
                    PipeBarrier<PIPE_V>();
                }
                // Protect against zero rho in solid cells before division
                for (int32_t t = 0; t < cnt; ++t) {
                    if (isSolid[t] != 0) rho.SetValue(t, 1.0f);
                }
                PipeBarrier<PIPE_ALL>();

                // ux = (f1+f7+f9+f11+f13 - f2-f8-f10-f12-f14) / rho
                Add(ux, fLoc[1 * TILE_X], fLoc[7 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(ux, ux, fLoc[9 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Add(ux, ux, fLoc[11 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(ux, ux, fLoc[13 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(ux, ux, fLoc[2 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(ux, ux, fLoc[8 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(ux, ux, fLoc[10 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(ux, ux, fLoc[12 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(ux, ux, fLoc[14 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Div(ux, ux, rho, cntAligned); PipeBarrier<PIPE_V>();

                // uy = (f3+f7+f10+f15+f17 - f4-f8-f9-f16-f18) / rho
                Add(uy, fLoc[3 * TILE_X], fLoc[7 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uy, uy, fLoc[10 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uy, uy, fLoc[15 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uy, uy, fLoc[17 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uy, uy, fLoc[4 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(uy, uy, fLoc[8 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(uy, uy, fLoc[9 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(uy, uy, fLoc[16 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uy, uy, fLoc[18 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Div(uy, uy, rho, cntAligned); PipeBarrier<PIPE_V>();

                // uz = (f5+f11+f14+f15+f18 - f6-f12-f13-f16-f17) / rho
                Add(uz, fLoc[5 * TILE_X], fLoc[11 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uz, uz, fLoc[14 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uz, uz, fLoc[15 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Add(uz, uz, fLoc[18 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uz, uz, fLoc[6 * TILE_X], cntAligned);  PipeBarrier<PIPE_V>();
                Sub(uz, uz, fLoc[12 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uz, uz, fLoc[13 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uz, uz, fLoc[16 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Sub(uz, uz, fLoc[17 * TILE_X], cntAligned); PipeBarrier<PIPE_V>();
                Div(uz, uz, rho, cntAligned); PipeBarrier<PIPE_V>();

                // u2 = 1.0 - 1.5*(ux^2 + uy^2 + uz^2) stored in u2
                Mul(t0, ux, ux, cntAligned);
                Mul(t1, uy, uy, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(u2, t0, t1, cntAligned);
                Mul(t0, uz, uz, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(u2, u2, t0, cntAligned);
                PipeBarrier<PIPE_V>();
                Muls(u2, u2, -1.5f, cntAligned);
                PipeBarrier<PIPE_V>();
                Adds(u2, u2, 1.0f, cntAligned);
                PipeBarrier<PIPE_V>();

                // Vectorized 2nd-order equilibrium + BGK collision for all 19 directions
                for (int32_t q = 0; q < 19; ++q) {
                    Duplicate(t0, 0.0f, cntAligned);
                    PipeBarrier<PIPE_V>();
                    if (CX[q] == 1) { Add(t0, t0, ux, cntAligned); PipeBarrier<PIPE_V>(); }
                    else if (CX[q] == -1) { Sub(t0, t0, ux, cntAligned); PipeBarrier<PIPE_V>(); }
                    if (CY[q] == 1) { Add(t0, t0, uy, cntAligned); PipeBarrier<PIPE_V>(); }
                    else if (CY[q] == -1) { Sub(t0, t0, uy, cntAligned); PipeBarrier<PIPE_V>(); }
                    if (CZ[q] == 1) { Add(t0, t0, uz, cntAligned); PipeBarrier<PIPE_V>(); }
                    else if (CZ[q] == -1) { Sub(t0, t0, uz, cntAligned); PipeBarrier<PIPE_V>(); }

                    // feq = WQ[q] * rho * (u2 + 3*eu + 4.5*eu^2)
                    Mul(t1, t0, t0, cntAligned);
                    Muls(t0, t0, 3.0f, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Muls(t1, t1, 4.5f, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Add(t0, t0, t1, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Add(t0, t0, u2, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Mul(t0, t0, rho, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Muls(t0, t0, WQ[q] * omega, cntAligned);
                    Muls(t1, fLoc[q * TILE_X], oneMinusOm, cntAligned);
                    PipeBarrier<PIPE_V>();
                    Add(fOutSoa[q * TILE_X], t0, t1, cntAligned);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();

                // Pack AoS outputs and apply solid mask
                for (int32_t t = 0; t < cnt; ++t) {
                    if (isSolid[t] != 0) {
                        rho.SetValue(t, 0.0f);
                        velAos.SetValue(t * 3 + 0, 0.0f);
                        velAos.SetValue(t * 3 + 1, 0.0f);
                        velAos.SetValue(t * 3 + 2, 0.0f);
                        for (int32_t q = 0; q < 19; ++q) {
                            fOutAos.SetValue(t * 19 + q, fLoc.GetValue(q * TILE_X + t));
                        }
                    } else {
                        velAos.SetValue(t * 3 + 0, ux.GetValue(t));
                        velAos.SetValue(t * 3 + 1, uy.GetValue(t));
                        velAos.SetValue(t * 3 + 2, uz.GetValue(t));
                        for (int32_t q = 0; q < 19; ++q) {
                            fOutAos.SetValue(t * 19 + q, fOutSoa.GetValue(q * TILE_X + t));
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();

                int64_t cellOff = rowBase + x0;
                DataCopyExtParams rCp{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyPad(rhoGm[cellOff], rho, rCp);
                DataCopyExtParams vCp{1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0};
                DataCopyPad(velGm[cellOff * 3], velAos, vCp);
                DataCopyExtParams fCp{1, static_cast<uint32_t>(cnt * 19 * sizeof(float)), 0, 0, 0};
                DataCopyPad(fOutGm[cellOff * 19], fOutAos, fCp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> fLocBuf, fOutSoaBuf, fOutAosBuf;
    TBuf<TPosition::VECCALC> rhoBuf, uxBuf, uyBuf, uzBuf, u2Buf, t0Buf, t1Buf, velAosBuf;
    GlobalTensor<float> fInGm, fOutGm, rhoGm, velGm;
    GlobalTensor<uint8_t> solidGm;
    int32_t NZ, NY, NX;
    float omega;
};

extern "C" __global__ __aicore__ void lbm_d3q19_kernel(
    GM_ADDR f_in, GM_ADDR solid, GM_ADDR f_out, GM_ADDR rho_out, GM_ADDR vel_out,
    int32_t NZ, int32_t NY, int32_t NX, float omega) {
    LbmD3Q19Oracle op;
    op.Init(f_in, solid, f_out, rho_out, vel_out, NZ, NY, NX, omega);
    op.Process();
}

void launch_lbm_d3q19(
    uint32_t blockDim, void* stream,
    void* f_in, void* solid, void* f_out, void* rho_out, void* vel_out,
    int32_t NZ, int32_t NY, int32_t NX, float omega) {
    lbm_d3q19_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(f_in), reinterpret_cast<uint8_t*>(solid),
        reinterpret_cast<uint8_t*>(f_out), reinterpret_cast<uint8_t*>(rho_out),
        reinterpret_cast<uint8_t*>(vel_out), NZ, NY, NX, omega);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def lbm_d3q19_collide_stream(
    f_in: torch.Tensor,
    solid: torch.Tensor,
    omega: float = 1.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.lbm_d3q19_collide_stream(f_in, solid, float(omega))
SOL_EOF

bash build.sh
python3 dev_bench.py
