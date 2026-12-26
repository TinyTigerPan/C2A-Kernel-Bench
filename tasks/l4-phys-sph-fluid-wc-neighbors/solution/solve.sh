#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 128;
constexpr int32_t MAX_K = 64;
constexpr float PI_F = 3.14159265358979323846f;

class SphPass1Oracle {
public:
    __aicore__ inline SphPass1Oracle() {}

    __aicore__ inline void Init(
        GM_ADDR pos, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho_out, GM_ADDR pr2_out,
        int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos) {
        this->N = N; this->K = K;
        this->h = h; this->rho0 = rho0; this->c0 = c0; this->gamma_eos = gamma_eos;
        posGm.SetGlobalBuffer((__gm__ float*)pos, N * 3);
        massGm.SetGlobalBuffer((__gm__ float*)mass, N);
        nbrGm.SetGlobalBuffer((__gm__ int32_t*)nbr_idx, N * K);
        rhoGm.SetGlobalBuffer((__gm__ float*)rho_out, N);
        pr2Gm.SetGlobalBuffer((__gm__ float*)pr2_out, N);

        // UB ~58 KB:
        pipe.InitBuffer(posIRawBuf, TILE * 3 * sizeof(float));        // 1.5 KB
        pipe.InitBuffer(nbrBuf, TILE * MAX_K * sizeof(int32_t));      // 32 KB
        pipe.InitBuffer(posJSlotBuf, TILE * 8 * sizeof(float));       // 4 KB (32B-aligned MTE2 slots!)
        pipe.InitBuffer(massJSlotBuf, TILE * 8 * sizeof(float));      // 4 KB
        pipe.InitBuffer(gOff3Buf, TILE * sizeof(uint32_t));           // 0.5 KB
        pipe.InitBuffer(gOff8Buf, TILE * sizeof(uint32_t));           // 0.5 KB
        pipe.InitBuffer(vecPoolBuf, 16 * TILE * sizeof(float));       // 8 KB
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t perCore = (N + coreNum - 1) / coreNum;
        int64_t iStart = coreIdx * perCore;
        int64_t iEnd = iStart + perCore;
        if (iEnd > N) iEnd = N;
        if (iStart >= iEnd) return;

        float inv_h = 1.0f / h;
        float alpha_d = 21.0f / (16.0f * PI_F * h * h * h);
        float inv_rho0 = 1.0f / rho0;
        float B_eos = (rho0 * c0 * c0) / gamma_eos;

        DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};

        LocalTensor<uint32_t> gOff3 = gOff3Buf.Get<uint32_t>();
        LocalTensor<uint32_t> gOff8 = gOff8Buf.Get<uint32_t>();
        for (int32_t i = 0; i < TILE; ++i) {
            gOff3.SetValue(i, static_cast<uint32_t>(i * 3 * sizeof(float)));
            gOff8.SetValue(i, static_cast<uint32_t>(i * 8 * sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> posIRaw = posIRawBuf.Get<float>();
        LocalTensor<int32_t> nbrU = nbrBuf.Get<int32_t>();
        LocalTensor<float> posJSlot = posJSlotBuf.Get<float>();
        LocalTensor<float> massJSlot = massJSlotBuf.Get<float>();
        LocalTensor<float> pool = vecPoolBuf.Get<float>();

        LocalTensor<float> xi = pool[0 * TILE], yi = pool[1 * TILE], zi = pool[2 * TILE];
        LocalTensor<float> xj = pool[3 * TILE], yj = pool[4 * TILE], zj = pool[5 * TILE];
        LocalTensor<float> mj = pool[6 * TILE], vmask = pool[7 * TILE];
        LocalTensor<float> rho = pool[8 * TILE], pr2 = pool[9 * TILE];
        LocalTensor<float> dx = pool[10 * TILE], dy = pool[11 * TILE], dz = pool[12 * TILE];
        LocalTensor<float> t1 = pool[13 * TILE], t2 = pool[14 * TILE], t3 = pool[15 * TILE];

        for (int64_t i0 = iStart; i0 < iEnd; i0 += TILE) {
            int32_t cnt = static_cast<int32_t>(iEnd - i0);
            if (cnt > TILE) cnt = TILE;
            int32_t cntA = ((cnt + 7) / 8) * 8;

            DataCopyPad(posIRaw, posGm[i0 * 3], {1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(rho, massGm[i0], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, padF);
            if (K > 0) {
                DataCopyPad(nbrU, nbrGm[i0 * K], {1, static_cast<uint32_t>(cnt * K * sizeof(int32_t)), 0, 0, 0}, padI);
            }
            PipeBarrier<PIPE_ALL>();

            Gather(xi, posIRaw, gOff3, 0, cntA);
            Gather(yi, posIRaw, gOff3, 4, cntA);
            Gather(zi, posIRaw, gOff3, 8, cntA);
            Muls(rho, rho, alpha_d, cntA); // self-contribution m_i * alpha_d
            PipeBarrier<PIPE_V>();

            for (int32_t k = 0; k < K; ++k) {
                // Issue all cnt neighbor MTE2 DataCopyPads in parallel (zero GM GetValue!)
                for (int32_t t = 0; t < cnt; ++t) {
                    int32_t j = nbrU.GetValue(t * K + k);
                    int64_t gi = i0 + t;
                    if (j >= 0 && j != gi) {
                        vmask.SetValue(t, 1.0f);
                        DataCopyPad(posJSlot[t * 8], posGm[static_cast<int64_t>(j) * 3], {1, 12, 0, 0, 0}, padF);
                        DataCopyPad(massJSlot[t * 8], massGm[j], {1, 4, 0, 0, 0}, padF);
                    } else {
                        vmask.SetValue(t, 0.0f);
                        posJSlot.SetValue(t * 8 + 0, 0.0f);
                        posJSlot.SetValue(t * 8 + 1, 0.0f);
                        posJSlot.SetValue(t * 8 + 2, 0.0f);
                        massJSlot.SetValue(t * 8 + 0, 0.0f);
                    }
                }
                for (int32_t t = cnt; t < cntA; ++t) {
                    vmask.SetValue(t, 0.0f);
                    posJSlot.SetValue(t * 8 + 0, 0.0f);
                    posJSlot.SetValue(t * 8 + 1, 0.0f);
                    posJSlot.SetValue(t * 8 + 2, 0.0f);
                    massJSlot.SetValue(t * 8 + 0, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();

                Gather(xj, posJSlot, gOff8, 0, cntA);
                Gather(yj, posJSlot, gOff8, 4, cntA);
                Gather(zj, posJSlot, gOff8, 8, cntA);
                Gather(mj, massJSlot, gOff8, 0, cntA);
                PipeBarrier<PIPE_V>();

                // Vector Wendland-C2 density accumulation (100% branchless via t = max(1 - 0.5*q, 0)!)
                Sub(dx, xi, xj, cntA);
                Sub(dy, yi, yj, cntA);
                Sub(dz, zi, zj, cntA);
                PipeBarrier<PIPE_V>();
                Mul(t1, dx, dx, cntA); Mul(t2, dy, dy, cntA); Mul(t3, dz, dz, cntA); PipeBarrier<PIPE_V>();
                Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>();
                Sqrt(t1, t1, cntA); PipeBarrier<PIPE_V>();
                Muls(t1, t1, inv_h, cntA); PipeBarrier<PIPE_V>(); // t1 = q

                Muls(t2, t1, -0.5f, cntA); PipeBarrier<PIPE_V>();
                Adds(t2, t2, 1.0f, cntA); PipeBarrier<PIPE_V>();
                Maxs(t2, t2, 0.0f, cntA); PipeBarrier<PIPE_V>(); // t2 = max(1 - 0.5*q, 0)
                Mul(t2, t2, t2, cntA); PipeBarrier<PIPE_V>();
                Mul(t2, t2, t2, cntA); PipeBarrier<PIPE_V>();    // t2 = t^4

                Muls(t3, t1, 2.0f, cntA); PipeBarrier<PIPE_V>();
                Adds(t3, t3, 1.0f, cntA); PipeBarrier<PIPE_V>(); // t3 = 2*q + 1
                Mul(t2, t2, t3, cntA); PipeBarrier<PIPE_V>();
                Mul(t2, t2, mj, cntA); PipeBarrier<PIPE_V>();
                Mul(t2, t2, vmask, cntA); PipeBarrier<PIPE_V>();
                Axpy(rho, t2, alpha_d, cntA);
                PipeBarrier<PIPE_V>();
            }

            // Guard padding elements before Tait EOS Ln/Div
            if (cnt < cntA) {
                PipeBarrier<PIPE_ALL>();
                for (int32_t t = cnt; t < cntA; ++t) rho.SetValue(t, rho0);
                PipeBarrier<PIPE_ALL>();
            }

            // Tait EOS: P = B_eos * (exp(gamma * ln(max(rho/rho0, 1e-6))) - 1), pr2 = P / rho^2
            Muls(t1, rho, inv_rho0, cntA); PipeBarrier<PIPE_V>();
            Maxs(t1, t1, 1e-6f, cntA); PipeBarrier<PIPE_V>();
            Ln(t1, t1, cntA); PipeBarrier<PIPE_V>();
            Muls(t1, t1, gamma_eos, cntA); PipeBarrier<PIPE_V>();
            Exp(t1, t1, cntA); PipeBarrier<PIPE_V>();
            Adds(t1, t1, -1.0f, cntA); PipeBarrier<PIPE_V>();
            Muls(t1, t1, B_eos, cntA); PipeBarrier<PIPE_V>(); // t1 = P
            Mul(t2, rho, rho, cntA); PipeBarrier<PIPE_V>();
            Div(pr2, t1, t2, cntA);
            PipeBarrier<PIPE_ALL>();

            DataCopyPad(rhoGm[i0], rho, {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0});
            DataCopyPad(pr2Gm[i0], pr2, {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> posIRawBuf, nbrBuf, posJSlotBuf, massJSlotBuf, gOff3Buf, gOff8Buf, vecPoolBuf;
    GlobalTensor<float> posGm, massGm, rhoGm, pr2Gm;
    GlobalTensor<int32_t> nbrGm;
    int64_t N;
    int32_t K;
    float h, rho0, c0, gamma_eos;
};

class SphPass2Oracle {
public:
    __aicore__ inline SphPass2Oracle() {}

    __aicore__ inline void Init(
        GM_ADDR pos, GM_ADDR vel, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho, GM_ADDR pr2, GM_ADDR accel_out,
        int64_t N, int32_t K, float h, float c0, float alpha_visc) {
        this->N = N; this->K = K;
        this->h = h; this->c0 = c0; this->alpha_visc = alpha_visc;
        posGm.SetGlobalBuffer((__gm__ float*)pos, N * 3);
        velGm.SetGlobalBuffer((__gm__ float*)vel, N * 3);
        massGm.SetGlobalBuffer((__gm__ float*)mass, N);
        nbrGm.SetGlobalBuffer((__gm__ int32_t*)nbr_idx, N * K);
        rhoGm.SetGlobalBuffer((__gm__ float*)rho, N);
        pr2Gm.SetGlobalBuffer((__gm__ float*)pr2, N);
        accGm.SetGlobalBuffer((__gm__ float*)accel_out, N * 3);

        // UB ~75 KB:
        pipe.InitBuffer(posIRawBuf, TILE * 3 * sizeof(float));        // 1.5 KB
        pipe.InitBuffer(velIRawBuf, TILE * 3 * sizeof(float));        // 1.5 KB
        pipe.InitBuffer(nbrBuf, TILE * MAX_K * sizeof(int32_t));      // 32 KB
        pipe.InitBuffer(posJSlotBuf, TILE * 8 * sizeof(float));       // 4 KB
        pipe.InitBuffer(velJSlotBuf, TILE * 8 * sizeof(float));       // 4 KB
        pipe.InitBuffer(massJSlotBuf, TILE * 8 * sizeof(float));      // 4 KB
        pipe.InitBuffer(rhoJSlotBuf, TILE * 8 * sizeof(float));       // 4 KB
        pipe.InitBuffer(pr2JSlotBuf, TILE * 8 * sizeof(float));       // 4 KB
        pipe.InitBuffer(gOff3Buf, TILE * sizeof(uint32_t));           // 0.5 KB
        pipe.InitBuffer(gOff8Buf, TILE * sizeof(uint32_t));           // 0.5 KB
        pipe.InitBuffer(vecPoolBuf, 30 * TILE * sizeof(float));       // 15 KB
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t perCore = (N + coreNum - 1) / coreNum;
        int64_t iStart = coreIdx * perCore;
        int64_t iEnd = iStart + perCore;
        if (iEnd > N) iEnd = N;
        if (iStart >= iEnd) return;

        float inv_h = 1.0f / h;
        float alpha_d = 21.0f / (16.0f * PI_F * h * h * h);
        float grad_coeff = -5.0f * alpha_d * inv_h * inv_h;
        float eps_r2 = 0.01f * h * h;
        float visc_num_scale = -alpha_visc * c0 * h;

        DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};

        LocalTensor<uint32_t> gOff3 = gOff3Buf.Get<uint32_t>();
        LocalTensor<uint32_t> gOff8 = gOff8Buf.Get<uint32_t>();
        for (int32_t i = 0; i < TILE; ++i) {
            gOff3.SetValue(i, static_cast<uint32_t>(i * 3 * sizeof(float)));
            gOff8.SetValue(i, static_cast<uint32_t>(i * 8 * sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> posIRaw = posIRawBuf.Get<float>();
        LocalTensor<float> velIRaw = velIRawBuf.Get<float>();
        LocalTensor<int32_t> nbrU = nbrBuf.Get<int32_t>();
        LocalTensor<float> posJSlot = posJSlotBuf.Get<float>();
        LocalTensor<float> velJSlot = velJSlotBuf.Get<float>();
        LocalTensor<float> massJSlot = massJSlotBuf.Get<float>();
        LocalTensor<float> rhoJSlot = rhoJSlotBuf.Get<float>();
        LocalTensor<float> pr2JSlot = pr2JSlotBuf.Get<float>();
        LocalTensor<float> pool = vecPoolBuf.Get<float>();

        LocalTensor<float> xi = pool[0 * TILE], yi = pool[1 * TILE], zi = pool[2 * TILE];
        LocalTensor<float> vxi = pool[3 * TILE], vyi = pool[4 * TILE], vzi = pool[5 * TILE];
        LocalTensor<float> rhoi = pool[6 * TILE], pr2i = pool[7 * TILE];
        LocalTensor<float> ax = pool[8 * TILE], ay = pool[9 * TILE], az = pool[10 * TILE];
        LocalTensor<float> xj = pool[11 * TILE], yj = pool[12 * TILE], zj = pool[13 * TILE];
        LocalTensor<float> vxj = pool[14 * TILE], vyj = pool[15 * TILE], vzj = pool[16 * TILE];
        LocalTensor<float> mj = pool[17 * TILE], rhoj = pool[18 * TILE], pr2j = pool[19 * TILE];
        LocalTensor<float> vmask = pool[20 * TILE];
        LocalTensor<float> dx = pool[21 * TILE], dy = pool[22 * TILE], dz = pool[23 * TILE];
        LocalTensor<float> r2 = pool[24 * TILE], gfac = pool[25 * TILE], pi_ij = pool[26 * TILE];
        LocalTensor<float> t1 = pool[27 * TILE], t2 = pool[28 * TILE], t3 = pool[29 * TILE];

        for (int64_t i0 = iStart; i0 < iEnd; i0 += TILE) {
            int32_t cnt = static_cast<int32_t>(iEnd - i0);
            if (cnt > TILE) cnt = TILE;
            int32_t cntA = ((cnt + 7) / 8) * 8;

            DataCopyPad(posIRaw, posGm[i0 * 3], {1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(velIRaw, velGm[i0 * 3], {1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(rhoi, rhoGm[i0], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(pr2i, pr2Gm[i0], {1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0}, padF);
            if (K > 0) {
                DataCopyPad(nbrU, nbrGm[i0 * K], {1, static_cast<uint32_t>(cnt * K * sizeof(int32_t)), 0, 0, 0}, padI);
            }
            PipeBarrier<PIPE_ALL>();

            Gather(xi, posIRaw, gOff3, 0, cntA);
            Gather(yi, posIRaw, gOff3, 4, cntA);
            Gather(zi, posIRaw, gOff3, 8, cntA);
            Gather(vxi, velIRaw, gOff3, 0, cntA);
            Gather(vyi, velIRaw, gOff3, 4, cntA);
            Gather(vzi, velIRaw, gOff3, 8, cntA);
            Duplicate(ax, 0.0f, cntA);
            Duplicate(ay, 0.0f, cntA);
            Duplicate(az, 0.0f, cntA);
            PipeBarrier<PIPE_V>();

            if (cnt < cntA) {
                PipeBarrier<PIPE_ALL>();
                for (int32_t t = cnt; t < cntA; ++t) rhoi.SetValue(t, 1.0f);
                PipeBarrier<PIPE_ALL>();
            }

            for (int32_t k = 0; k < K; ++k) {
                // Parallel MTE2 DataCopyPad gather for all cnt neighbors (100% cache-coherent with Pass 1!)
                for (int32_t t = 0; t < cnt; ++t) {
                    int32_t j = nbrU.GetValue(t * K + k);
                    int64_t gi = i0 + t;
                    if (j >= 0 && j != gi) {
                        vmask.SetValue(t, 1.0f);
                        DataCopyPad(posJSlot[t * 8], posGm[static_cast<int64_t>(j) * 3], {1, 12, 0, 0, 0}, padF);
                        DataCopyPad(velJSlot[t * 8], velGm[static_cast<int64_t>(j) * 3], {1, 12, 0, 0, 0}, padF);
                        DataCopyPad(massJSlot[t * 8], massGm[j], {1, 4, 0, 0, 0}, padF);
                        DataCopyPad(rhoJSlot[t * 8], rhoGm[j], {1, 4, 0, 0, 0}, padF);
                        DataCopyPad(pr2JSlot[t * 8], pr2Gm[j], {1, 4, 0, 0, 0}, padF);
                    } else {
                        vmask.SetValue(t, 0.0f);
                        posJSlot.SetValue(t * 8 + 0, 0.0f); posJSlot.SetValue(t * 8 + 1, 0.0f); posJSlot.SetValue(t * 8 + 2, 0.0f);
                        velJSlot.SetValue(t * 8 + 0, 0.0f); velJSlot.SetValue(t * 8 + 1, 0.0f); velJSlot.SetValue(t * 8 + 2, 0.0f);
                        massJSlot.SetValue(t * 8 + 0, 0.0f);
                        rhoJSlot.SetValue(t * 8 + 0, 1.0f);
                        pr2JSlot.SetValue(t * 8 + 0, 0.0f);
                    }
                }
                for (int32_t t = cnt; t < cntA; ++t) {
                    vmask.SetValue(t, 0.0f);
                    posJSlot.SetValue(t * 8 + 0, 0.0f); posJSlot.SetValue(t * 8 + 1, 0.0f); posJSlot.SetValue(t * 8 + 2, 0.0f);
                    velJSlot.SetValue(t * 8 + 0, 0.0f); velJSlot.SetValue(t * 8 + 1, 0.0f); velJSlot.SetValue(t * 8 + 2, 0.0f);
                    massJSlot.SetValue(t * 8 + 0, 0.0f);
                    rhoJSlot.SetValue(t * 8 + 0, 1.0f);
                    pr2JSlot.SetValue(t * 8 + 0, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();

                Gather(xj, posJSlot, gOff8, 0, cntA); Gather(yj, posJSlot, gOff8, 4, cntA); Gather(zj, posJSlot, gOff8, 8, cntA);
                Gather(vxj, velJSlot, gOff8, 0, cntA); Gather(vyj, velJSlot, gOff8, 4, cntA); Gather(vzj, velJSlot, gOff8, 8, cntA);
                Gather(mj, massJSlot, gOff8, 0, cntA);
                Gather(rhoj, rhoJSlot, gOff8, 0, cntA);
                Gather(pr2j, pr2JSlot, gOff8, 0, cntA);
                PipeBarrier<PIPE_V>();

                // dr = pos_i - pos_j, r2 = |dr|^2, q = sqrt(r2)/h, gfac = grad_coeff * max(1 - 0.5*q, 0)^3
                Sub(dx, xi, xj, cntA); Sub(dy, yi, yj, cntA); Sub(dz, zi, zj, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, dx, dx, cntA); Mul(t2, dy, dy, cntA); Mul(t3, dz, dz, cntA); PipeBarrier<PIPE_V>();
                Add(r2, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(r2, r2, t3, cntA); PipeBarrier<PIPE_V>();
                Sqrt(t1, r2, cntA); PipeBarrier<PIPE_V>();
                Muls(t1, t1, -0.5f * inv_h, cntA); PipeBarrier<PIPE_V>();
                Adds(t1, t1, 1.0f, cntA); PipeBarrier<PIPE_V>();
                Maxs(t1, t1, 0.0f, cntA); PipeBarrier<PIPE_V>(); // t = max(1 - 0.5*q, 0)
                Mul(t2, t1, t1, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, t2, t1, cntA); PipeBarrier<PIPE_V>();    // t^3
                Muls(gfac, t1, grad_coeff, cntA);

                // Monaghan artificial viscosity (branchless via vdotr_neg = min(vdotr, 0)!)
                Sub(t1, vxi, vxj, cntA); Sub(t2, vyi, vyj, cntA); Sub(t3, vzi, vzj, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, t1, dx, cntA); Mul(t2, t2, dy, cntA); Mul(t3, t3, dz, cntA); PipeBarrier<PIPE_V>();
                Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>(); // vdotr
                Mins(t1, t1, 0.0f, cntA); PipeBarrier<PIPE_V>(); // min(vdotr, 0)
                Muls(t1, t1, visc_num_scale, cntA); // num = -alpha_visc * c0 * h * min(vdotr, 0)

                Adds(t2, r2, eps_r2, cntA);
                Add(t3, rhoi, rhoj, cntA); PipeBarrier<PIPE_V>();
                Muls(t3, t3, 0.5f, cntA); PipeBarrier<PIPE_V>();
                Mul(t2, t2, t3, cntA); PipeBarrier<PIPE_V>(); // denom = (r2 + eps_r2) * rho_bar
                Div(pi_ij, t1, t2, cntA); PipeBarrier<PIPE_V>();

                // f = -vmask * mj * (pr2i + pr2j + pi_ij) * gfac
                Add(t1, pr2i, pr2j, cntA); PipeBarrier<PIPE_V>();
                Add(t1, t1, pi_ij, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, t1, gfac, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, t1, mj, cntA); PipeBarrier<PIPE_V>();
                Mul(t1, t1, vmask, cntA); PipeBarrier<PIPE_V>();
                Muls(t1, t1, -1.0f, cntA); PipeBarrier<PIPE_V>();

                // acc += f * dr
                Mul(t2, t1, dx, cntA); PipeBarrier<PIPE_V>(); Add(ax, ax, t2, cntA);
                Mul(t2, t1, dy, cntA); PipeBarrier<PIPE_V>(); Add(ay, ay, t2, cntA);
                Mul(t2, t1, dz, cntA); PipeBarrier<PIPE_V>(); Add(az, az, t2, cntA);
                PipeBarrier<PIPE_V>();
            }

            PipeBarrier<PIPE_ALL>();
            for (int32_t t = 0; t < cnt; ++t) {
                posIRaw.SetValue(t * 3 + 0, ax.GetValue(t));
                posIRaw.SetValue(t * 3 + 1, ay.GetValue(t));
                posIRaw.SetValue(t * 3 + 2, az.GetValue(t));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(accGm[i0 * 3], posIRaw, {1, static_cast<uint32_t>(cnt * 3 * sizeof(float)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> posIRawBuf, velIRawBuf, nbrBuf;
    TBuf<QuePosition::VECCALC> posJSlotBuf, velJSlotBuf, massJSlotBuf, rhoJSlotBuf, pr2JSlotBuf;
    TBuf<QuePosition::VECCALC> gOff3Buf, gOff8Buf, vecPoolBuf;
    GlobalTensor<float> posGm, velGm, massGm, rhoGm, pr2Gm, accGm;
    GlobalTensor<int32_t> nbrGm;
    int64_t N;
    int32_t K;
    float h, c0, alpha_visc;
};

extern "C" __global__ __aicore__ void sph_pass1_kernel(
    GM_ADDR pos, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho_out, GM_ADDR pr2_out,
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos) {
    SphPass1Oracle op;
    op.Init(pos, mass, nbr_idx, rho_out, pr2_out, N, K, h, rho0, c0, gamma_eos);
    op.Process();
}

extern "C" __global__ __aicore__ void sph_pass2_kernel(
    GM_ADDR pos, GM_ADDR vel, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho, GM_ADDR pr2, GM_ADDR accel_out,
    int64_t N, int32_t K, float h, float c0, float alpha_visc) {
    SphPass2Oracle op;
    op.Init(pos, vel, mass, nbr_idx, rho, pr2, accel_out, N, K, h, c0, alpha_visc);
    op.Process();
}

void launch_sph_fluid_wendland_c2(
    uint32_t blockDim, void* stream,
    void* pos, void* vel, void* mass, void* nbr_idx,
    void* rho_out, void* pr2_buf, void* accel_out,
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos, float alpha_visc) {
    sph_pass1_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(mass),
        reinterpret_cast<uint8_t*>(nbr_idx), reinterpret_cast<uint8_t*>(rho_out),
        reinterpret_cast<uint8_t*>(pr2_buf), N, K, h, rho0, c0, gamma_eos);
    sph_pass2_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(vel),
        reinterpret_cast<uint8_t*>(mass), reinterpret_cast<uint8_t*>(nbr_idx),
        reinterpret_cast<uint8_t*>(rho_out), reinterpret_cast<uint8_t*>(pr2_buf),
        reinterpret_cast<uint8_t*>(accel_out), N, K, h, c0, alpha_visc);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def sph_fluid_wendland_c2(
    pos: torch.Tensor,
    vel: torch.Tensor,
    mass: torch.Tensor,
    nbr_idx: torch.Tensor,
    h: float,
    rho0: float,
    c0: float,
    gamma_eos: float,
    alpha_visc: float,
):
    res = c2a_ext.sph_fluid_wendland_c2(pos, vel, mass, nbr_idx, h, rho0, c0, gamma_eos, alpha_visc)
    return res[0], res[1]
SOL_EOF

bash build.sh
python3 dev_bench.py
