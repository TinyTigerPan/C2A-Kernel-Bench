#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle baseline:
// Parallelizes atoms across 40 AI Cores, processes neighbors in vectorized UB tiles of TILE_M=64,
// computes minimum-image PBC, Lorentz-Berthelot LJ 12-6 + Reaction-Field electrostatics in FP32 vector unit.
constexpr int32_t TILE_M = 64;

class LjCoulombForceOracle {
public:
    __aicore__ inline LjCoulombForceOracle() {}

    __aicore__ inline void Init(
        GM_ADDR pos, GM_ADDR charges, GM_ADDR sigma, GM_ADDR epsilon, GM_ADDR nbr_idx,
        GM_ADDR forces, GM_ADDR energy,
        int64_t N, int32_t max_nbr,
        float box_x, float box_y, float box_z,
        float rcut, float k_rf, float c_rf, float coulomb_const) {
        posGm.SetGlobalBuffer((__gm__ float*)pos, N * 3);
        qGm.SetGlobalBuffer((__gm__ float*)charges, N);
        sigGm.SetGlobalBuffer((__gm__ float*)sigma, N);
        epsGm.SetGlobalBuffer((__gm__ float*)epsilon, N);
        nbrGm.SetGlobalBuffer((__gm__ int32_t*)nbr_idx, N * max_nbr);
        forceGm.SetGlobalBuffer((__gm__ float*)forces, N * 3);
        energyGm.SetGlobalBuffer((__gm__ float*)energy, N);

        this->N = N;
        this->maxNbr = max_nbr;
        this->bx = box_x; this->by = box_y; this->bz = box_z;
        this->invBx = 1.0f / box_x; this->invBy = 1.0f / box_y; this->invBz = 1.0f / box_z;
        this->rcut2 = rcut * rcut;
        this->kRf = k_rf;
        this->cRf = c_rf;
        this->coulConst = coulomb_const;

        pipe.InitBuffer(nbrBuf, TILE_M * sizeof(int32_t));
        pipe.InitBuffer(dxBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(dyBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(dzBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(qjBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(sigBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(epsBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(maskBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(r2Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(invRBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(invR2Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(t0Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(t1Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(t2Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(t3Buf, TILE_M * sizeof(float));
        pipe.InitBuffer(iTmpBuf, TILE_M * sizeof(int32_t));
        pipe.InitBuffer(workBuf, TILE_M * sizeof(float));
        pipe.InitBuffer(outFBuf, 8 * sizeof(float));
        pipe.InitBuffer(outEBuf, 8 * sizeof(float));
    }

    __aicore__ inline void ApplyPbcVec(
        LocalTensor<float>& d, LocalTensor<float>& t0, LocalTensor<int32_t>& iTmp,
        float boxL, float invBoxL, int32_t cnt) {
        Muls(t0, d, invBoxL, cnt);
        PipeBarrier<PIPE_V>();
        Cast(iTmp, t0, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
        Cast(t0, iTmp, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, boxL, cnt);
        PipeBarrier<PIPE_V>();
        Sub(d, d, t0, cnt);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        LocalTensor<int32_t> nbr = nbrBuf.Get<int32_t>();
        LocalTensor<float> dx = dxBuf.Get<float>();
        LocalTensor<float> dy = dyBuf.Get<float>();
        LocalTensor<float> dz = dzBuf.Get<float>();
        LocalTensor<float> qj = qjBuf.Get<float>();
        LocalTensor<float> sigJ = sigBuf.Get<float>();
        LocalTensor<float> epsJ = epsBuf.Get<float>();
        LocalTensor<float> vmask = maskBuf.Get<float>();
        LocalTensor<float> r2 = r2Buf.Get<float>();
        LocalTensor<float> invR = invRBuf.Get<float>();
        LocalTensor<float> invR2 = invR2Buf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> t2 = t2Buf.Get<float>();
        LocalTensor<float> t3 = t3Buf.Get<float>();
        LocalTensor<int32_t> iTmp = iTmpBuf.Get<int32_t>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> outF = outFBuf.Get<float>();
        LocalTensor<float> outE = outEBuf.Get<float>();

        for (int64_t i = coreIdx; i < N; i += coreNum) {
            float xi = posGm.GetValue(i * 3 + 0);
            float yi = posGm.GetValue(i * 3 + 1);
            float zi = posGm.GetValue(i * 3 + 2);
            float qi = qGm.GetValue(i);
            float si = sigGm.GetValue(i);
            float ei = epsGm.GetValue(i);

            float fx = 0.0f, fy = 0.0f, fz = 0.0f, en = 0.0f;

            for (int32_t m0 = 0; m0 < maxNbr; m0 += TILE_M) {
                int32_t cnt = maxNbr - m0;
                if (cnt > TILE_M) cnt = TILE_M;
                int32_t cntAligned = ((cnt + 7) / 8) * 8;

                DataCopyExtParams nCp{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
                DataCopyPadExtParams<int32_t> nPad{false, 0, 0, 0};
                DataCopyPad(nbr, nbrGm[i * maxNbr + m0], nCp, nPad);
                PipeBarrier<PIPE_ALL>();

                int32_t anyValid = 0;
                for (int32_t t = 0; t < cnt; ++t) {
                    int32_t j = nbr.GetValue(t);
                    if (j >= 0) {
                        anyValid = 1;
                        int64_t j3 = static_cast<int64_t>(j) * 3;
                        dx.SetValue(t, xi - posGm.GetValue(j3 + 0));
                        dy.SetValue(t, yi - posGm.GetValue(j3 + 1));
                        dz.SetValue(t, zi - posGm.GetValue(j3 + 2));
                        qj.SetValue(t, qGm.GetValue(j));
                        sigJ.SetValue(t, sigGm.GetValue(j));
                        epsJ.SetValue(t, epsGm.GetValue(j));
                        vmask.SetValue(t, 1.0f);
                    } else {
                        dx.SetValue(t, 1.0f); dy.SetValue(t, 0.0f); dz.SetValue(t, 0.0f);
                        qj.SetValue(t, 0.0f); sigJ.SetValue(t, 0.3f); epsJ.SetValue(t, 0.0f);
                        vmask.SetValue(t, 0.0f);
                    }
                }
                for (int32_t t = cnt; t < cntAligned; ++t) {
                    dx.SetValue(t, 1.0f); dy.SetValue(t, 0.0f); dz.SetValue(t, 0.0f);
                    qj.SetValue(t, 0.0f); sigJ.SetValue(t, 0.3f); epsJ.SetValue(t, 0.0f);
                    vmask.SetValue(t, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();
                if (!anyValid) continue;

                ApplyPbcVec(dx, t0, iTmp, bx, invBx, cntAligned);
                ApplyPbcVec(dy, t0, iTmp, by, invBy, cntAligned);
                ApplyPbcVec(dz, t0, iTmp, bz, invBz, cntAligned);

                // r2 = dx^2 + dy^2 + dz^2
                Mul(t0, dx, dx, cntAligned);
                Mul(t1, dy, dy, cntAligned);
                Mul(t2, dz, dz, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(r2, t0, t1, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(r2, r2, t2, cntAligned);
                PipeBarrier<PIPE_ALL>();

                // Cutoff mask and safe r2
                for (int32_t t = 0; t < cnt; ++t) {
                    float d2 = r2.GetValue(t);
                    if (vmask.GetValue(t) > 0.5f && d2 < rcut2 && d2 > 1e-12f) {
                        vmask.SetValue(t, 1.0f);
                    } else {
                        vmask.SetValue(t, 0.0f);
                        r2.SetValue(t, 1.0f);
                    }
                }
                for (int32_t t = cnt; t < cntAligned; ++t) {
                    r2.SetValue(t, 1.0f);
                }
                PipeBarrier<PIPE_ALL>();

                // invR = rsqrt(r2) + 1 Newton-Raphson step for full FP32 accuracy
                Rsqrt(invR, r2, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t0, invR, invR, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t0, t0, r2, cntAligned);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, -0.5f, cntAligned);
                PipeBarrier<PIPE_V>();
                Adds(t0, t0, 1.5f, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(invR, invR, t0, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(invR2, invR, invR, cntAligned);
                PipeBarrier<PIPE_V>();

                // Lorentz-Berthelot: sig_ij = 0.5*(si + sigJ), eps_ij = sqrt(ei * epsJ)
                Adds(t0, sigJ, si, cntAligned);
                Muls(t1, epsJ, ei, cntAligned);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, 0.5f, cntAligned);
                Sqrt(t1, t1, cntAligned); // eps_ij in t1
                PipeBarrier<PIPE_V>();

                // sr2 = sig_ij^2 * invR2, sr6 = sr2^3, sr12 = sr6^2
                Mul(t0, t0, t0, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t0, t0, invR2, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t2, t0, t0, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t2, t2, t0, cntAligned); // sr6 in t2
                PipeBarrier<PIPE_V>();
                Mul(t3, t2, t2, cntAligned); // sr12 in t3
                PipeBarrier<PIPE_V>();

                // u_lj in t0 = 4 * eps_ij * (sr12 - sr6)
                Sub(t0, t3, t2, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t0, t0, t1, cntAligned);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, 4.0f, cntAligned);
                PipeBarrier<PIPE_V>();

                // f_lj in t3 = 24 * eps_ij * (2*sr12 - sr6) * invR2
                Muls(t3, t3, 2.0f, cntAligned);
                PipeBarrier<PIPE_V>();
                Sub(t3, t3, t2, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t3, t3, t1, cntAligned);
                PipeBarrier<PIPE_V>();
                Muls(t3, t3, 24.0f, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t3, t3, invR2, cntAligned);
                PipeBarrier<PIPE_V>();

                // qq = coulConst * qi * qj in t1
                Muls(t1, qj, coulConst * qi, cntAligned);
                PipeBarrier<PIPE_V>();

                // u_coul = qq * (invR + kRf * r2 - cRf) -> add to t0
                Muls(t2, r2, kRf, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(t2, t2, invR, cntAligned);
                PipeBarrier<PIPE_V>();
                Adds(t2, t2, -cRf, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t2, t2, t1, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(t0, t0, t2, cntAligned); // u_tot in t0
                PipeBarrier<PIPE_V>();
                Mul(t0, t0, vmask, cntAligned);
                PipeBarrier<PIPE_V>();

                // f_coul = qq * (invR * invR2 - 2*kRf) -> add to t3
                Mul(t2, invR, invR2, cntAligned);
                PipeBarrier<PIPE_V>();
                Adds(t2, t2, -2.0f * kRf, cntAligned);
                PipeBarrier<PIPE_V>();
                Mul(t2, t2, t1, cntAligned);
                PipeBarrier<PIPE_V>();
                Add(t3, t3, t2, cntAligned); // f_tot in t3
                PipeBarrier<PIPE_V>();
                Mul(t3, t3, vmask, cntAligned);
                PipeBarrier<PIPE_V>();

                // Reduce energy and forces
                ReduceSum<float>(t1, t0, work, cntAligned);
                PipeBarrier<PIPE_ALL>();
                en += 0.5f * t1.GetValue(0);

                Mul(t0, t3, dx, cntAligned);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(t1, t0, work, cntAligned);
                PipeBarrier<PIPE_ALL>();
                fx += t1.GetValue(0);

                Mul(t0, t3, dy, cntAligned);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(t1, t0, work, cntAligned);
                PipeBarrier<PIPE_ALL>();
                fy += t1.GetValue(0);

                Mul(t0, t3, dz, cntAligned);
                PipeBarrier<PIPE_V>();
                ReduceSum<float>(t1, t0, work, cntAligned);
                PipeBarrier<PIPE_ALL>();
                fz += t1.GetValue(0);
                PipeBarrier<PIPE_ALL>();
            }

            outF.SetValue(0, fx);
            outF.SetValue(1, fy);
            outF.SetValue(2, fz);
            outE.SetValue(0, en);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams fCp{1, 3 * sizeof(float), 0, 0, 0};
            DataCopyPad(forceGm[i * 3], outF, fCp);
            DataCopyExtParams eCp{1, sizeof(float), 0, 0, 0};
            DataCopyPad(energyGm[i], outE, eCp);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> nbrBuf, dxBuf, dyBuf, dzBuf, qjBuf, sigBuf, epsBuf, maskBuf;
    TBuf<TPosition::VECCALC> r2Buf, invRBuf, invR2Buf, t0Buf, t1Buf, t2Buf, t3Buf, iTmpBuf, workBuf;
    TBuf<TPosition::VECCALC> outFBuf, outEBuf;
    GlobalTensor<float> posGm, qGm, sigGm, epsGm, forceGm, energyGm;
    GlobalTensor<int32_t> nbrGm;
    int64_t N;
    int32_t maxNbr;
    float bx, by, bz, invBx, invBy, invBz, rcut2, kRf, cRf, coulConst;
};

extern "C" __global__ __aicore__ void lj_coulomb_force_kernel(
    GM_ADDR pos, GM_ADDR charges, GM_ADDR sigma, GM_ADDR epsilon, GM_ADDR nbr_idx,
    GM_ADDR forces, GM_ADDR energy,
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const) {
    LjCoulombForceOracle op;
    op.Init(pos, charges, sigma, epsilon, nbr_idx, forces, energy,
            N, max_nbr, box_x, box_y, box_z, rcut, k_rf, c_rf, coulomb_const);
    op.Process();
}

void launch_lj_coulomb_force(
    uint32_t blockDim, void* stream,
    void* pos, void* charges, void* sigma, void* epsilon, void* nbr_idx,
    void* forces, void* energy,
    int64_t N, int32_t max_nbr,
    float box_x, float box_y, float box_z,
    float rcut, float k_rf, float c_rf, float coulomb_const) {
    lj_coulomb_force_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(charges),
        reinterpret_cast<uint8_t*>(sigma), reinterpret_cast<uint8_t*>(epsilon),
        reinterpret_cast<uint8_t*>(nbr_idx), reinterpret_cast<uint8_t*>(forces),
        reinterpret_cast<uint8_t*>(energy), N, max_nbr,
        box_x, box_y, box_z, rcut, k_rf, c_rf, coulomb_const);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def lj_coulomb_force(
    pos: torch.Tensor,
    charges: torch.Tensor,
    sigma: torch.Tensor,
    epsilon: torch.Tensor,
    nbr_idx: torch.Tensor,
    box: torch.Tensor,
    rcut: float = 1.0,
    k_rf: float = 0.483,
    c_rf: float = 1.483,
    coulomb_const: float = 138.935456,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.lj_coulomb_force(
        pos, charges, sigma, epsilon, nbr_idx, box,
        float(rcut), float(k_rf), float(c_rf), float(coulomb_const)
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
