#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 256;
constexpr int32_t MAX_SH_CACHE = 4096;
constexpr float TWO_PI_5_2 = 34.986836655249726f;

class DftEriRysOracle {
public:
    __aicore__ inline DftEriRysOracle() {}

    __aicore__ inline void Init(
        GM_ADDR sh_centers, GM_ADDR sh_alpha, GM_ADDR sh_coeff, GM_ADDR quartets, GM_ADDR out,
        int64_t N_sh, int64_t Q) {
        this->N_sh = N_sh;
        this->Q = Q;
        this->cached = (N_sh <= MAX_SH_CACHE);

        cenGm.SetGlobalBuffer((__gm__ float*)sh_centers, N_sh * 3);
        alpGm.SetGlobalBuffer((__gm__ float*)sh_alpha, N_sh);
        coeGm.SetGlobalBuffer((__gm__ float*)sh_coeff, N_sh);
        qGm.SetGlobalBuffer((__gm__ int32_t*)quartets, Q * 4);
        outGm.SetGlobalBuffer((__gm__ float*)out, Q * 9);

        // Cache shell parameters in UB if N_sh <= 4096 (80 KB total)
        int32_t cacheSh = cached ? static_cast<int32_t>(((N_sh + 7) / 8) * 8) : 8;
        if (cacheSh < 8) cacheSh = 8;
        pipe.InitBuffer(shCenBuf, cacheSh * 3 * sizeof(float));
        pipe.InitBuffer(shAlpBuf, cacheSh * sizeof(float));
        pipe.InitBuffer(shCoeBuf, cacheSh * sizeof(float));

        pipe.InitBuffer(qIdxBuf, TILE * 4 * sizeof(int32_t));   // 4 KB
        // 36 working vectors of length TILE (36 KB)
        pipe.InitBuffer(vecPoolBuf, 36 * TILE * sizeof(float));
        pipe.InitBuffer(outTileBuf, TILE * 9 * sizeof(float));  // 9 KB
        pipe.InitBuffer(scalarTmpBuf, 8 * sizeof(float));       // 32 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t perCore = (Q + coreNum - 1) / coreNum;
        int64_t qStart = coreIdx * perCore;
        int64_t qEnd = qStart + perCore;
        if (qEnd > Q) qEnd = Q;
        if (qStart >= qEnd) return;

        DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};

        LocalTensor<float> shCen = shCenBuf.Get<float>();
        LocalTensor<float> shAlp = shAlpBuf.Get<float>();
        LocalTensor<float> shCoe = shCoeBuf.Get<float>();
        if (cached && N_sh > 0) {
            DataCopyPad(shCen, cenGm, {1, static_cast<uint32_t>(N_sh * 3 * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(shAlp, alpGm, {1, static_cast<uint32_t>(N_sh * sizeof(float)), 0, 0, 0}, padF);
            DataCopyPad(shCoe, coeGm, {1, static_cast<uint32_t>(N_sh * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
        }

        LocalTensor<int32_t> qIdx = qIdxBuf.Get<int32_t>();
        LocalTensor<float> pool = vecPoolBuf.Get<float>();
        LocalTensor<float> outTile = outTileBuf.Get<float>();
        LocalTensor<float> sTmp = scalarTmpBuf.Get<float>();

        // Named views into 36-vector pool
        LocalTensor<float> ax = pool[0 * TILE],  ay = pool[1 * TILE],  az = pool[2 * TILE];
        LocalTensor<float> bx = pool[3 * TILE],  by = pool[4 * TILE],  bz = pool[5 * TILE];
        LocalTensor<float> cx = pool[6 * TILE],  cy = pool[7 * TILE],  cz = pool[8 * TILE];
        LocalTensor<float> dx = pool[9 * TILE],  dy = pool[10 * TILE], dz = pool[11 * TILE];
        LocalTensor<float> al = pool[12 * TILE], be = pool[13 * TILE], ga = pool[14 * TILE], de = pool[15 * TILE];
        LocalTensor<float> cprod = pool[16 * TILE];
        LocalTensor<float> px = pool[17 * TILE], py = pool[18 * TILE], pz = pool[19 * TILE];
        LocalTensor<float> qx = pool[20 * TILE], qy = pool[21 * TILE], qz = pool[22 * TILE];
        LocalTensor<float> p  = pool[23 * TILE], inv_p = pool[24 * TILE];
        LocalTensor<float> q  = pool[25 * TILE], inv_q = pool[26 * TILE];
        LocalTensor<float> pq_sum = pool[27 * TILE], inv_pq = pool[28 * TILE];
        LocalTensor<float> f0 = pool[29 * TILE], f1 = pool[30 * TILE], f2 = pool[31 * TILE];
        LocalTensor<float> t1 = pool[32 * TILE], t2 = pool[33 * TILE], t3 = pool[34 * TILE], ones = pool[35 * TILE];

        Duplicate(ones, 1.0f, TILE);
        PipeBarrier<PIPE_V>();

        const float gl_x2[6] = {
            0.00114009162798957f, 0.02869476995464123f, 0.14492518595015338f,
            0.38354437203335034f, 0.68990415642090575f, 0.93360960583114161f
        };
        const float gl_w[6] = {
            0.08566224618958518f, 0.18038078652406936f, 0.23395696728634555f,
            0.23395696728634555f, 0.18038078652406936f, 0.08566224618958518f
        };

        for (int64_t q0 = qStart; q0 < qEnd; q0 += TILE) {
            int32_t cnt = static_cast<int32_t>(qEnd - q0);
            if (cnt > TILE) cnt = TILE;
            int32_t cntA = ((cnt + 7) / 8) * 8;

            DataCopyPad(qIdx, qGm[q0 * 4], {1, static_cast<uint32_t>(cnt * 4 * sizeof(int32_t)), 0, 0, 0}, padI);
            PipeBarrier<PIPE_ALL>();

            // Gather shell properties into contiguous TILE-wide SoA UB vectors
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t si = qIdx.GetValue(i * 4 + 0);
                int32_t sj = qIdx.GetValue(i * 4 + 1);
                int32_t sk = qIdx.GetValue(i * 4 + 2);
                int32_t sl = qIdx.GetValue(i * 4 + 3);
                if (cached) {
                    ax.SetValue(i, shCen.GetValue(si * 3 + 0)); ay.SetValue(i, shCen.GetValue(si * 3 + 1)); az.SetValue(i, shCen.GetValue(si * 3 + 2));
                    bx.SetValue(i, shCen.GetValue(sj * 3 + 0)); by.SetValue(i, shCen.GetValue(sj * 3 + 1)); bz.SetValue(i, shCen.GetValue(sj * 3 + 2));
                    cx.SetValue(i, shCen.GetValue(sk * 3 + 0)); cy.SetValue(i, shCen.GetValue(sk * 3 + 1)); cz.SetValue(i, shCen.GetValue(sk * 3 + 2));
                    dx.SetValue(i, shCen.GetValue(sl * 3 + 0)); dy.SetValue(i, shCen.GetValue(sl * 3 + 1)); dz.SetValue(i, shCen.GetValue(sl * 3 + 2));
                    al.SetValue(i, shAlp.GetValue(si)); be.SetValue(i, shAlp.GetValue(sj));
                    ga.SetValue(i, shAlp.GetValue(sk)); de.SetValue(i, shAlp.GetValue(sl));
                    cprod.SetValue(i, shCoe.GetValue(si) * shCoe.GetValue(sj) * shCoe.GetValue(sk) * shCoe.GetValue(sl) * TWO_PI_5_2);
                } else {
                    float vals[4][5];
                    int32_t sids[4] = {si, sj, sk, sl};
                    for (int s = 0; s < 4; ++s) {
                        DataCopyPad(sTmp, cenGm[static_cast<int64_t>(sids[s]) * 3], {1, 12, 0, 0, 0}, padF);
                        PipeBarrier<PIPE_ALL>();
                        vals[s][0] = sTmp.GetValue(0); vals[s][1] = sTmp.GetValue(1); vals[s][2] = sTmp.GetValue(2);
                        DataCopyPad(sTmp, alpGm[sids[s]], {1, 4, 0, 0, 0}, padF);
                        PipeBarrier<PIPE_ALL>();
                        vals[s][3] = sTmp.GetValue(0);
                        DataCopyPad(sTmp, coeGm[sids[s]], {1, 4, 0, 0, 0}, padF);
                        PipeBarrier<PIPE_ALL>();
                        vals[s][4] = sTmp.GetValue(0);
                    }
                    ax.SetValue(i, vals[0][0]); ay.SetValue(i, vals[0][1]); az.SetValue(i, vals[0][2]); al.SetValue(i, vals[0][3]);
                    bx.SetValue(i, vals[1][0]); by.SetValue(i, vals[1][1]); bz.SetValue(i, vals[1][2]); be.SetValue(i, vals[1][3]);
                    cx.SetValue(i, vals[2][0]); cy.SetValue(i, vals[2][1]); cz.SetValue(i, vals[2][2]); ga.SetValue(i, vals[2][3]);
                    dx.SetValue(i, vals[3][0]); dy.SetValue(i, vals[3][1]); dz.SetValue(i, vals[3][2]); de.SetValue(i, vals[3][3]);
                    cprod.SetValue(i, vals[0][4] * vals[1][4] * vals[2][4] * vals[3][4] * TWO_PI_5_2);
                }
            }
            for (int32_t i = cnt; i < cntA; ++i) {
                al.SetValue(i, 1.0f); be.SetValue(i, 1.0f); ga.SetValue(i, 1.0f); de.SetValue(i, 1.0f);
                ax.SetValue(i, 0.0f); ay.SetValue(i, 0.0f); az.SetValue(i, 0.0f);
                bx.SetValue(i, 0.0f); by.SetValue(i, 0.0f); bz.SetValue(i, 0.0f);
                cx.SetValue(i, 0.0f); cy.SetValue(i, 0.0f); cz.SetValue(i, 0.0f);
                dx.SetValue(i, 0.0f); dy.SetValue(i, 0.0f); dz.SetValue(i, 0.0f);
                cprod.SetValue(i, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();

            // Bra pair (i, j)
            Add(p, al, be, cntA);
            Add(q, ga, de, cntA);
            PipeBarrier<PIPE_V>();
            Div(inv_p, ones, p, cntA);
            Div(inv_q, ones, q, cntA);
            PipeBarrier<PIPE_V>();

            // P = (al*A + be*B)*inv_p
            Mul(t1, al, ax, cntA); Mul(t2, be, bx, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(px, t1, inv_p, cntA);
            Mul(t1, al, ay, cntA); Mul(t2, be, by, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(py, t1, inv_p, cntA);
            Mul(t1, al, az, cntA); Mul(t2, be, bz, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(pz, t1, inv_p, cntA);
            // Q = (ga*C + de*D)*inv_q
            Mul(t1, ga, cx, cntA); Mul(t2, de, dx, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(qx, t1, inv_q, cntA);
            Mul(t1, ga, cy, cntA); Mul(t2, de, dy, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(qy, t1, inv_q, cntA);
            Mul(t1, ga, cz, cntA); Mul(t2, de, dz, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Mul(qz, t1, inv_q, cntA);
            PipeBarrier<PIPE_V>();

            // rab2 = |A-B|^2, rcd2 = |C-D|^2; store -(mu_ab*rab2 + mu_cd*rcd2) in f2 temporarily
            Sub(t1, ax, bx, cntA); Sub(t2, ay, by, cntA); Sub(t3, az, bz, cntA); PipeBarrier<PIPE_V>();
            Mul(t1, t1, t1, cntA); Mul(t2, t2, t2, cntA); Mul(t3, t3, t3, cntA); PipeBarrier<PIPE_V>();
            Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>(); // t1 = rab2
            Mul(t2, al, be, cntA); PipeBarrier<PIPE_V>(); Mul(t2, t2, inv_p, cntA); PipeBarrier<PIPE_V>(); // t2 = mu_ab
            Mul(f2, t1, t2, cntA); PipeBarrier<PIPE_V>(); // f2 = mu_ab * rab2

            Sub(t1, cx, dx, cntA); Sub(t2, cy, dy, cntA); Sub(t3, cz, dz, cntA); PipeBarrier<PIPE_V>();
            Mul(t1, t1, t1, cntA); Mul(t2, t2, t2, cntA); Mul(t3, t3, t3, cntA); PipeBarrier<PIPE_V>();
            Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>(); // t1 = rcd2
            Mul(t2, ga, de, cntA); PipeBarrier<PIPE_V>(); Mul(t2, t2, inv_q, cntA); PipeBarrier<PIPE_V>(); // t2 = mu_cd
            Mul(t1, t1, t2, cntA); PipeBarrier<PIPE_V>();
            Add(f2, f2, t1, cntA); PipeBarrier<PIPE_V>();
            Muls(f2, f2, -1.0f, cntA); PipeBarrier<PIPE_V>();
            Exp(f2, f2, cntA); PipeBarrier<PIPE_V>(); // f2 = K_ab * K_cd

            // Now PA = P - A (overwrite ax, ay, az), QC = Q - C (overwrite cx, cy, cz)
            Sub(ax, px, ax, cntA); Sub(ay, py, ay, cntA); Sub(az, pz, az, cntA);
            Sub(cx, qx, cx, cntA); Sub(cy, qy, cy, cntA); Sub(cz, qz, cz, cntA);
            // PQ = P - Q (overwrite px, py, pz)
            Sub(px, px, qx, cntA); Sub(py, py, qy, cntA); Sub(pz, pz, qz, cntA);
            Add(pq_sum, p, q, cntA);
            PipeBarrier<PIPE_V>();
            Div(inv_pq, ones, pq_sum, cntA);
            PipeBarrier<PIPE_V>();

            // WP = (-q * inv_pq) * PQ (store in bx, by, bz), WQ = (p * inv_pq) * PQ (store in dx, dy, dz)
            Mul(t1, q, inv_pq, cntA); PipeBarrier<PIPE_V>(); Muls(t1, t1, -1.0f, cntA); PipeBarrier<PIPE_V>();
            Mul(bx, t1, px, cntA); Mul(by, t1, py, cntA); Mul(bz, t1, pz, cntA);
            Mul(t2, p, inv_pq, cntA); PipeBarrier<PIPE_V>();
            Mul(dx, t2, px, cntA); Mul(dy, t2, py, cntA); Mul(dz, t2, pz, cntA);
            PipeBarrier<PIPE_V>();

            // T = rho * |PQ|^2 (store in al!)
            Mul(t1, px, px, cntA); Mul(t2, py, py, cntA); Mul(t3, pz, pz, cntA); PipeBarrier<PIPE_V>();
            Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>(); // rpq2
            Mul(t2, p, q, cntA); PipeBarrier<PIPE_V>(); Mul(t2, t2, inv_pq, cntA); PipeBarrier<PIPE_V>(); // rho
            Mul(al, t1, t2, cntA); // al = T

            // pref = cprod * inv_p * inv_q * rsqrt(pq_sum) * K_ab_cd (store in be!)
            Rsqrt(t1, pq_sum, cntA); PipeBarrier<PIPE_V>();
            // 1 Newton-Raphson refinement for <1e-6 precision
            Mul(t2, t1, t1, cntA); PipeBarrier<PIPE_V>();
            Mul(t2, t2, pq_sum, cntA); PipeBarrier<PIPE_V>();
            Muls(t2, t2, -0.5f, cntA); PipeBarrier<PIPE_V>();
            Adds(t2, t2, 1.5f, cntA); PipeBarrier<PIPE_V>();
            Mul(t1, t1, t2, cntA); PipeBarrier<PIPE_V>();

            Mul(be, cprod, inv_p, cntA); PipeBarrier<PIPE_V>();
            Mul(be, be, inv_q, cntA); PipeBarrier<PIPE_V>();
            Mul(be, be, t1, cntA); PipeBarrier<PIPE_V>();
            Mul(be, be, f2, cntA); PipeBarrier<PIPE_V>();

            // 6-point Gauss-Legendre Boys quadrature for F0, F1, F2
            Duplicate(f0, 0.0f, cntA);
            Duplicate(f1, 0.0f, cntA);
            Duplicate(f2, 0.0f, cntA);
            PipeBarrier<PIPE_V>();
            for (int32_t g = 0; g < 6; ++g) {
                float x2 = gl_x2[g];
                float w0 = gl_w[g];
                float w1 = w0 * x2;
                float w2 = w1 * x2;
                Muls(t1, al, -x2, cntA);
                PipeBarrier<PIPE_V>();
                Exp(t2, t1, cntA);
                PipeBarrier<PIPE_V>();
                Axpy(f0, t2, w0, cntA);
                Axpy(f1, t2, w1, cntA);
                Axpy(f2, t2, w2, cntA);
                PipeBarrier<PIPE_V>();
            }
            Mul(f0, f0, be, cntA);
            Mul(f1, f1, be, cntA);
            Mul(f2, f2, be, cntA);
            PipeBarrier<PIPE_V>();

            // half_inv_pq = 0.5 * inv_pq * f1 (store in ga!)
            Mul(ga, inv_pq, f1, cntA); PipeBarrier<PIPE_V>();
            Muls(ga, ga, 0.5f, cntA); PipeBarrier<PIPE_V>();

            // Compute psss0[a] = PA[a]*f0 + WP[a]*f1 and psss1[a] = PA[a]*f1 + WP[a]*f2
            // Store psss0 in (px, py, pz) and psss1 in (qx, qy, qz)
            Mul(t1, ax, f0, cntA); Mul(t2, bx, f1, cntA); PipeBarrier<PIPE_V>(); Add(px, t1, t2, cntA);
            Mul(t1, ay, f0, cntA); Mul(t2, by, f1, cntA); PipeBarrier<PIPE_V>(); Add(py, t1, t2, cntA);
            Mul(t1, az, f0, cntA); Mul(t2, bz, f1, cntA); PipeBarrier<PIPE_V>(); Add(pz, t1, t2, cntA);
            Mul(t1, ax, f1, cntA); Mul(t2, bx, f2, cntA); PipeBarrier<PIPE_V>(); Add(qx, t1, t2, cntA);
            Mul(t1, ay, f1, cntA); Mul(t2, by, f2, cntA); PipeBarrier<PIPE_V>(); Add(qy, t1, t2, cntA);
            Mul(t1, az, f1, cntA); Mul(t2, bz, f2, cntA); PipeBarrier<PIPE_V>(); Add(qz, t1, t2, cntA);
            PipeBarrier<PIPE_V>();

            // Compute all 9 (p_a s | p_c s) components into pool[0..8] (reuse ax..dz!)
            // Wait: cx, cy, cz = QC and dx, dy, dz = WQ are still needed! So store outputs into
            // (ax, ay, az, bx, by, bz, al, be, de) = 9 free vectors!
            // a=0 (px, qx):
            Mul(t1, px, cx, cntA); Mul(t2, qx, dx, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(ax, t1, ga, cntA);
            Mul(t1, px, cy, cntA); Mul(t2, qx, dy, cntA); PipeBarrier<PIPE_V>(); Add(ay, t1, t2, cntA);
            Mul(t1, px, cz, cntA); Mul(t2, qx, dz, cntA); PipeBarrier<PIPE_V>(); Add(az, t1, t2, cntA);
            // a=1 (py, qy):
            Mul(t1, py, cx, cntA); Mul(t2, qy, dx, cntA); PipeBarrier<PIPE_V>(); Add(bx, t1, t2, cntA);
            Mul(t1, py, cy, cntA); Mul(t2, qy, dy, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(by, t1, ga, cntA);
            Mul(t1, py, cz, cntA); Mul(t2, qy, dz, cntA); PipeBarrier<PIPE_V>(); Add(bz, t1, t2, cntA);
            // a=2 (pz, qz):
            Mul(t1, pz, cx, cntA); Mul(t2, qz, dx, cntA); PipeBarrier<PIPE_V>(); Add(al, t1, t2, cntA);
            Mul(t1, pz, cy, cntA); Mul(t2, qz, dy, cntA); PipeBarrier<PIPE_V>(); Add(be, t1, t2, cntA);
            Mul(t1, pz, cz, cntA); Mul(t2, qz, dz, cntA); PipeBarrier<PIPE_V>(); Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>(); Add(de, t1, ga, cntA);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                int32_t b = i * 9;
                outTile.SetValue(b + 0, ax.GetValue(i));
                outTile.SetValue(b + 1, ay.GetValue(i));
                outTile.SetValue(b + 2, az.GetValue(i));
                outTile.SetValue(b + 3, bx.GetValue(i));
                outTile.SetValue(b + 4, by.GetValue(i));
                outTile.SetValue(b + 5, bz.GetValue(i));
                outTile.SetValue(b + 6, al.GetValue(i));
                outTile.SetValue(b + 7, be.GetValue(i));
                outTile.SetValue(b + 8, de.GetValue(i));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[q0 * 9], outTile, {1, static_cast<uint32_t>(cnt * 9 * sizeof(float)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> shCenBuf, shAlpBuf, shCoeBuf;
    TBuf<QuePosition::VECCALC> qIdxBuf, vecPoolBuf, outTileBuf, scalarTmpBuf;
    GlobalTensor<float> cenGm, alpGm, coeGm, outGm;
    GlobalTensor<int32_t> qGm;
    int64_t N_sh, Q;
    bool cached;
};

extern "C" __global__ __aicore__ void dft_eri_rys_quadrature_kernel(
    GM_ADDR sh_centers, GM_ADDR sh_alpha, GM_ADDR sh_coeff, GM_ADDR quartets, GM_ADDR out,
    int64_t N_sh, int64_t Q) {
    DftEriRysOracle op;
    op.Init(sh_centers, sh_alpha, sh_coeff, quartets, out, N_sh, Q);
    op.Process();
}

void launch_dft_eri_rys_quadrature(
    uint32_t blockDim, void* stream,
    void* sh_centers, void* sh_alpha, void* sh_coeff, void* quartets, void* out,
    int64_t N_sh, int64_t Q) {
    dft_eri_rys_quadrature_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sh_centers), reinterpret_cast<uint8_t*>(sh_alpha),
        reinterpret_cast<uint8_t*>(sh_coeff), reinterpret_cast<uint8_t*>(quartets),
        reinterpret_cast<uint8_t*>(out), N_sh, Q);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def dft_eri_rys_quadrature(
    sh_centers: torch.Tensor,
    sh_alpha: torch.Tensor,
    sh_coeff: torch.Tensor,
    quartets: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.dft_eri_rys_quadrature(sh_centers, sh_alpha, sh_coeff, quartets)
SOL_EOF

bash build.sh
python3 dev_bench.py
