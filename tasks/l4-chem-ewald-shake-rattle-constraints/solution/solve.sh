#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE = 256;
constexpr int32_t MAX_M = 6;

class ShakeConstraintsOracle {
public:
    __aicore__ inline ShakeConstraintsOracle() {}

    __aicore__ inline void Init(
        GM_ADDR pos_old, GM_ADDR pos_unconstrained, GM_ADDR inv_mass,
        GM_ADDR bond_pairs, GM_ADDR bond_len_sq, GM_ADDR pos_out,
        int64_t B, int32_t M, int32_t n_iters) {
        this->B = B;
        this->M = M;
        this->n_iters = n_iters;

        poGm.SetGlobalBuffer((__gm__ float*)pos_old, B * 12);
        puGm.SetGlobalBuffer((__gm__ float*)pos_unconstrained, B * 12);
        imGm.SetGlobalBuffer((__gm__ float*)inv_mass, B * 4);
        bpGm.SetGlobalBuffer((__gm__ int32_t*)bond_pairs, M * 2);
        d2Gm.SetGlobalBuffer((__gm__ float*)bond_len_sq, B * M);
        outGm.SetGlobalBuffer((__gm__ float*)pos_out, B * 12);

        // Total UB ~78 KB:
        pipe.InitBuffer(rawPosBuf, TILE * 12 * sizeof(float));          // 12 KB (reused for po, pu, out)
        pipe.InitBuffer(rawSmallBuf, TILE * MAX_M * sizeof(float));     // 6 KB  (reused for im, d2)
        pipe.InitBuffer(bpBuf, 16 * sizeof(int32_t));                   // 64 B
        pipe.InitBuffer(gOff12Buf, TILE * sizeof(uint32_t));            // 1 KB
        pipe.InitBuffer(gOff4Buf, TILE * sizeof(uint32_t));             // 1 KB
        pipe.InitBuffer(gOffMBuf, TILE * sizeof(uint32_t));             // 1 KB
        // SoA UB vectors:
        // rx[4], ry[4], rz[4] (12), im[4] (4), rox[6], roy[6], roz[6] (18), d2[6] (6), inv2im[6] (6), temps (8) = 54 KB
        pipe.InitBuffer(vecPoolBuf, 54 * TILE * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t perCore = (B + coreNum - 1) / coreNum;
        int64_t bStart = coreIdx * perCore;
        int64_t bEnd = bStart + perCore;
        if (bEnd > B) bEnd = B;
        if (bStart >= bEnd) return;

        DataCopyPadExtParams<float> padF{false, 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};

        // Load bond_pairs into stack arrays via DataCopyPad
        LocalTensor<int32_t> bpU = bpBuf.Get<int32_t>();
        DataCopyPad(bpU, bpGm, {1, static_cast<uint32_t>(M * 2 * sizeof(int32_t)), 0, 0, 0}, padI);
        PipeBarrier<PIPE_ALL>();
        int32_t ba[MAX_M], bb[MAX_M];
        for (int32_t k = 0; k < M; ++k) {
            ba[k] = bpU.GetValue(k * 2 + 0);
            bb[k] = bpU.GetValue(k * 2 + 1);
        }

        // Precompute hardware Gather byte-offset tables for instant AoS->SoA deinterleaving
        LocalTensor<uint32_t> gOff12 = gOff12Buf.Get<uint32_t>();
        LocalTensor<uint32_t> gOff4  = gOff4Buf.Get<uint32_t>();
        LocalTensor<uint32_t> gOffM  = gOffMBuf.Get<uint32_t>();
        for (int32_t i = 0; i < TILE; ++i) {
            gOff12.SetValue(i, static_cast<uint32_t>(i * 12 * sizeof(float)));
            gOff4.SetValue(i,  static_cast<uint32_t>(i * 4 * sizeof(float)));
            gOffM.SetValue(i,  static_cast<uint32_t>(i * M * sizeof(float)));
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<float> rawPos = rawPosBuf.Get<float>();
        LocalTensor<float> rawSmall = rawSmallBuf.Get<float>();
        LocalTensor<float> pool = vecPoolBuf.Get<float>();

        // Pool layout (54 vectors of TILE=256 floats):
        // 0..11:  r[atom*3 + dim] (rx0,ry0,rz0, rx1,ry1,rz1, ...)
        // 12..15: im[0..3]
        // 16..33: ro[k*3 + dim] (rox, roy, roz for k=0..5)
        // 34..39: d2[0..5]
        // 40..45: inv2im[0..5]
        // 46..53: temporaries dx, dy, dz, t1, t2, t3, lam, s1
        LocalTensor<float> dx  = pool[46 * TILE];
        LocalTensor<float> dy  = pool[47 * TILE];
        LocalTensor<float> dz  = pool[48 * TILE];
        LocalTensor<float> t1  = pool[49 * TILE];
        LocalTensor<float> t2  = pool[50 * TILE];
        LocalTensor<float> t3  = pool[51 * TILE];
        LocalTensor<float> lam = pool[52 * TILE];
        LocalTensor<float> s1  = pool[53 * TILE];

        for (int64_t b0 = bStart; b0 < bEnd; b0 += TILE) {
            int32_t cnt = static_cast<int32_t>(bEnd - b0);
            if (cnt > TILE) cnt = TILE;
            int32_t cntA = ((cnt + 7) / 8) * 8;

            // 1. Load pos_old -> deinterleave into pool[0..11] temporarily to compute ro[k] = po[a] - po[b]
            DataCopyPad(rawPos, poGm[b0 * 12], {1, static_cast<uint32_t>(cnt * 12 * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
            for (int32_t f = 0; f < 12; ++f) {
                Gather(pool[f * TILE], rawPos, gOff12, static_cast<uint32_t>(f * sizeof(float)), cntA);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < M; ++k) {
                int32_t a1 = ba[k], a2 = bb[k];
                Sub(pool[(16 + k * 3 + 0) * TILE], pool[(a1 * 3 + 0) * TILE], pool[(a2 * 3 + 0) * TILE], cntA);
                Sub(pool[(16 + k * 3 + 1) * TILE], pool[(a1 * 3 + 1) * TILE], pool[(a2 * 3 + 1) * TILE], cntA);
                Sub(pool[(16 + k * 3 + 2) * TILE], pool[(a1 * 3 + 2) * TILE], pool[(a2 * 3 + 2) * TILE], cntA);
            }
            PipeBarrier<PIPE_ALL>();

            // 2. Load pos_unconstrained -> deinterleave into pool[0..11] (live working positions r!)
            DataCopyPad(rawPos, puGm[b0 * 12], {1, static_cast<uint32_t>(cnt * 12 * sizeof(float)), 0, 0, 0}, padF);
            // 3. Load inv_mass -> deinterleave into pool[12..15]
            DataCopyPad(rawSmall, imGm[b0 * 4], {1, static_cast<uint32_t>(cnt * 4 * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
            for (int32_t f = 0; f < 12; ++f) {
                Gather(pool[f * TILE], rawPos, gOff12, static_cast<uint32_t>(f * sizeof(float)), cntA);
            }
            for (int32_t a = 0; a < 4; ++a) {
                Gather(pool[(12 + a) * TILE], rawSmall, gOff4, static_cast<uint32_t>(a * sizeof(float)), cntA);
            }
            PipeBarrier<PIPE_ALL>();

            // Precompute inv2im[k] = 2 * (im[a1] + im[a2])
            for (int32_t k = 0; k < M; ++k) {
                Add(t1, pool[(12 + ba[k]) * TILE], pool[(12 + bb[k]) * TILE], cntA);
                PipeBarrier<PIPE_V>();
                Muls(pool[(40 + k) * TILE], t1, 2.0f, cntA);
                PipeBarrier<PIPE_V>();
            }
            // Guard padding elements [cnt..cntA-1] with safe positive inv2im so Div never divides by 0
            if (cnt < cntA) {
                PipeBarrier<PIPE_ALL>();
                for (int32_t k = 0; k < M; ++k) {
                    LocalTensor<float> iv = pool[(40 + k) * TILE];
                    for (int32_t i = cnt; i < cntA; ++i) iv.SetValue(i, 1.0f);
                }
                PipeBarrier<PIPE_ALL>();
            }

            // 4. Load bond_len_sq -> deinterleave into pool[34..34+M-1]
            DataCopyPad(rawSmall, d2Gm[b0 * M], {1, static_cast<uint32_t>(cnt * M * sizeof(float)), 0, 0, 0}, padF);
            PipeBarrier<PIPE_ALL>();
            for (int32_t k = 0; k < M; ++k) {
                Gather(pool[(34 + k) * TILE], rawSmall, gOffM, static_cast<uint32_t>(k * sizeof(float)), cntA);
            }
            PipeBarrier<PIPE_V>();

            // 5. Run ALL n_iters SHAKE Gauss-Seidel relaxation sweeps 100% UB-resident & 256-wide SIMD!
            for (int32_t it = 0; it < n_iters; ++it) {
                for (int32_t k = 0; k < M; ++k) {
                    int32_t a1 = ba[k], a2 = bb[k];
                    LocalTensor<float> rx1 = pool[(a1 * 3 + 0) * TILE];
                    LocalTensor<float> ry1 = pool[(a1 * 3 + 1) * TILE];
                    LocalTensor<float> rz1 = pool[(a1 * 3 + 2) * TILE];
                    LocalTensor<float> rx2 = pool[(a2 * 3 + 0) * TILE];
                    LocalTensor<float> ry2 = pool[(a2 * 3 + 1) * TILE];
                    LocalTensor<float> rz2 = pool[(a2 * 3 + 2) * TILE];
                    LocalTensor<float> rox = pool[(16 + k * 3 + 0) * TILE];
                    LocalTensor<float> roy = pool[(16 + k * 3 + 1) * TILE];
                    LocalTensor<float> roz = pool[(16 + k * 3 + 2) * TILE];

                    Sub(dx, rx1, rx2, cntA);
                    Sub(dy, ry1, ry2, cntA);
                    Sub(dz, rz1, rz2, cntA);
                    PipeBarrier<PIPE_V>();

                    // diff = d2[k] - (dx^2 + dy^2 + dz^2) -> store in t1
                    Mul(t1, dx, dx, cntA);
                    Mul(t2, dy, dy, cntA);
                    Mul(t3, dz, dz, cntA);
                    PipeBarrier<PIPE_V>();
                    Add(t1, t1, t2, cntA); PipeBarrier<PIPE_V>();
                    Add(t1, t1, t3, cntA); PipeBarrier<PIPE_V>();
                    Sub(t1, pool[(34 + k) * TILE], t1, cntA);

                    // dot = max(dx*rox + dy*roy + dz*roz, 1e-6f) -> store in t2
                    Mul(t2, dx, rox, cntA);
                    Mul(t3, dy, roy, cntA);
                    Mul(s1, dz, roz, cntA);
                    PipeBarrier<PIPE_V>();
                    Add(t2, t2, t3, cntA); PipeBarrier<PIPE_V>();
                    Add(t2, t2, s1, cntA); PipeBarrier<PIPE_V>();
                    Maxs(t2, t2, 1e-6f, cntA); PipeBarrier<PIPE_V>();

                    // lam = diff / (inv2im[k] * dot)
                    Mul(t2, t2, pool[(40 + k) * TILE], cntA); PipeBarrier<PIPE_V>();
                    Div(lam, t1, t2, cntA); PipeBarrier<PIPE_V>();

                    // Update atom a1 += (lam * im[a1]) * ro
                    Mul(s1, lam, pool[(12 + a1) * TILE], cntA); PipeBarrier<PIPE_V>();
                    Mul(t1, s1, rox, cntA); Mul(t2, s1, roy, cntA); Mul(t3, s1, roz, cntA); PipeBarrier<PIPE_V>();
                    Add(rx1, rx1, t1, cntA); Add(ry1, ry1, t2, cntA); Add(rz1, rz1, t3, cntA);

                    // Update atom a2 -= (lam * im[a2]) * ro
                    Mul(s1, lam, pool[(12 + a2) * TILE], cntA); PipeBarrier<PIPE_V>();
                    Mul(t1, s1, rox, cntA); Mul(t2, s1, roy, cntA); Mul(t3, s1, roz, cntA); PipeBarrier<PIPE_V>();
                    Sub(rx2, rx2, t1, cntA); Sub(ry2, ry2, t2, cntA); Sub(rz2, rz2, t3, cntA);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 6. Interleave pool[0..11] -> rawPos[cnt, 12] and DataCopyPad to GM
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t base = i * 12;
                for (int32_t f = 0; f < 12; ++f) {
                    rawPos.SetValue(base + f, pool.GetValue(f * TILE + i));
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[b0 * 12], rawPos, {1, static_cast<uint32_t>(cnt * 12 * sizeof(float)), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> rawPosBuf, rawSmallBuf, bpBuf;
    TBuf<QuePosition::VECCALC> gOff12Buf, gOff4Buf, gOffMBuf, vecPoolBuf;
    GlobalTensor<float> poGm, puGm, imGm, d2Gm, outGm;
    GlobalTensor<int32_t> bpGm;
    int64_t B;
    int32_t M, n_iters;
};

extern "C" __global__ __aicore__ void shake_bond_constraints_kernel(
    GM_ADDR pos_old, GM_ADDR pos_unconstrained, GM_ADDR inv_mass,
    GM_ADDR bond_pairs, GM_ADDR bond_len_sq, GM_ADDR pos_out,
    int64_t B, int32_t M, int32_t n_iters) {
    ShakeConstraintsOracle op;
    op.Init(pos_old, pos_unconstrained, inv_mass, bond_pairs, bond_len_sq, pos_out, B, M, n_iters);
    op.Process();
}

void launch_shake_bond_constraints(
    uint32_t blockDim, void* stream,
    void* pos_old, void* pos_unconstrained, void* inv_mass,
    void* bond_pairs, void* bond_len_sq, void* pos_out,
    int64_t B, int32_t M, int32_t n_iters) {
    shake_bond_constraints_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos_old), reinterpret_cast<uint8_t*>(pos_unconstrained),
        reinterpret_cast<uint8_t*>(inv_mass), reinterpret_cast<uint8_t*>(bond_pairs),
        reinterpret_cast<uint8_t*>(bond_len_sq), reinterpret_cast<uint8_t*>(pos_out),
        B, M, n_iters);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def shake_bond_constraints(
    pos_old: torch.Tensor,
    pos_unconstrained: torch.Tensor,
    inv_mass: torch.Tensor,
    bond_pairs: torch.Tensor,
    bond_len_sq: torch.Tensor,
    n_iters: int,
) -> torch.Tensor:
    return c2a_ext.shake_bond_constraints(
        pos_old, pos_unconstrained, inv_mass, bond_pairs, bond_len_sq, n_iters
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
