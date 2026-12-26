#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TR_BLK = 64;
constexpr int32_t TILE_P = 256;

class TransposeShocksOp {
public:
    __aicore__ inline void Init(GM_ADDR z1, GM_ADDR z2, GM_ADDR z1_t, GM_ADDR z2_t, int32_t P_, int32_t S_) {
        P = P_; S = S_;
        uint64_t tot = static_cast<uint64_t>(P) * S;
        z1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1), tot);
        z2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2), tot);
        z1tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1_t), tot);
        z2tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2_t), tot);
        pipe.InitBuffer(inBuf, TR_BLK * TR_BLK * sizeof(float));
        pipe.InitBuffer(outBuf, TR_BLK * TR_BLK * sizeof(float));
        pipe.InitBuffer(offBuf, TR_BLK * TR_BLK * sizeof(uint32_t));
    }

    __aicore__ inline void TransposeOne(GlobalTensor<float>& srcGm, GlobalTensor<float>& dstGm,
                                        LocalTensor<float>& inUb, LocalTensor<float>& outUb,
                                        LocalTensor<uint32_t>& offUb,
                                        int32_t p0, int32_t s0, int32_t curP, int32_t curS) {
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
        DataCopyExtParams cpIn{1, static_cast<uint32_t>(curS * sizeof(float)), 0, 0, 0};
        for (int32_t p = 0; p < curP; ++p) {
            DataCopyPad(inUb[p * TR_BLK], srcGm[static_cast<uint64_t>(p0 + p) * S + s0], cpIn, padZ);
        }
        PipeBarrier<PIPE_ALL>();
        Gather(outUb, inUb, offUb, 0, TR_BLK * TR_BLK);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cpOut{1, static_cast<uint32_t>(curP * sizeof(float)), 0, 0, 0};
        for (int32_t s = 0; s < curS; ++s) {
            DataCopyPad(dstGm[static_cast<uint64_t>(s0 + s) * P + p0], outUb[s * TR_BLK], cpOut);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t pTiles = (P + TR_BLK - 1) / TR_BLK;
        int32_t sTiles = (S + TR_BLK - 1) / TR_BLK;
        int32_t total = pTiles * sTiles;

        LocalTensor<float> inUb = inBuf.Get<float>();
        LocalTensor<float> outUb = outBuf.Get<float>();
        LocalTensor<uint32_t> offUb = offBuf.Get<uint32_t>();
        for (int32_t s = 0; s < TR_BLK; ++s) {
            for (int32_t p = 0; p < TR_BLK; ++p) {
                offUb.SetValue(s * TR_BLK + p, static_cast<uint32_t>((p * TR_BLK + s) * 4));
            }
        }
        PipeBarrier<PIPE_ALL>();

        for (int32_t tk = coreIdx; tk < total; tk += coreNum) {
            int32_t pt = tk / sTiles;
            int32_t st = tk % sTiles;
            int32_t p0 = pt * TR_BLK;
            int32_t s0 = st * TR_BLK;
            int32_t curP = P - p0; if (curP > TR_BLK) curP = TR_BLK;
            int32_t curS = S - s0; if (curS > TR_BLK) curS = TR_BLK;
            TransposeOne(z1Gm, z1tGm, inUb, outUb, offUb, p0, s0, curP, curS);
            TransposeOne(z2Gm, z2tGm, inUb, outUb, offUb, p0, s0, curP, curS);
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> z1Gm, z2Gm, z1tGm, z2tGm;
    TBuf<TPosition::VECCALC> inBuf, outBuf, offBuf;
    int32_t P, S;
};

class HestonMcOp {
public:
    __aicore__ inline void Init(
        GM_ADDR spot, GM_ADDR strike, GM_ADDR barrier, GM_ADDR v0,
        GM_ADDR kappa, GM_ADDR theta, GM_ADDR xi, GM_ADDR rho, GM_ADDR r, GM_ADDR T,
        GM_ADDR z1_t, GM_ADDR z2_t, GM_ADDR partial_pad,
        int32_t B_, int32_t P_, int32_t S_, int32_t nChunks_) {
        B = B_; P = P_; S = S_; nChunks = nChunks_;
        spotGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(spot), B);
        strikeGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(strike), B);
        barGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(barrier), B);
        v0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v0), B);
        kapGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(kappa), B);
        thGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(theta), B);
        xiGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xi), B);
        rhoGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rho), B);
        rGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r), B);
        tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(T), B);
        z1tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z1_t), static_cast<uint64_t>(S) * P);
        z2tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z2_t), static_cast<uint64_t>(S) * P);
        partGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_pad), static_cast<uint64_t>(B) * nChunks * 8);

        pipe.InitBuffer(paramBuf, 16 * sizeof(float));
        pipe.InitBuffer(mathBuf, 16 * sizeof(float));
        pipe.InitBuffer(g1Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(g2Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(dw1Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(dw2Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(vpBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(lpBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(mpBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(vnBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(lnBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(mnBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(vposBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(svBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(t0Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(t1Buf, TILE_P * sizeof(float));
        pipe.InitBuffer(zerosBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_P * sizeof(float));
        pipe.InitBuffer(sumBuf, 16 * sizeof(float));
        pipe.InitBuffer(maskBuf, 64);
    }

    __aicore__ inline float LoadOne(GlobalTensor<float>& gm, LocalTensor<float>& tmp, int32_t idx) {
        DataCopyExtParams cp1{1, 4, 0, 0, 0};
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
        DataCopyPad(tmp, gm[idx], cp1, padZ);
        PipeBarrier<PIPE_ALL>();
        return tmp.GetValue(0);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalTasks = B * nChunks;

        LocalTensor<float> paramUb = paramBuf.Get<float>();
        LocalTensor<float> mathUb = mathBuf.Get<float>();
        LocalTensor<float> g1 = g1Buf.Get<float>();
        LocalTensor<float> g2 = g2Buf.Get<float>();
        LocalTensor<float> dw1 = dw1Buf.Get<float>();
        LocalTensor<float> dw2 = dw2Buf.Get<float>();
        LocalTensor<float> vp = vpBuf.Get<float>();
        LocalTensor<float> lp = lpBuf.Get<float>();
        LocalTensor<float> mp = mpBuf.Get<float>();
        LocalTensor<float> vn = vnBuf.Get<float>();
        LocalTensor<float> ln = lnBuf.Get<float>();
        LocalTensor<float> mn = mnBuf.Get<float>();
        LocalTensor<float> vpos = vposBuf.Get<float>();
        LocalTensor<float> sv = svBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();
        LocalTensor<float> zeros = zerosBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> sumUb = sumBuf.Get<float>();
        LocalTensor<uint8_t> cmpMask = maskBuf.Get<uint8_t>();

        Duplicate(zeros, 0.0f, TILE_P);
        PipeBarrier<PIPE_V>();
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};

        for (int32_t tk = coreIdx; tk < totalTasks; tk += coreNum) {
            int32_t b = tk / nChunks;
            int32_t ch = tk % nChunks;
            int32_t p0 = ch * TILE_P;
            int32_t curP = P - p0;
            if (curP > TILE_P) curP = TILE_P;

            float S0 = LoadOne(spotGm, paramUb, b);
            float K = LoadOne(strikeGm, paramUb, b);
            float Bar = LoadOne(barGm, paramUb, b);
            float v0v = LoadOne(v0Gm, paramUb, b);
            float kap = LoadOne(kapGm, paramUb, b);
            float th = LoadOne(thGm, paramUb, b);
            float xiv = LoadOne(xiGm, paramUb, b);
            float rhov = LoadOne(rhoGm, paramUb, b);
            float rv = LoadOne(rGm, paramUb, b);
            float Tv = LoadOne(tGm, paramUb, b);

            float dt = Tv / static_cast<float>(S);
            float oneMrho2 = 1.0f - rhov * rhov;
            if (oneMrho2 < 0.0f) oneMrho2 = 0.0f;

            // Scalar sqrt/ln via 8-float UB vector ops (ZERO <cmath>!)
            Duplicate(mathUb, 1.0f, 8);
            PipeBarrier<PIPE_ALL>();
            mathUb.SetValue(0, dt);
            mathUb.SetValue(1, oneMrho2);
            PipeBarrier<PIPE_ALL>();
            Sqrt(mathUb, mathUb, 8);
            PipeBarrier<PIPE_ALL>();
            float sqrt_dt = mathUb.GetValue(0);
            float s1r = mathUb.GetValue(1);

            Duplicate(mathUb, 1.0f, 8);
            PipeBarrier<PIPE_ALL>();
            mathUb.SetValue(0, S0);
            mathUb.SetValue(1, Bar);
            PipeBarrier<PIPE_ALL>();
            Ln(mathUb, mathUb, 8);
            PipeBarrier<PIPE_ALL>();
            float logS0 = mathUb.GetValue(0);
            float logB = mathUb.GetValue(1);

            float rho_sd = rhov * sqrt_dt;
            float s1r_sd = s1r * sqrt_dt;
            float neg_kap_dt = -kap * dt;
            float kap_th_dt = kap * th * dt;
            float neg_half_dt = -0.5f * dt;
            float r_dt = rv * dt;

            Duplicate(vp, v0v, TILE_P);
            Duplicate(lp, logS0, TILE_P);
            Duplicate(mp, logS0, TILE_P);
            Duplicate(vn, v0v, TILE_P);
            Duplicate(ln, logS0, TILE_P);
            Duplicate(mn, logS0, TILE_P);
            PipeBarrier<PIPE_V>();

            DataCopyExtParams cpZ{1, static_cast<uint32_t>(curP * sizeof(float)), 0, 0, 0};

            for (int32_t t = 0; t < S; ++t) {
                uint64_t off = static_cast<uint64_t>(t) * P + p0;
                DataCopyPad(g1, z1tGm[off], cpZ, padZ);
                DataCopyPad(g2, z2tGm[off], cpZ, padZ);
                PipeBarrier<PIPE_ALL>();

                Muls(dw1, g1, sqrt_dt, TILE_P);
                Muls(dw2, g1, rho_sd, TILE_P);
                PipeBarrier<PIPE_V>();
                Axpy(dw2, g2, s1r_sd, TILE_P);
                PipeBarrier<PIPE_V>();

                // Positive path
                Maxs(vpos, vp, 0.0f, TILE_P);
                PipeBarrier<PIPE_V>();
                Sqrt(sv, vpos, TILE_P);
                Muls(t0, vpos, neg_kap_dt, TILE_P);
                Muls(t1, vpos, neg_half_dt, TILE_P);
                PipeBarrier<PIPE_V>();
                Adds(t0, t0, kap_th_dt, TILE_P);
                Adds(t1, t1, r_dt, TILE_P);
                PipeBarrier<PIPE_V>();
                Add(vp, vp, t0, TILE_P);
                Add(lp, lp, t1, TILE_P);
                Mul(t0, sv, dw2, TILE_P);
                Mul(t1, sv, dw1, TILE_P);
                PipeBarrier<PIPE_V>();
                Axpy(vp, t0, xiv, TILE_P);
                Add(lp, lp, t1, TILE_P);
                PipeBarrier<PIPE_V>();
                Max(mp, mp, lp, TILE_P);

                // Antithetic path (-dw1, -dw2)
                Maxs(vpos, vn, 0.0f, TILE_P);
                PipeBarrier<PIPE_V>();
                Sqrt(sv, vpos, TILE_P);
                Muls(t0, vpos, neg_kap_dt, TILE_P);
                Muls(t1, vpos, neg_half_dt, TILE_P);
                PipeBarrier<PIPE_V>();
                Adds(t0, t0, kap_th_dt, TILE_P);
                Adds(t1, t1, r_dt, TILE_P);
                PipeBarrier<PIPE_V>();
                Add(vn, vn, t0, TILE_P);
                Add(ln, ln, t1, TILE_P);
                Mul(t0, sv, dw2, TILE_P);
                Mul(t1, sv, dw1, TILE_P);
                PipeBarrier<PIPE_V>();
                Axpy(vn, t0, -xiv, TILE_P);
                Sub(ln, ln, t1, TILE_P);
                PipeBarrier<PIPE_V>();
                Max(mn, mn, ln, TILE_P);
                PipeBarrier<PIPE_V>();
            }

            // Terminal payoffs
            Exp(t0, lp, TILE_P);
            Exp(t1, ln, TILE_P);
            PipeBarrier<PIPE_V>();
            Adds(t0, t0, -K, TILE_P);
            Adds(t1, t1, -K, TILE_P);
            PipeBarrier<PIPE_V>();
            Maxs(t0, t0, 0.0f, TILE_P);
            Maxs(t1, t1, 0.0f, TILE_P);
            PipeBarrier<PIPE_V>();

            CompareScalar(cmpMask, mp, logB, CMPMODE::LT, TILE_P);
            PipeBarrier<PIPE_V>();
            Select(t0, cmpMask, t0, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE_P);
            PipeBarrier<PIPE_V>();

            CompareScalar(cmpMask, mn, logB, CMPMODE::LT, TILE_P);
            PipeBarrier<PIPE_V>();
            Select(t1, cmpMask, t1, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE_P);
            PipeBarrier<PIPE_V>();

            Add(t0, t0, t1, TILE_P);
            PipeBarrier<PIPE_ALL>();
            if (curP < TILE_P) {
                for (int32_t i = curP; i < TILE_P; ++i) t0.SetValue(i, 0.0f);
                PipeBarrier<PIPE_ALL>();
            }
            ReduceSum(sumUb, t0, work, TILE_P);
            PipeBarrier<PIPE_ALL>();
            float chunkSum = sumUb.GetValue(0);
            Duplicate(sumUb, 0.0f, 8);
            PipeBarrier<PIPE_ALL>();
            sumUb.SetValue(0, chunkSum);
            PipeBarrier<PIPE_ALL>();
            DataCopy(partGm[static_cast<uint64_t>(tk) * 8], sumUb, 8);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    GlobalTensor<float> spotGm, strikeGm, barGm, v0Gm, kapGm, thGm, xiGm, rhoGm, rGm, tGm, z1tGm, z2tGm, partGm;
    TBuf<TPosition::VECCALC> paramBuf, mathBuf, g1Buf, g2Buf, dw1Buf, dw2Buf;
    TBuf<TPosition::VECCALC> vpBuf, lpBuf, mpBuf, vnBuf, lnBuf, mnBuf;
    TBuf<TPosition::VECCALC> vposBuf, svBuf, t0Buf, t1Buf, zerosBuf, workBuf, sumBuf, maskBuf;
    int32_t B, P, S, nChunks;
};

class HestonReduceOp {
public:
    __aicore__ inline void Init(GM_ADDR partial_pad, GM_ADDR r, GM_ADDR T, GM_ADDR out,
                                int32_t B_, int32_t P_, int32_t nChunks_) {
        B = B_; P = P_; nChunks = nChunks_;
        partGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_pad), static_cast<uint64_t>(B) * nChunks * 8);
        rGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r), B);
        tGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(T), B);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), B);
        int32_t bAlign = ((B + 7) / 8) * 8;
        pipe.InitBuffer(rBuf, bAlign * sizeof(float));
        pipe.InitBuffer(tBuf, bAlign * sizeof(float));
        pipe.InitBuffer(outBuf, bAlign * sizeof(float));
        pipe.InitBuffer(chunkBuf, 64 * 8 * sizeof(float)); // up to 64 chunks * 8
    }

    __aicore__ inline void Process() {
        int32_t bAlign = ((B + 7) / 8) * 8;
        LocalTensor<float> rUb = rBuf.Get<float>();
        LocalTensor<float> tUb = tBuf.Get<float>();
        LocalTensor<float> outUb = outBuf.Get<float>();
        LocalTensor<float> chUb = chunkBuf.Get<float>();

        DataCopyExtParams cpB{1, static_cast<uint32_t>(B * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padZ{false, 0, 0, 0.0f};
        DataCopyPad(rUb, rGm, cpB, padZ);
        DataCopyPad(tUb, tGm, cpB, padZ);
        PipeBarrier<PIPE_ALL>();

        // disc = exp(-r * T)
        Mul(rUb, rUb, tUb, bAlign);
        PipeBarrier<PIPE_V>();
        Muls(rUb, rUb, -1.0f, bAlign);
        PipeBarrier<PIPE_V>();
        Exp(rUb, rUb, bAlign);
        PipeBarrier<PIPE_ALL>();

        float inv2P = 1.0f / static_cast<float>(2 * P);
        for (int32_t b = 0; b < B; ++b) {
            DataCopy(chUb, partGm[static_cast<uint64_t>(b) * nChunks * 8], nChunks * 8);
            PipeBarrier<PIPE_ALL>();
            float s = 0.0f;
            for (int32_t c = 0; c < nChunks; ++c) {
                s += chUb.GetValue(c * 8);
            }
            outUb.SetValue(b, rUb.GetValue(b) * s * inv2P);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(outGm, outUb, cpB);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    GlobalTensor<float> partGm, rGm, tGm, outGm;
    TBuf<TPosition::VECCALC> rBuf, tBuf, outBuf, chunkBuf;
    int32_t B, P, nChunks;
};

extern "C" __global__ __aicore__ void transpose_shocks_kernel(
    GM_ADDR z1, GM_ADDR z2, GM_ADDR z1_t, GM_ADDR z2_t, int32_t P_paths, int32_t N_steps) {
    TransposeShocksOp op;
    op.Init(z1, z2, z1_t, z2_t, P_paths, N_steps);
    op.Process();
}

extern "C" __global__ __aicore__ void heston_mc_antithetic_kernel(
    GM_ADDR spot, GM_ADDR strike, GM_ADDR barrier, GM_ADDR v0,
    GM_ADDR kappa, GM_ADDR theta, GM_ADDR xi, GM_ADDR rho, GM_ADDR r, GM_ADDR T,
    GM_ADDR z1_t, GM_ADDR z2_t, GM_ADDR partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks) {
    HestonMcOp op;
    op.Init(spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1_t, z2_t, partial_pad, B, P_paths, N_steps, nChunks);
    op.Process();
}

extern "C" __global__ __aicore__ void heston_reduce_kernel(
    GM_ADDR partial_pad, GM_ADDR r, GM_ADDR T, GM_ADDR option_price,
    int32_t B, int32_t P_paths, int32_t nChunks) {
    HestonReduceOp op;
    op.Init(partial_pad, r, T, option_price, B, P_paths, nChunks);
    op.Process();
}

void launch_transpose_shocks(uint32_t blockDim, void* stream, void* z1, void* z2, void* z1_t, void* z2_t, int32_t P_paths, int32_t N_steps) {
    transpose_shocks_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(z1), reinterpret_cast<uint8_t*>(z2),
        reinterpret_cast<uint8_t*>(z1_t), reinterpret_cast<uint8_t*>(z2_t), P_paths, N_steps);
}

void launch_heston_mc_antithetic(
    uint32_t blockDim, void* stream,
    void* spot, void* strike, void* barrier, void* v0,
    void* kappa, void* theta, void* xi, void* rho, void* r, void* T,
    void* z1_t, void* z2_t, void* partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks) {
    heston_mc_antithetic_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(spot), reinterpret_cast<uint8_t*>(strike),
        reinterpret_cast<uint8_t*>(barrier), reinterpret_cast<uint8_t*>(v0),
        reinterpret_cast<uint8_t*>(kappa), reinterpret_cast<uint8_t*>(theta),
        reinterpret_cast<uint8_t*>(xi), reinterpret_cast<uint8_t*>(rho),
        reinterpret_cast<uint8_t*>(r), reinterpret_cast<uint8_t*>(T),
        reinterpret_cast<uint8_t*>(z1_t), reinterpret_cast<uint8_t*>(z2_t),
        reinterpret_cast<uint8_t*>(partial_pad), B, P_paths, N_steps, nChunks);
}

void launch_heston_reduce(uint32_t blockDim, void* stream, void* partial_pad, void* r, void* T, void* option_price, int32_t B, int32_t P_paths, int32_t nChunks) {
    heston_reduce_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_pad), reinterpret_cast<uint8_t*>(r),
        reinterpret_cast<uint8_t*>(T), reinterpret_cast<uint8_t*>(option_price), B, P_paths, nChunks);
}

EOF

cat <<'EOF' > /workspace/csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_transpose_shocks(
    uint32_t blockDim, void* stream,
    void* z1, void* z2, void* z1_t, void* z2_t,
    int32_t P_paths, int32_t N_steps);

void launch_heston_mc_antithetic(
    uint32_t blockDim, void* stream,
    void* spot, void* strike, void* barrier, void* v0,
    void* kappa, void* theta, void* xi, void* rho, void* r, void* T,
    void* z1_t, void* z2_t, void* partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks);

void launch_heston_reduce(
    uint32_t blockDim, void* stream,
    void* partial_pad, void* r, void* T, void* option_price,
    int32_t B, int32_t P_paths, int32_t nChunks);

torch::Tensor heston_mc_antithetic_op(
    torch::Tensor spot, torch::Tensor strike, torch::Tensor barrier,
    torch::Tensor v0, torch::Tensor kappa, torch::Tensor theta,
    torch::Tensor xi, torch::Tensor rho, torch::Tensor r, torch::Tensor T,
    torch::Tensor z1, torch::Tensor z2) {
    int32_t B = static_cast<int32_t>(spot.numel());
    int32_t P_paths = static_cast<int32_t>(z1.size(0));
    int32_t N_steps = static_cast<int32_t>(z1.size(1));
    auto opts = spot.options().dtype(torch::kFloat32);
    auto out = torch::empty({B}, opts);
    if (B == 0 || P_paths == 0 || N_steps == 0) return out;

    auto s_c = spot.contiguous(), k_c = strike.contiguous(), br_c = barrier.contiguous();
    auto v0_c = v0.contiguous(), ka_c = kappa.contiguous(), th_c = theta.contiguous();
    auto xi_c = xi.contiguous(), rh_c = rho.contiguous(), r_c = r.contiguous(), t_c = T.contiguous();
    auto z1_c = z1.contiguous(), z2_c = z2.contiguous();

    auto z1_t = torch::empty({N_steps, P_paths}, opts);
    auto z2_t = torch::empty({N_steps, P_paths}, opts);
    int32_t nChunks = (P_paths + 255) / 256;
    auto partial_pad = torch::empty({B * nChunks, 8}, opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t trBlocks = ((P_paths + 63) / 64) * ((N_steps + 63) / 64);
    uint32_t bdTr = static_cast<uint32_t>(std::min<int32_t>(trBlocks, 40));
    if (bdTr < 1u) bdTr = 1u;
    launch_transpose_shocks(bdTr, stream, z1_c.data_ptr(), z2_c.data_ptr(), z1_t.data_ptr(), z2_t.data_ptr(), P_paths, N_steps);

    uint32_t bdMc = static_cast<uint32_t>(std::min<int32_t>(B * nChunks, 40));
    if (bdMc < 1u) bdMc = 1u;
    launch_heston_mc_antithetic(
        bdMc, stream,
        s_c.data_ptr(), k_c.data_ptr(), br_c.data_ptr(), v0_c.data_ptr(),
        ka_c.data_ptr(), th_c.data_ptr(), xi_c.data_ptr(), rh_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(),
        z1_t.data_ptr(), z2_t.data_ptr(), partial_pad.data_ptr(),
        B, P_paths, N_steps, nChunks);

    launch_heston_reduce(1u, stream, partial_pad.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), out.data_ptr(), B, P_paths, nChunks);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("heston_mc_antithetic", &heston_mc_antithetic_op, "Heston MC Antithetic Barrier Option Pricing Ascend C");
}

EOF

cat <<'EOF' > /workspace/solution.py
import torch
import c2a_ext

def heston_mc_antithetic(
    spot: torch.Tensor,
    strike: torch.Tensor,
    barrier: torch.Tensor,
    v0: torch.Tensor,
    kappa: torch.Tensor,
    theta: torch.Tensor,
    xi: torch.Tensor,
    rho: torch.Tensor,
    r: torch.Tensor,
    T: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
) -> torch.Tensor:
    return c2a_ext.heston_mc_antithetic(
        spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1, z2
    )
EOF

cd /workspace
bash build.sh
