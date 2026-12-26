#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle for Black-Scholes Call Price + Analytical Greeks (Delta, Gamma, Vega)
// Uses Abramowitz & Stegun 7.1.26 rational polynomial for Phi(x) purely in Ascend C vector intrinsics.
constexpr int32_t TILE_N = 2048; // multiple of 64 (8192 bytes)

class BlackScholesGreeksOracle {
public:
    __aicore__ inline BlackScholesGreeksOracle() {}

    __aicore__ inline void Init(
        GM_ADDR S, GM_ADDR K, GM_ADDR T, GM_ADDR r, GM_ADDR sigma,
        GM_ADDR call_out, GM_ADDR delta_out, GM_ADDR gamma_out, GM_ADDR vega_out,
        int64_t N) {
        sGm.SetGlobalBuffer((__gm__ float*)S, N);
        kGm.SetGlobalBuffer((__gm__ float*)K, N);
        tGm.SetGlobalBuffer((__gm__ float*)T, N);
        rGm.SetGlobalBuffer((__gm__ float*)r, N);
        sigGm.SetGlobalBuffer((__gm__ float*)sigma, N);
        callGm.SetGlobalBuffer((__gm__ float*)call_out, N);
        deltaGm.SetGlobalBuffer((__gm__ float*)delta_out, N);
        gammaGm.SetGlobalBuffer((__gm__ float*)gamma_out, N);
        vegaGm.SetGlobalBuffer((__gm__ float*)vega_out, N);
        this->N = N;

        pipe.InitBuffer(sBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(kBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(tBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(rBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(sigBuf, TILE_N * sizeof(float));

        pipe.InitBuffer(sqrtTBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(volSqrtTBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(d1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(d2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(nd1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(nd2Buf, TILE_N * sizeof(float));

        pipe.InitBuffer(tmp0Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp1Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp2Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(tmp3Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(onesBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(maskBuf, (TILE_N / 8) * sizeof(uint8_t));
    }

    // Vectorized Phi(x) via Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    __aicore__ inline void ComputePhi(
        LocalTensor<float>& dst,
        LocalTensor<float>& x,
        LocalTensor<float>& z,
        LocalTensor<float>& t,
        LocalTensor<float>& poly,
        LocalTensor<float>& tail,
        LocalTensor<float>& ones,
        LocalTensor<uint8_t>& mask,
        int32_t alignLen) {
        constexpr float INV_SQRT2 = 0.70710678118654752440f;
        constexpr float P  = 0.3275911f;
        constexpr float A1 = 0.254829592f;
        constexpr float A2 = -0.284496736f;
        constexpr float A3 = 1.421413741f;
        constexpr float A4 = -1.453152027f;
        constexpr float A5 = 1.061405429f;

        // z = |x| / sqrt(2)
        Abs(z, x, alignLen);
        PipeBarrier<PIPE_V>();
        Muls(z, z, INV_SQRT2, alignLen);
        PipeBarrier<PIPE_V>();

        // t = 1 / (1 + P * z)
        Muls(poly, z, P, alignLen);
        PipeBarrier<PIPE_V>();
        Adds(poly, poly, 1.0f, alignLen);
        PipeBarrier<PIPE_V>();
        Div(t, ones, poly, alignLen);
        PipeBarrier<PIPE_V>();

        // Horner polynomial: poly = t*(A1 + t*(A2 + t*(A3 + t*(A4 + t*A5))))
        Muls(poly, t, A5, alignLen);
        PipeBarrier<PIPE_V>();
        Adds(poly, poly, A4, alignLen);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, t, alignLen);
        PipeBarrier<PIPE_V>();
        Adds(poly, poly, A3, alignLen);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, t, alignLen);
        PipeBarrier<PIPE_V>();
        Adds(poly, poly, A2, alignLen);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, t, alignLen);
        PipeBarrier<PIPE_V>();
        Adds(poly, poly, A1, alignLen);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, t, alignLen);
        PipeBarrier<PIPE_V>();

        // tail = 0.5 * poly * exp(-z^2)
        Mul(tail, z, z, alignLen);
        PipeBarrier<PIPE_V>();
        Muls(tail, tail, -1.0f, alignLen);
        PipeBarrier<PIPE_V>();
        Exp(tail, tail, alignLen);
        PipeBarrier<PIPE_V>();
        Mul(tail, tail, poly, alignLen);
        PipeBarrier<PIPE_V>();
        Muls(tail, tail, 0.5f, alignLen);
        PipeBarrier<PIPE_V>();

        // oneMinusTail = 1.0 - tail
        Sub(poly, ones, tail, alignLen);
        PipeBarrier<PIPE_V>();

        // Select: x >= 0 ? (1 - tail) : tail
        CompareScalar(mask, x, 0.0f, CMPMODE::GE, alignLen);
        PipeBarrier<PIPE_V>();
        Select(dst, mask, poly, tail, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignLen);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous tile-aligned partitioning across cores (eliminates any cross-core false sharing)
        int64_t totalTiles = (N + TILE_N - 1) / TILE_N;
        int64_t tilesPerCore = (totalTiles + coreNum - 1) / coreNum;
        int64_t tileStart = coreIdx * tilesPerCore;
        int64_t tileEnd = tileStart + tilesPerCore;
        if (tileEnd > totalTiles) tileEnd = totalTiles;

        LocalTensor<float> sUb = sBuf.Get<float>();
        LocalTensor<float> kUb = kBuf.Get<float>();
        LocalTensor<float> tUb = tBuf.Get<float>();
        LocalTensor<float> rUb = rBuf.Get<float>();
        LocalTensor<float> sigUb = sigBuf.Get<float>();
        LocalTensor<float> sqrtTUb = sqrtTBuf.Get<float>();
        LocalTensor<float> volSqrtTUb = volSqrtTBuf.Get<float>();
        LocalTensor<float> d1Ub = d1Buf.Get<float>();
        LocalTensor<float> d2Ub = d2Buf.Get<float>();
        LocalTensor<float> nd1Ub = nd1Buf.Get<float>();
        LocalTensor<float> nd2Ub = nd2Buf.Get<float>();
        LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        LocalTensor<float> tmp2 = tmp2Buf.Get<float>();
        LocalTensor<float> tmp3 = tmp3Buf.Get<float>();
        LocalTensor<float> ones = onesBuf.Get<float>();
        LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();

        Duplicate(ones, 1.0f, TILE_N);
        PipeBarrier<PIPE_V>();

        constexpr float INV_SQRT2PI = 0.39894228040143267794f;

        for (int64_t ti = tileStart; ti < tileEnd; ++ti) {
            int64_t off = ti * TILE_N;
            int32_t len = static_cast<int32_t>((N - off < TILE_N) ? (N - off) : TILE_N);
            int32_t alignLen = ((len + 63) / 64) * 64;

            if (len < alignLen) {
                // Safe non-zero defaults for padding lanes so Ln/Sqrt/Div never see 0
                Duplicate(sUb, 1.0f, alignLen);
                Duplicate(kUb, 1.0f, alignLen);
                Duplicate(tUb, 1.0f, alignLen);
                Duplicate(rUb, 0.0f, alignLen);
                Duplicate(sigUb, 0.5f, alignLen);
                PipeBarrier<PIPE_ALL>();
            }

            if (len == TILE_N) {
                DataCopy(sUb, sGm[off], len);
                DataCopy(kUb, kGm[off], len);
                DataCopy(tUb, tGm[off], len);
                DataCopy(rUb, rGm[off], len);
                DataCopy(sigUb, sigGm[off], len);
            } else {
                DataCopyExtParams copyIn{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> padIn{false, 0, 0, 0.0f};
                DataCopyPad(sUb, sGm[off], copyIn, padIn);
                DataCopyPad(kUb, kGm[off], copyIn, padIn);
                DataCopyPad(tUb, tGm[off], copyIn, padIn);
                DataCopyPad(rUb, rGm[off], copyIn, padIn);
                DataCopyPad(sigUb, sigGm[off], copyIn, padIn);
            }
            PipeBarrier<PIPE_ALL>();

            // sqrtT = sqrt(T), vol_sqrtT = sigma * sqrtT
            Sqrt(sqrtTUb, tUb, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(volSqrtTUb, sigUb, sqrtTUb, alignLen);
            PipeBarrier<PIPE_V>();

            // d1 = (ln(S/K) + (r + 0.5*sigma^2)*T) / vol_sqrtT
            Div(tmp0, sUb, kUb, alignLen);
            PipeBarrier<PIPE_V>();
            Ln(tmp0, tmp0, alignLen);
            PipeBarrier<PIPE_V>();

            Mul(tmp1, sigUb, sigUb, alignLen);
            PipeBarrier<PIPE_V>();
            Muls(tmp1, tmp1, 0.5f, alignLen);
            PipeBarrier<PIPE_V>();
            Add(tmp1, tmp1, rUb, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, tUb, alignLen);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp1, alignLen);
            PipeBarrier<PIPE_V>();
            Div(d1Ub, tmp0, volSqrtTUb, alignLen);
            PipeBarrier<PIPE_V>();

            // d2 = d1 - vol_sqrtT
            Sub(d2Ub, d1Ub, volSqrtTUb, alignLen);
            PipeBarrier<PIPE_V>();

            // Nd1 = Phi(d1), Nd2 = Phi(d2)
            ComputePhi(nd1Ub, d1Ub, tmp0, tmp1, tmp2, tmp3, ones, mask, alignLen);
            ComputePhi(nd2Ub, d2Ub, tmp0, tmp1, tmp2, tmp3, ones, mask, alignLen);

            // pdf_d1 = exp(-0.5 * d1^2) * INV_SQRT2PI  -> store in tmp0
            Mul(tmp0, d1Ub, d1Ub, alignLen);
            PipeBarrier<PIPE_V>();
            Muls(tmp0, tmp0, -0.5f, alignLen);
            PipeBarrier<PIPE_V>();
            Exp(tmp0, tmp0, alignLen);
            PipeBarrier<PIPE_V>();
            Muls(tmp0, tmp0, INV_SQRT2PI, alignLen);
            PipeBarrier<PIPE_V>();

            // call = S * Nd1 - K * exp(-r*T) * Nd2  -> store in tmp1
            Mul(tmp2, rUb, tUb, alignLen);
            PipeBarrier<PIPE_V>();
            Muls(tmp2, tmp2, -1.0f, alignLen);
            PipeBarrier<PIPE_V>();
            Exp(tmp2, tmp2, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp2, tmp2, kUb, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp2, tmp2, nd2Ub, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, sUb, nd1Ub, alignLen);
            PipeBarrier<PIPE_V>();
            Sub(tmp1, tmp1, tmp2, alignLen);
            PipeBarrier<PIPE_V>();

            // gamma = pdf_d1 / (S * vol_sqrtT)  -> store in tmp2
            Mul(tmp3, sUb, volSqrtTUb, alignLen);
            PipeBarrier<PIPE_V>();
            Div(tmp2, tmp0, tmp3, alignLen);
            PipeBarrier<PIPE_V>();

            // vega = S * pdf_d1 * sqrtT  -> store in tmp3
            Mul(tmp3, sUb, tmp0, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp3, tmp3, sqrtTUb, alignLen);
            PipeBarrier<PIPE_ALL>();

            // delta = nd1Ub
            if (len == TILE_N) {
                DataCopy(callGm[off], tmp1, len);
                DataCopy(deltaGm[off], nd1Ub, len);
                DataCopy(gammaGm[off], tmp2, len);
                DataCopy(vegaGm[off], tmp3, len);
            } else {
                DataCopyExtParams copyOut{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                DataCopyPad(callGm[off], tmp1, copyOut);
                DataCopyPad(deltaGm[off], nd1Ub, copyOut);
                DataCopyPad(gammaGm[off], tmp2, copyOut);
                DataCopyPad(vegaGm[off], tmp3, copyOut);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> sBuf, kBuf, tBuf, rBuf, sigBuf;
    TBuf<TPosition::VECCALC> sqrtTBuf, volSqrtTBuf, d1Buf, d2Buf, nd1Buf, nd2Buf;
    TBuf<TPosition::VECCALC> tmp0Buf, tmp1Buf, tmp2Buf, tmp3Buf, onesBuf, maskBuf;
    GlobalTensor<float> sGm, kGm, tGm, rGm, sigGm;
    GlobalTensor<float> callGm, deltaGm, gammaGm, vegaGm;
    int64_t N;
};

extern "C" __global__ __aicore__ void black_scholes_greeks_kernel(
    GM_ADDR S, GM_ADDR K, GM_ADDR T, GM_ADDR r, GM_ADDR sigma,
    GM_ADDR call_out, GM_ADDR delta_out, GM_ADDR gamma_out, GM_ADDR vega_out,
    int64_t N) {
    BlackScholesGreeksOracle op;
    op.Init(S, K, T, r, sigma, call_out, delta_out, gamma_out, vega_out, N);
    op.Process();
}

void launch_black_scholes_greeks(
    uint32_t blockDim, void* stream,
    void* S, void* K, void* T, void* r, void* sigma,
    void* call_out, void* delta_out, void* gamma_out, void* vega_out,
    int64_t N) {
    black_scholes_greeks_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(S), reinterpret_cast<uint8_t*>(K),
        reinterpret_cast<uint8_t*>(T), reinterpret_cast<uint8_t*>(r),
        reinterpret_cast<uint8_t*>(sigma), reinterpret_cast<uint8_t*>(call_out),
        reinterpret_cast<uint8_t*>(delta_out), reinterpret_cast<uint8_t*>(gamma_out),
        reinterpret_cast<uint8_t*>(vega_out), N);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_black_scholes_greeks(
    uint32_t blockDim, void* stream,
    void* S, void* K, void* T, void* r, void* sigma,
    void* call_out, void* delta_out, void* gamma_out, void* vega_out,
    int64_t N);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> black_scholes_greeks_op(
    torch::Tensor S, torch::Tensor K, torch::Tensor T, torch::Tensor r, torch::Tensor sigma) {
    int64_t N = S.numel();
    auto call_out  = torch::empty_like(S);
    auto delta_out = torch::empty_like(S);
    auto gamma_out = torch::empty_like(S);
    auto vega_out  = torch::empty_like(S);
    if (N == 0) {
        return std::make_tuple(call_out, delta_out, gamma_out, vega_out);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_tiles = (N + 2047) / 2048;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_tiles, 40));
    launch_black_scholes_greeks(
        blockDim, stream,
        S.data_ptr(), K.data_ptr(), T.data_ptr(), r.data_ptr(), sigma.data_ptr(),
        call_out.data_ptr(), delta_out.data_ptr(), gamma_out.data_ptr(), vega_out.data_ptr(),
        N);
    return std::make_tuple(call_out, delta_out, gamma_out, vega_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("black_scholes_greeks", &black_scholes_greeks_op, "Ascend C Black-Scholes + Greeks");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def black_scholes_greeks(
    S: torch.Tensor,
    K: torch.Tensor,
    T: torch.Tensor,
    r: torch.Tensor,
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.black_scholes_greeks(
        S.contiguous(), K.contiguous(), T.contiguous(), r.contiguous(), sigma.contiguous()
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
