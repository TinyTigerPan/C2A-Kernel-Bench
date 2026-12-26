#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_E = 128;
constexpr int32_t MAX_RBF = 16;

// Accurate pure-FP32 scalar/vector range-reduced sin(x) for x >= 0 (no host <cmath>!)
__aicore__ inline void ComputeSinVec(
    LocalTensor<float>& dst, LocalTensor<float>& x,
    LocalTensor<float>& z, LocalTensor<float>& z2,
    LocalTensor<float>& term, LocalTensor<int32_t>& kInt,
    LocalTensor<float>& kFlt, int32_t count) {
    constexpr float INV_PI = 0.31830988618379067154f;
    constexpr float PI_HI  = 3.141592502593994140625f;
    constexpr float PI_LO  = 1.5099579909783764e-7f;

    // k = round(x / pi), z = (x - k * PI_HI) - k * PI_LO in [-pi/2, pi/2]
    Muls(kFlt, x, INV_PI, count);
    PipeBarrier<PIPE_V>();
    Cast(kInt, kFlt, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(kFlt, kInt, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Muls(term, kFlt, PI_HI, count);
    PipeBarrier<PIPE_V>();
    Sub(z, x, term, count);
    PipeBarrier<PIPE_V>();
    Muls(term, kFlt, PI_LO, count);
    PipeBarrier<PIPE_V>();
    Sub(z, z, term, count);
    PipeBarrier<PIPE_V>();

    // Horner polynomial for sin(z) on [-pi/2, pi/2]:
    // z * (1 + z^2 * (-1/6 + z^2 * (1/120 + z^2 * (-1/5040 + z^2 * (1/362880 - z^2/39916800)))))
    Mul(z2, z, z, count);
    PipeBarrier<PIPE_V>();
    Duplicate(dst, -2.505210838544172e-8f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z2, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, 2.755731922398589e-6f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z2, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, -1.984126984126984e-4f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z2, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, 8.333333333333333e-3f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z2, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, -1.666666666666667e-1f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z2, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, z, count);
    PipeBarrier<PIPE_ALL>();

    // Flip sign when k is odd
    for (int32_t i = 0; i < count; ++i) {
        if (kInt.GetValue(i) & 1) {
            dst.SetValue(i, -dst.GetValue(i));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

class BesselCutoffRbfOracle {
public:
    __aicore__ inline BesselCutoffRbfOracle() {}

    __aicore__ inline void Init(
        GM_ADDR pos, GM_ADDR edge_idx, GM_ADDR rbf_out, GM_ADDR dist_out,
        int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p) {
        posGm.SetGlobalBuffer((__gm__ float*)pos, N * 3);
        edgeGm.SetGlobalBuffer((__gm__ int32_t*)edge_idx, 2 * E);
        rbfGm.SetGlobalBuffer((__gm__ float*)rbf_out, E * n_rbf);
        distGm.SetGlobalBuffer((__gm__ float*)dist_out, E);

        this->N = N;
        this->E = E;
        this->rCut = r_cut;
        this->invRCut = 1.0f / r_cut;
        this->nRbf = n_rbf;
        this->p = p;

        pipe.InitBuffer(srcIdxBuf, TILE_E * sizeof(int32_t));
        pipe.InitBuffer(dstIdxBuf, TILE_E * sizeof(int32_t));
        pipe.InitBuffer(dxBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(dyBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(dzBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(rBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(uBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(envBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(tmp0Buf, TILE_E * sizeof(float));
        pipe.InitBuffer(tmp1Buf, TILE_E * sizeof(float));
        pipe.InitBuffer(tmp2Buf, TILE_E * sizeof(float));
        pipe.InitBuffer(tmp3Buf, TILE_E * sizeof(float));
        pipe.InitBuffer(kIntBuf, TILE_E * sizeof(int32_t));
        pipe.InitBuffer(kFltBuf, TILE_E * sizeof(float));
        pipe.InitBuffer(outTileBuf, TILE_E * MAX_RBF * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        LocalTensor<int32_t> srcIdx = srcIdxBuf.Get<int32_t>();
        LocalTensor<int32_t> dstIdx = dstIdxBuf.Get<int32_t>();
        LocalTensor<float> dx = dxBuf.Get<float>();
        LocalTensor<float> dy = dyBuf.Get<float>();
        LocalTensor<float> dz = dzBuf.Get<float>();
        LocalTensor<float> r = rBuf.Get<float>();
        LocalTensor<float> u = uBuf.Get<float>();
        LocalTensor<float> env = envBuf.Get<float>();
        LocalTensor<float> tmp0 = tmp0Buf.Get<float>();
        LocalTensor<float> tmp1 = tmp1Buf.Get<float>();
        LocalTensor<float> tmp2 = tmp2Buf.Get<float>();
        LocalTensor<float> tmp3 = tmp3Buf.Get<float>();
        LocalTensor<int32_t> kInt = kIntBuf.Get<int32_t>();
        LocalTensor<float> kFlt = kFltBuf.Get<float>();
        LocalTensor<float> outTile = outTileBuf.Get<float>();

        // Compute prefactor = sqrt(2.0 / r_cut) using UB Sqrt
        Duplicate(tmp0, 2.0f * invRCut, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(tmp1, tmp0, 8);
        PipeBarrier<PIPE_ALL>();
        float pref = tmp1.GetValue(0);

        float fp = static_cast<float>(p);
        float c0 = -0.5f * (fp + 1.0f) * (fp + 2.0f);
        float c1 = fp * (fp + 2.0f);
        float c2 = -0.5f * fp * (fp + 1.0f);
        constexpr float PI = 3.14159265358979323846f;

        int64_t numTiles = (E + TILE_E - 1) / TILE_E;
        for (int64_t tile = coreIdx; tile < numTiles; tile += coreNum) {
            int64_t eStart = tile * TILE_E;
            int32_t cnt = static_cast<int32_t>(E - eStart);
            if (cnt > TILE_E) cnt = TILE_E;
            int32_t cntAligned = ((cnt + 7) / 8) * 8;

            DataCopyExtParams idxCopy{1, static_cast<uint32_t>(cnt * sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> idxPad{false, 0, 0, 0};
            DataCopyPad(srcIdx, edgeGm[eStart], idxCopy, idxPad);
            DataCopyPad(dstIdx, edgeGm[E + eStart], idxCopy, idxPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < cnt; ++i) {
                int64_t s = static_cast<int64_t>(srcIdx.GetValue(i)) * 3;
                int64_t d = static_cast<int64_t>(dstIdx.GetValue(i)) * 3;
                dx.SetValue(i, posGm.GetValue(d + 0) - posGm.GetValue(s + 0));
                dy.SetValue(i, posGm.GetValue(d + 1) - posGm.GetValue(s + 1));
                dz.SetValue(i, posGm.GetValue(d + 2) - posGm.GetValue(s + 2));
            }
            for (int32_t i = cnt; i < cntAligned; ++i) {
                dx.SetValue(i, 0.0f);
                dy.SetValue(i, 0.0f);
                dz.SetValue(i, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();

            // r = sqrt(dx^2 + dy^2 + dz^2)
            Mul(tmp0, dx, dx, cntAligned);
            Mul(tmp1, dy, dy, cntAligned);
            Mul(tmp2, dz, dz, cntAligned);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp1, cntAligned);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp2, cntAligned);
            PipeBarrier<PIPE_V>();
            Sqrt(r, tmp0, cntAligned);
            PipeBarrier<PIPE_ALL>();

            // Write edge distances
            DataCopyExtParams distCopy{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
            DataCopyPad(distGm[eStart], r, distCopy);

            // u = r / r_cut
            Muls(u, r, invRCut, cntAligned);
            PipeBarrier<PIPE_V>();

            // u_p = u^p
            Duplicate(tmp0, 1.0f, cntAligned);
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < p; ++k) {
                Mul(tmp0, tmp0, u, cntAligned);
                PipeBarrier<PIPE_V>();
            }
            // env = 1 + u_p * (c0 + u * (c1 + u * c2))
            Muls(tmp1, u, c2, cntAligned);
            PipeBarrier<PIPE_V>();
            Adds(tmp1, tmp1, c1, cntAligned);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, u, cntAligned);
            PipeBarrier<PIPE_V>();
            Adds(tmp1, tmp1, c0, cntAligned);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, tmp0, cntAligned);
            PipeBarrier<PIPE_V>();
            Adds(env, tmp1, 1.0f, cntAligned);
            PipeBarrier<PIPE_ALL>();

            // Compute scale[i] = (r < rCut && r > 1e-7) ? (pref * env / r) : 0
            for (int32_t i = 0; i < cnt; ++i) {
                float ri = r.GetValue(i);
                float ei = env.GetValue(i);
                if (ri >= rCut) {
                    env.SetValue(i, 0.0f);
                    tmp3.SetValue(i, 0.0f);
                } else if (ri > 1e-7f) {
                    tmp3.SetValue(i, (pref * ei) / ri);
                } else {
                    tmp3.SetValue(i, -1.0f); // sentinel for analytical r->0 limit
                }
            }
            PipeBarrier<PIPE_ALL>();

            // Evaluate sin(n * pi * u) for n = 1..nRbf and transpose into outTile[i * nRbf + n - 1]
            for (int32_t n = 1; n <= nRbf; ++n) {
                float fn = static_cast<float>(n);
                Muls(tmp0, u, fn * PI, cntAligned);
                PipeBarrier<PIPE_V>();
                ComputeSinVec(tmp1, tmp0, tmp2, dx, dy, kInt, kFlt, cntAligned);
                for (int32_t i = 0; i < cnt; ++i) {
                    float sc = tmp3.GetValue(i);
                    float val;
                    if (sc == 0.0f) {
                        val = 0.0f;
                    } else if (sc > 0.0f) {
                        val = sc * tmp1.GetValue(i);
                    } else {
                        val = pref * env.GetValue(i) * (PI * invRCut) * fn;
                    }
                    outTile.SetValue(i * nRbf + (n - 1), val);
                }
                PipeBarrier<PIPE_ALL>();
            }

            DataCopyExtParams rbfCopy{1, static_cast<uint32_t>(cnt * nRbf * sizeof(float)), 0, 0, 0};
            DataCopyPad(rbfGm[eStart * nRbf], outTile, rbfCopy);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> srcIdxBuf, dstIdxBuf;
    TBuf<TPosition::VECCALC> dxBuf, dyBuf, dzBuf, rBuf, uBuf, envBuf;
    TBuf<TPosition::VECCALC> tmp0Buf, tmp1Buf, tmp2Buf, tmp3Buf, kIntBuf, kFltBuf, outTileBuf;
    GlobalTensor<float> posGm, rbfGm, distGm;
    GlobalTensor<int32_t> edgeGm;
    int64_t N, E;
    float rCut, invRCut;
    int32_t nRbf, p;
};

extern "C" __global__ __aicore__ void bessel_cutoff_rbf_kernel(
    GM_ADDR pos, GM_ADDR edge_idx, GM_ADDR rbf_out, GM_ADDR dist_out,
    int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p) {
    BesselCutoffRbfOracle op;
    op.Init(pos, edge_idx, rbf_out, dist_out, N, E, r_cut, n_rbf, p);
    op.Process();
}

void launch_bessel_cutoff_rbf(
    uint32_t blockDim, void* stream,
    void* pos, void* edge_idx, void* rbf_out, void* dist_out,
    int64_t N, int64_t E, float r_cut, int32_t n_rbf, int32_t p) {
    bessel_cutoff_rbf_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(edge_idx),
        reinterpret_cast<uint8_t*>(rbf_out), reinterpret_cast<uint8_t*>(dist_out),
        N, E, r_cut, n_rbf, p);
}

KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def bessel_cutoff_rbf(
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    r_cut: float = 5.0,
    n_rbf: int = 8,
    p: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return c2a_ext.bessel_cutoff_rbf(pos, edge_index, float(r_cut), int(n_rbf), int(p))
SOL_EOF

bash build.sh
python3 dev_bench.py
