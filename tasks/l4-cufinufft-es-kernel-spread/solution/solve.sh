#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_N = 64;
constexpr int32_t CHUNK = 512;
constexpr int32_t MAX_W = 6;
constexpr int32_t STRIDE_PHI = 2 * MAX_W + 1; // 13 floats per hitting point: px[6], py[6], pz[1]
constexpr int32_t PHI_CAP = ((CHUNK * STRIDE_PHI + 63) / 64) * 64; // 6656 floats = 26 KB
constexpr float INV_2PI = 0.15915494309189533577f;

__aicore__ inline int32_t wrap_idx(int32_t i, int32_t N) {
    while (i < 0) i += N;
    while (i >= N) i -= N;
    return i;
}

class CufinufftEsSpread3DKernel {
public:
    __aicore__ inline CufinufftEsSpread3DKernel() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR c_re, GM_ADDR c_im,
        GM_ADDR grid_re, GM_ADDR grid_im,
        int32_t M, int32_t N, float beta, int32_t w) {
        xGm.SetGlobalBuffer((__gm__ float*)x, M);
        yGm.SetGlobalBuffer((__gm__ float*)y, M);
        zGm.SetGlobalBuffer((__gm__ float*)z, M);
        creGm.SetGlobalBuffer((__gm__ float*)c_re, M);
        cimGm.SetGlobalBuffer((__gm__ float*)c_im, M);
        gReGm.SetGlobalBuffer((__gm__ float*)grid_re, (uint64_t)N * N * N);
        gImGm.SetGlobalBuffer((__gm__ float*)grid_im, (uint64_t)N * N * N);

        this->M = M;
        this->N = N;
        this->beta = beta;
        this->w = w;

        pipe.InitBuffer(planeReBuf, MAX_N * MAX_N * sizeof(float)); // 16 KB
        pipe.InitBuffer(planeImBuf, MAX_N * MAX_N * sizeof(float)); // 16 KB
        pipe.InitBuffer(xBuf, CHUNK * sizeof(float));               // 2 KB
        pipe.InitBuffer(yBuf, CHUNK * sizeof(float));               // 2 KB
        pipe.InitBuffer(zBuf, CHUNK * sizeof(float));               // 2 KB
        pipe.InitBuffer(creBuf, CHUNK * sizeof(float));             // 2 KB
        pipe.InitBuffer(cimBuf, CHUNK * sizeof(float));             // 2 KB
        pipe.InitBuffer(i0xBuf, CHUNK * sizeof(int32_t));           // 2 KB
        pipe.InitBuffer(i0yBuf, CHUNK * sizeof(int32_t));           // 2 KB
        pipe.InitBuffer(i0zBuf, CHUNK * sizeof(int32_t));           // 2 KB
        pipe.InitBuffer(argBuf, PHI_CAP * sizeof(float));           // 26 KB
        pipe.InitBuffer(phiBuf, PHI_CAP * sizeof(float));           // 26 KB
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> planeRe = planeReBuf.Get<float>();
        LocalTensor<float> planeIm = planeImBuf.Get<float>();
        LocalTensor<float> xLoc = xBuf.Get<float>();
        LocalTensor<float> yLoc = yBuf.Get<float>();
        LocalTensor<float> zLoc = zBuf.Get<float>();
        LocalTensor<float> creLoc = creBuf.Get<float>();
        LocalTensor<float> cimLoc = cimBuf.Get<float>();
        LocalTensor<int32_t> i0xLoc = i0xBuf.Get<int32_t>();
        LocalTensor<int32_t> i0yLoc = i0yBuf.Get<int32_t>();
        LocalTensor<int32_t> i0zLoc = i0zBuf.Get<int32_t>();
        LocalTensor<float> argLoc = argBuf.Get<float>();
        LocalTensor<float> phiLoc = phiBuf.Get<float>();

        float scale = static_cast<float>(N) * INV_2PI;
        int32_t half = w >> 1;
        float inv_half = 2.0f / static_cast<float>(w);
        int32_t planeElems = N * N;
        int32_t planePad = ((planeElems + 63) / 64) * 64;

        DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
        DataCopyExtParams planeOutParams{1, static_cast<uint32_t>(planeElems * sizeof(float)), 0, 0, 0};

        int32_t hit_m[CHUNK];
        int32_t hit_i0x[CHUNK];
        int32_t hit_i0y[CHUNK];

        for (int32_t iz = coreIdx; iz < N; iz += coreNum) {
            Duplicate(planeRe, 0.0f, planePad);
            Duplicate(planeIm, 0.0f, planePad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t off = 0; off < M; off += CHUNK) {
                int32_t n = (M - off < CHUNK) ? (M - off) : CHUNK;
                int32_t n_pad = ((n + 63) / 64) * 64;
                DataCopyExtParams cParams{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};

                DataCopyPad(zLoc, zGm[off], cParams, padF32);
                DataCopyPad(xLoc, xGm[off], cParams, padF32);
                DataCopyPad(yLoc, yGm[off], cParams, padF32);
                DataCopyPad(creLoc, creGm[off], cParams, padF32);
                DataCopyPad(cimLoc, cimGm[off], cParams, padF32);
                PipeBarrier<PIPE_ALL>();

                Muls(zLoc, zLoc, scale, n_pad);
                Muls(xLoc, xLoc, scale, n_pad);
                Muls(yLoc, yLoc, scale, n_pad);
                PipeBarrier<PIPE_V>();

                Cast(i0zLoc, zLoc, RoundMode::CAST_FLOOR, n_pad);
                Cast(i0xLoc, xLoc, RoundMode::CAST_FLOOR, n_pad);
                Cast(i0yLoc, yLoc, RoundMode::CAST_FLOOR, n_pad);
                PipeBarrier<PIPE_ALL>();

                int32_t n_hits = 0;
                for (int32_t m = 0; m < n; ++m) {
                    int32_t i0z = i0zLoc.GetValue(m) - (half - 1);
                    int32_t dz = iz - i0z;
                    if (dz < 0) dz += N;
                    if (dz >= N) dz -= N;
                    if (dz >= w) continue;

                    int32_t i0x = i0xLoc.GetValue(m) - (half - 1);
                    int32_t i0y = i0yLoc.GetValue(m) - (half - 1);
                    float gx = xLoc.GetValue(m);
                    float gy = yLoc.GetValue(m);
                    float gz = zLoc.GetValue(m);

                    int32_t base = n_hits * STRIDE_PHI;
                    for (int32_t k = 0; k < w; ++k) {
                        argLoc.SetValue(base + k, static_cast<float>(i0x + k) - gx);
                        argLoc.SetValue(base + MAX_W + k, static_cast<float>(i0y + k) - gy);
                    }
                    argLoc.SetValue(base + 2 * MAX_W, static_cast<float>(i0z + dz) - gz);
                    hit_m[n_hits] = m;
                    hit_i0x[n_hits] = i0x;
                    hit_i0y[n_hits] = i0y;
                    n_hits++;
                }

                if (n_hits == 0) continue;

                int32_t total_eval = n_hits * STRIDE_PHI;
                int32_t eval_pad = ((total_eval + 63) / 64) * 64;
                PipeBarrier<PIPE_ALL>();

                // Vectorized ES kernel evaluation: phi(s) = exp(beta * (sqrt(max(0, 1 - (s*inv_half)^2)) - 1))
                Muls(phiLoc, argLoc, inv_half, eval_pad);
                PipeBarrier<PIPE_V>();
                Mul(phiLoc, phiLoc, phiLoc, eval_pad);
                PipeBarrier<PIPE_V>();
                Muls(phiLoc, phiLoc, -1.0f, eval_pad);
                PipeBarrier<PIPE_V>();
                Adds(phiLoc, phiLoc, 1.0f, eval_pad);
                PipeBarrier<PIPE_V>();
                Maxs(phiLoc, phiLoc, 0.0f, eval_pad);
                PipeBarrier<PIPE_V>();
                Sqrt(phiLoc, phiLoc, eval_pad);
                PipeBarrier<PIPE_V>();
                Adds(phiLoc, phiLoc, -1.0f, eval_pad);
                PipeBarrier<PIPE_V>();
                Muls(phiLoc, phiLoc, beta, eval_pad);
                PipeBarrier<PIPE_V>();
                Exp(phiLoc, phiLoc, eval_pad);
                PipeBarrier<PIPE_ALL>();

                for (int32_t h = 0; h < n_hits; ++h) {
                    int32_t m = hit_m[h];
                    int32_t base = h * STRIDE_PHI;
                    float wz = phiLoc.GetValue(base + 2 * MAX_W);
                    float cre_z = creLoc.GetValue(m) * wz;
                    float cim_z = cimLoc.GetValue(m) * wz;

                    float px[MAX_W];
                    int32_t ix_a[MAX_W];
                    int32_t i0x = hit_i0x[h];
                    int32_t i0y = hit_i0y[h];
                    for (int32_t kx = 0; kx < w; ++kx) {
                        px[kx] = phiLoc.GetValue(base + kx);
                        ix_a[kx] = wrap_idx(i0x + kx, N);
                    }
                    for (int32_t ky = 0; ky < w; ++ky) {
                        float wy = phiLoc.GetValue(base + MAX_W + ky);
                        float wyz_re = cre_z * wy;
                        float wyz_im = cim_z * wy;
                        int32_t iy = wrap_idx(i0y + ky, N);
                        int32_t row_off = iy * N;
                        for (int32_t kx = 0; kx < w; ++kx) {
                            int32_t idx = row_off + ix_a[kx];
                            float wx = px[kx];
                            planeRe.SetValue(idx, planeRe.GetValue(idx) + wyz_re * wx);
                            planeIm.SetValue(idx, planeIm.GetValue(idx) + wyz_im * wx);
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }

            DataCopyPad(gReGm[(uint64_t)iz * planeElems], planeRe, planeOutParams);
            DataCopyPad(gImGm[(uint64_t)iz * planeElems], planeIm, planeOutParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> planeReBuf, planeImBuf, xBuf, yBuf, zBuf, creBuf, cimBuf, i0xBuf, i0yBuf, i0zBuf, argBuf, phiBuf;
    GlobalTensor<float> xGm, yGm, zGm, creGm, cimGm, gReGm, gImGm;
    int32_t M, N, w;
    float beta;
};

extern "C" __global__ __aicore__ void cufinufft_es_spread_3d_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR c_re, GM_ADDR c_im,
    GM_ADDR grid_re, GM_ADDR grid_im,
    int32_t M, int32_t N, float beta, int32_t w) {
    CufinufftEsSpread3DKernel op;
    op.Init(x, y, z, c_re, c_im, grid_re, grid_im, M, N, beta, w);
    op.Process();
}

void launch_cufinufft_es_spread_3d(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* z, void* c_re, void* c_im,
    void* grid_re, void* grid_im,
    int32_t M, int32_t N, float beta, int32_t w) {
    cufinufft_es_spread_3d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y),
        reinterpret_cast<uint8_t*>(z), reinterpret_cast<uint8_t*>(c_re),
        reinterpret_cast<uint8_t*>(c_im), reinterpret_cast<uint8_t*>(grid_re),
        reinterpret_cast<uint8_t*>(grid_im), M, N, beta, w);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def cufinufft_es_spread_3d(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    c_re: torch.Tensor,
    c_im: torch.Tensor,
    N: int,
    beta: float,
    w: int,
):
    return c2a_ext.cufinufft_es_spread_3d(
        x.contiguous(),
        y.contiguous(),
        z.contiguous(),
        c_re.contiguous(),
        c_im.contiguous(),
        int(N),
        float(beta),
        int(w),
    )
SOL_EOF

bash build.sh
