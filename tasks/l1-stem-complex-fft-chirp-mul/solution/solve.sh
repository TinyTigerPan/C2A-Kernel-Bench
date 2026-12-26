#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_N = 2048;

class ComplexMatchedFilterOracle {
public:
    __aicore__ inline ComplexMatchedFilterOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x_re, GM_ADDR x_im, GM_ADDR h_re, GM_ADDR h_im, GM_ADDR window,
        GM_ADDR z_re, GM_ADDR z_im, GM_ADDR power,
        int64_t B, int64_t N) {
        int64_t total = B * N;
        xReGm.SetGlobalBuffer((__gm__ float*)x_re, total);
        xImGm.SetGlobalBuffer((__gm__ float*)x_im, total);
        hReGm.SetGlobalBuffer((__gm__ float*)h_re, N);
        hImGm.SetGlobalBuffer((__gm__ float*)h_im, N);
        winGm.SetGlobalBuffer((__gm__ float*)window, N);
        zReGm.SetGlobalBuffer((__gm__ float*)z_re, total);
        zImGm.SetGlobalBuffer((__gm__ float*)z_im, total);
        pwrGm.SetGlobalBuffer((__gm__ float*)power, total);
        this->B = B;
        this->N = N;

        pipe.InitBuffer(xrBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(xiBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(hrWBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(hiWBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(winBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(zrBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(ziBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(pwBuf, TILE_N * sizeof(float));
        pipe.InitBuffer(t0Buf, TILE_N * sizeof(float));
        pipe.InitBuffer(t1Buf, TILE_N * sizeof(float));
    }

    __aicore__ inline void LoadF32(LocalTensor<float>& dst, const GlobalTensor<float>& src, int64_t gmOff, int32_t len) {
        if ((gmOff & 7) == 0 && (len & 7) == 0) {
            DataCopy(dst, src[gmOff], len);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            DataCopyPad(dst, src[gmOff], copyParams, padParams);
        }
    }

    __aicore__ inline void StoreF32(const GlobalTensor<float>& dst, LocalTensor<float>& src, int64_t gmOff, int32_t len) {
        if ((gmOff & 7) == 0 && (len & 7) == 0) {
            DataCopy(dst[gmOff], src, len);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            DataCopyPad(dst[gmOff], src, copyParams);
        }
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        if (coreIdx >= B) return;

        LocalTensor<float> xr = xrBuf.Get<float>();
        LocalTensor<float> xi = xiBuf.Get<float>();
        LocalTensor<float> hrW = hrWBuf.Get<float>();
        LocalTensor<float> hiW = hiWBuf.Get<float>();
        LocalTensor<float> win = winBuf.Get<float>();
        LocalTensor<float> zr = zrBuf.Get<float>();
        LocalTensor<float> zi = ziBuf.Get<float>();
        LocalTensor<float> pw = pwBuf.Get<float>();
        LocalTensor<float> t0 = t0Buf.Get<float>();
        LocalTensor<float> t1 = t1Buf.Get<float>();

        for (int64_t off = 0; off < N; off += TILE_N) {
            int32_t len = static_cast<int32_t>((N - off < TILE_N) ? (N - off) : TILE_N);
            int32_t alignLen = ((len + 7) / 8) * 8;

            // Load h_re, h_im, window once per N-tile and pre-multiply by window
            LoadF32(hrW, hReGm, off, len);
            LoadF32(hiW, hImGm, off, len);
            LoadF32(win, winGm, off, len);
            PipeBarrier<PIPE_ALL>();

            Mul(hrW, hrW, win, alignLen);
            Mul(hiW, hiW, win, alignLen);
            PipeBarrier<PIPE_V>();

            for (int64_t b = coreIdx; b < B; b += coreNum) {
                int64_t gmOff = b * N + off;
                LoadF32(xr, xReGm, gmOff, len);
                LoadF32(xi, xImGm, gmOff, len);
                PipeBarrier<PIPE_ALL>();

                // z_re = x_re * (h_re * w) + x_im * (h_im * w)
                Mul(t0, xr, hrW, alignLen);
                Mul(t1, xi, hiW, alignLen);
                PipeBarrier<PIPE_V>();
                Add(zr, t0, t1, alignLen);

                // z_im = x_im * (h_re * w) - x_re * (h_im * w)
                Mul(t0, xi, hrW, alignLen);
                Mul(t1, xr, hiW, alignLen);
                PipeBarrier<PIPE_V>();
                Sub(zi, t0, t1, alignLen);
                PipeBarrier<PIPE_V>();

                // power = z_re^2 + z_im^2
                Mul(t0, zr, zr, alignLen);
                Mul(t1, zi, zi, alignLen);
                PipeBarrier<PIPE_V>();
                Add(pw, t0, t1, alignLen);
                PipeBarrier<PIPE_ALL>();

                StoreF32(zReGm, zr, gmOff, len);
                StoreF32(zImGm, zi, gmOff, len);
                StoreF32(pwrGm, pw, gmOff, len);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> xrBuf, xiBuf, hrWBuf, hiWBuf, winBuf, zrBuf, ziBuf, pwBuf, t0Buf, t1Buf;
    GlobalTensor<float> xReGm, xImGm, hReGm, hImGm, winGm, zReGm, zImGm, pwrGm;
    int64_t B, N;
};

extern "C" __global__ __aicore__ void complex_matched_filter_power_kernel(
    GM_ADDR x_re, GM_ADDR x_im, GM_ADDR h_re, GM_ADDR h_im, GM_ADDR window,
    GM_ADDR z_re, GM_ADDR z_im, GM_ADDR power,
    int64_t B, int64_t N) {
    ComplexMatchedFilterOracle op;
    op.Init(x_re, x_im, h_re, h_im, window, z_re, z_im, power, B, N);
    op.Process();
}

void launch_complex_matched_filter_power(
    uint32_t blockDim, void* stream,
    void* x_re, void* x_im, void* h_re, void* h_im, void* window,
    void* z_re, void* z_im, void* power,
    int64_t B, int64_t N) {
    complex_matched_filter_power_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_re), reinterpret_cast<uint8_t*>(x_im),
        reinterpret_cast<uint8_t*>(h_re), reinterpret_cast<uint8_t*>(h_im),
        reinterpret_cast<uint8_t*>(window), reinterpret_cast<uint8_t*>(z_re),
        reinterpret_cast<uint8_t*>(z_im), reinterpret_cast<uint8_t*>(power),
        B, N);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def complex_matched_filter_power(
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    h_re: torch.Tensor,
    h_im: torch.Tensor,
    window: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.complex_matched_filter_power(
        x_re.contiguous(),
        x_im.contiguous(),
        h_re.contiguous(),
        h_im.contiguous(),
        window.contiguous(),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
