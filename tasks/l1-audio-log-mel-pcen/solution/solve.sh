#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_TILE_ELEMS = 4096;

class AudioLogMelPcenOracle {
public:
    __aicore__ inline AudioLogMelPcenOracle() {}

    __aicore__ inline void Init(
        GM_ADDR energy, GM_ADDR smooth_m, GM_ADDR alpha, GM_ADDR delta, GM_ADDR root_r, GM_ADDR out,
        int64_t B, int64_t T, int64_t F, float eps) {
        int64_t total = B * T * F;
        eGm.SetGlobalBuffer((__gm__ float*)energy, total);
        smGm.SetGlobalBuffer((__gm__ float*)smooth_m, total);
        alphaGm.SetGlobalBuffer((__gm__ float*)alpha, F);
        deltaGm.SetGlobalBuffer((__gm__ float*)delta, F);
        rootRGm.SetGlobalBuffer((__gm__ float*)root_r, F);
        outGm.SetGlobalBuffer((__gm__ float*)out, total);
        this->B = B;
        this->T = T;
        this->F = F;
        this->eps = eps;

        pipe.InitBuffer(eBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(smBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(tmpBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(negAlphaRepBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(deltaRepBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(rootRRepBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(deltaPowRRepBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(pAlphaBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(pDeltaBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(pRootRBuf, MAX_TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(pDeltaPowRBuf, MAX_TILE_ELEMS * sizeof(float));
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
        int64_t totalRows = B * T;
        if (coreIdx >= totalRows) return;

        int64_t rowsPerCore = (totalRows + coreNum - 1) / coreNum;
        int64_t startRow = coreIdx * rowsPerCore;
        int64_t endRow = startRow + rowsPerCore;
        if (endRow > totalRows) endRow = totalRows;
        if (startRow >= endRow) return;

        LocalTensor<float> eLoc = eBuf.Get<float>();
        LocalTensor<float> smLoc = smBuf.Get<float>();
        LocalTensor<float> tmpLoc = tmpBuf.Get<float>();
        LocalTensor<float> negAlphaRep = negAlphaRepBuf.Get<float>();
        LocalTensor<float> deltaRep = deltaRepBuf.Get<float>();
        LocalTensor<float> rootRRep = rootRRepBuf.Get<float>();
        LocalTensor<float> deltaPowRRep = deltaPowRRepBuf.Get<float>();
        LocalTensor<float> pAlpha = pAlphaBuf.Get<float>();
        LocalTensor<float> pDelta = pDeltaBuf.Get<float>();
        LocalTensor<float> pRootR = pRootRBuf.Get<float>();
        LocalTensor<float> pDeltaPowR = pDeltaPowRBuf.Get<float>();

        int32_t fLen = static_cast<int32_t>(F);
        int32_t alignF = ((fLen + 7) / 8) * 8;

        // Load per-frequency parameters once per core and precompute -alpha and delta^r
        LoadF32(pAlpha, alphaGm, 0, fLen);
        LoadF32(pDelta, deltaGm, 0, fLen);
        LoadF32(pRootR, rootRGm, 0, fLen);
        PipeBarrier<PIPE_ALL>();

        Muls(pAlpha, pAlpha, -1.0f, alignF);
        Ln(tmpLoc, pDelta, alignF);
        PipeBarrier<PIPE_V>();
        Mul(tmpLoc, tmpLoc, pRootR, alignF);
        PipeBarrier<PIPE_V>();
        Exp(pDeltaPowR, tmpLoc, alignF);
        PipeBarrier<PIPE_V>();

        int64_t rowsPerTile = 1;
        if ((fLen & 7) == 0 && fLen <= MAX_TILE_ELEMS) {
            rowsPerTile = MAX_TILE_ELEMS / fLen;
            if (rowsPerTile > 32) rowsPerTile = 32;
            if (rowsPerTile < 1) rowsPerTile = 1;
            for (int64_t r = 0; r < rowsPerTile; ++r) {
                int32_t off = static_cast<int32_t>(r * fLen);
                DataCopy(negAlphaRep[off], pAlpha, fLen);
                DataCopy(deltaRep[off], pDelta, fLen);
                DataCopy(rootRRep[off], pRootR, fLen);
                DataCopy(deltaPowRRep[off], pDeltaPowR, fLen);
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            DataCopy(negAlphaRep, pAlpha, alignF);
            DataCopy(deltaRep, pDelta, alignF);
            DataCopy(rootRRep, pRootR, alignF);
            DataCopy(deltaPowRRep, pDeltaPowR, alignF);
            PipeBarrier<PIPE_ALL>();
        }

        for (int64_t row = startRow; row < endRow; row += rowsPerTile) {
            int64_t cnt = (endRow - row < rowsPerTile) ? (endRow - row) : rowsPerTile;
            int32_t elems = static_cast<int32_t>(cnt * F);
            int32_t alignElems = ((elems + 7) / 8) * 8;
            int64_t gmOff = row * F;

            LoadF32(eLoc, eGm, gmOff, elems);
            LoadF32(smLoc, smGm, gmOff, elems);
            PipeBarrier<PIPE_ALL>();

            // gain = exp(-alpha * ln(eps + smooth_m))
            Adds(tmpLoc, smLoc, eps, alignElems);
            PipeBarrier<PIPE_V>();
            Ln(tmpLoc, tmpLoc, alignElems);
            PipeBarrier<PIPE_V>();
            Mul(tmpLoc, tmpLoc, negAlphaRep, alignElems);
            PipeBarrier<PIPE_V>();
            Exp(tmpLoc, tmpLoc, alignElems);
            PipeBarrier<PIPE_V>();

            // base = energy * gain + delta
            Mul(tmpLoc, eLoc, tmpLoc, alignElems);
            PipeBarrier<PIPE_V>();
            Add(tmpLoc, tmpLoc, deltaRep, alignElems);
            PipeBarrier<PIPE_V>();

            // out = exp(root_r * ln(base)) - delta^root_r
            Ln(tmpLoc, tmpLoc, alignElems);
            PipeBarrier<PIPE_V>();
            Mul(tmpLoc, tmpLoc, rootRRep, alignElems);
            PipeBarrier<PIPE_V>();
            Exp(tmpLoc, tmpLoc, alignElems);
            PipeBarrier<PIPE_V>();
            Sub(tmpLoc, tmpLoc, deltaPowRRep, alignElems);
            PipeBarrier<PIPE_ALL>();

            StoreF32(outGm, tmpLoc, gmOff, elems);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> eBuf, smBuf, tmpBuf;
    TBuf<TPosition::VECCALC> negAlphaRepBuf, deltaRepBuf, rootRRepBuf, deltaPowRRepBuf;
    TBuf<TPosition::VECCALC> pAlphaBuf, pDeltaBuf, pRootRBuf, pDeltaPowRBuf;
    GlobalTensor<float> eGm, smGm, alphaGm, deltaGm, rootRGm, outGm;
    int64_t B, T, F;
    float eps;
};

extern "C" __global__ __aicore__ void audio_log_mel_pcen_kernel(
    GM_ADDR energy, GM_ADDR smooth_m, GM_ADDR alpha, GM_ADDR delta, GM_ADDR root_r, GM_ADDR out,
    int64_t B, int64_t T, int64_t F, float eps) {
    AudioLogMelPcenOracle op;
    op.Init(energy, smooth_m, alpha, delta, root_r, out, B, T, F, eps);
    op.Process();
}

void launch_audio_log_mel_pcen(
    uint32_t blockDim, void* stream,
    void* energy, void* smooth_m, void* alpha, void* delta, void* root_r, void* out,
    int64_t B, int64_t T, int64_t F, float eps) {
    audio_log_mel_pcen_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(energy), reinterpret_cast<uint8_t*>(smooth_m),
        reinterpret_cast<uint8_t*>(alpha), reinterpret_cast<uint8_t*>(delta),
        reinterpret_cast<uint8_t*>(root_r), reinterpret_cast<uint8_t*>(out),
        B, T, F, eps);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def audio_log_mel_pcen(
    energy: torch.Tensor,
    smooth_m: torch.Tensor,
    alpha: torch.Tensor,
    delta: torch.Tensor,
    root_r: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return c2a_ext.audio_log_mel_pcen(
        energy.contiguous(),
        smooth_m.contiguous(),
        alpha.contiguous(),
        delta.contiguous(),
        root_r.contiguous(),
        float(eps),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
