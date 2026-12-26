#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t LANE_TILE = 32;
constexpr int32_t STREAM_CHUNK = 2048;
constexpr int32_t OUT_BUF_BYTES = 65536; // supports 32 lanes * up to 2048 syms

class RansDecodeOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR stream_bytes, GM_ADDR init_state, GM_ADDR stream_pos, GM_ADDR cdf, GM_ADDR symbols,
        int32_t B_, int32_t max_bytes_, int32_t n_syms_) {
        B = B_; max_bytes = max_bytes_; n_syms = n_syms_;
        streamGm.SetGlobalBuffer((__gm__ uint8_t*)stream_bytes, static_cast<uint32_t>(B) * max_bytes);
        stateGm.SetGlobalBuffer((__gm__ int64_t*)init_state, static_cast<uint32_t>(B));
        posGm.SetGlobalBuffer((__gm__ int32_t*)stream_pos, static_cast<uint32_t>(B));
        cdfGm.SetGlobalBuffer((__gm__ int32_t*)cdf, 257);
        symGm.SetGlobalBuffer((__gm__ uint8_t*)symbols, static_cast<uint32_t>(B) * n_syms);

        pipe.InitBuffer(cdfBuf, 264 * sizeof(int32_t));
        pipe.InitBuffer(lutSymBuf, 4096 * sizeof(uint8_t));
        pipe.InitBuffer(lutFreqBuf, 4096 * sizeof(uint16_t));
        pipe.InitBuffer(lutBiasBuf, 4096 * sizeof(uint16_t));
        pipe.InitBuffer(stateBuf, LANE_TILE * sizeof(int64_t));
        pipe.InitBuffer(posBuf, LANE_TILE * sizeof(int32_t));
        pipe.InitBuffer(inBytesBuf, STREAM_CHUNK);
        pipe.InitBuffer(outBuf, OUT_BUF_BYTES);
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();
        int32_t totalTiles = (B + LANE_TILE - 1) / LANE_TILE;

        LocalTensor<int32_t> cdfUb = cdfBuf.Get<int32_t>();
        LocalTensor<uint8_t> lutSym = lutSymBuf.Get<uint8_t>();
        LocalTensor<uint16_t> lutFreq = lutFreqBuf.Get<uint16_t>();
        LocalTensor<uint16_t> lutBias = lutBiasBuf.Get<uint16_t>();
        LocalTensor<int64_t> stateUb = stateBuf.Get<int64_t>();
        LocalTensor<int32_t> posUb = posBuf.Get<int32_t>();
        LocalTensor<uint8_t> inUb = inBytesBuf.Get<uint8_t>();
        LocalTensor<uint8_t> outUb = outBuf.Get<uint8_t>();

        // 1. Load CDF[257] and precompute 4096-entry O(1) LUT in UB
        DataCopyExtParams cdfParams{1, 257 * sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> i32Pad{false, 0, 0, 0};
        DataCopyPad(cdfUb, cdfGm, cdfParams, i32Pad);
        PipeBarrier<PIPE_ALL>();

        for (int32_t s = 0; s < 256; ++s) {
            int32_t c0 = cdfUb.GetValue(s);
            int32_t c1 = cdfUb.GetValue(s + 1);
            uint16_t f = static_cast<uint16_t>(c1 - c0);
            uint8_t sb = static_cast<uint8_t>(s);
            for (int32_t slot = c0; slot < c1; ++slot) {
                lutSym.SetValue(slot, sb);
                lutFreq.SetValue(slot, f);
                lutBias.SetValue(slot, static_cast<uint16_t>(slot - c0));
            }
        }

        DataCopyPadExtParams<int64_t> i64Pad{false, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> u8Pad{false, 0, 0, 0};

        // 2. Decode tiles of 32 lanes (guaranteed 32B-aligned disjoint output writes!)
        for (int32_t tid = coreIdx; tid < totalTiles; tid += coreNum) {
            int32_t bStart = tid * LANE_TILE;
            int32_t lCnt = B - bStart;
            if (lCnt > LANE_TILE) lCnt = LANE_TILE;

            DataCopyExtParams stParams{1, static_cast<uint32_t>(lCnt * sizeof(int64_t)), 0, 0, 0};
            DataCopyExtParams poParams{1, static_cast<uint32_t>(lCnt * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(stateUb, stateGm[bStart], stParams, i64Pad);
            DataCopyPad(posUb, posGm[bStart], poParams, i32Pad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t li = 0; li < lCnt; ++li) {
                int32_t b = bStart + li;
                uint32_t state = static_cast<uint32_t>(stateUb.GetValue(li));
                int32_t pos = posUb.GetValue(li);
                int64_t laneBase = static_cast<int64_t>(b) * max_bytes;
                int32_t outOff = li * n_syms;

                int32_t bufPos = pos;
                int32_t bufLen = max_bytes - pos;
                if (bufLen > STREAM_CHUNK) bufLen = STREAM_CHUNK;
                int32_t bufIdx = 0;
                if (bufLen > 0) {
                    DataCopyExtParams inParams{1, static_cast<uint32_t>(bufLen), 0, 0, 0};
                    DataCopyPad(inUb, streamGm[laneBase + bufPos], inParams, u8Pad);
                    PipeBarrier<PIPE_ALL>();
                }

                for (int32_t t = 0; t < n_syms; ++t) {
                    uint32_t slot = state & 4095u;
                    uint8_t sym = lutSym.GetValue(slot);
                    uint32_t freq = static_cast<uint32_t>(lutFreq.GetValue(slot));
                    uint32_t bias = static_cast<uint32_t>(lutBias.GetValue(slot));
                    state = freq * (state >> 12) + bias;
                    while (state < 65536u) {
                        if (bufIdx >= bufLen) {
                            bufPos += bufLen;
                            bufLen = max_bytes - bufPos;
                            if (bufLen > STREAM_CHUNK) bufLen = STREAM_CHUNK;
                            bufIdx = 0;
                            DataCopyExtParams inParams{1, static_cast<uint32_t>(bufLen), 0, 0, 0};
                            DataCopyPad(inUb, streamGm[laneBase + bufPos], inParams, u8Pad);
                            PipeBarrier<PIPE_ALL>();
                        }
                        state = (state << 8) | static_cast<uint32_t>(inUb.GetValue(bufIdx++));
                    }
                    outUb.SetValue(outOff + t, sym);
                }
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParams{1, static_cast<uint32_t>(lCnt * n_syms), 0, 0, 0};
            DataCopyPad(symGm[static_cast<int64_t>(bStart) * n_syms], outUb, outParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> cdfBuf, lutSymBuf, lutFreqBuf, lutBiasBuf, stateBuf, posBuf, inBytesBuf, outBuf;
    GlobalTensor<uint8_t> streamGm, symGm;
    GlobalTensor<int64_t> stateGm;
    GlobalTensor<int32_t> posGm, cdfGm;
    int32_t B, max_bytes, n_syms;
};

extern "C" __global__ __aicore__ void rans_decode_kernel(
    GM_ADDR stream_bytes, GM_ADDR init_state, GM_ADDR stream_pos, GM_ADDR cdf, GM_ADDR symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms) {
    RansDecodeOracle op;
    op.Init(stream_bytes, init_state, stream_pos, cdf, symbols, B, max_bytes, n_syms);
    op.Process();
}

void launch_rans_decode(
    uint32_t blockDim, void* stream,
    void* stream_bytes, void* init_state, void* stream_pos, void* cdf, void* symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms) {
    rans_decode_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(stream_bytes),
        reinterpret_cast<uint8_t*>(init_state),
        reinterpret_cast<uint8_t*>(stream_pos),
        reinterpret_cast<uint8_t*>(cdf),
        reinterpret_cast<uint8_t*>(symbols),
        B, max_bytes, n_syms);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def rans_batched_entropy_decode(
    stream_bytes: torch.Tensor, init_state: torch.Tensor,
    stream_pos: torch.Tensor, cdf: torch.Tensor, n_syms: int) -> torch.Tensor:
    return c2a_ext.rans_batched_entropy_decode(stream_bytes, init_state, stream_pos, cdf, n_syms)
SOL_EOF

bash build.sh
python3 dev_bench.py
