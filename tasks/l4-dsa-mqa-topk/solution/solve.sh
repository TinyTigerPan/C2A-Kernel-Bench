#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Deliberately simple, 100% exact Vector-only Ascend C Oracle baseline:
// Computes MQA ReLU-weighted scores into scores_ws in tiles of 64 keys,
// then selects exact Top-K via 4-pass 8-bit MSB radix histogram select.
// Leaves massive 20x-50x headroom for Cube (Mmad) + Vector + UB Top-K fusion!
constexpr int32_t H_IDX = 32;
constexpr int32_t D_HEAD = 128;
constexpr int32_t TILE_K = 64;
constexpr int32_t SCAN_BLK = 1024;

__aicore__ inline uint32_t fp32_to_sortable(float v) {
    uint32_t u = *reinterpret_cast<uint32_t*>(&v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

class DsaMqaTopkOracle {
public:
    __aicore__ inline DsaMqaTopkOracle() {}
    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR k, GM_ADDR scales, GM_ADDR weights,
        GM_ADDR starts, GM_ADDR ends, GM_ADDR out_idx, GM_ADDR scores_ws,
        int64_t rows, int64_t keys, int32_t topk) {
        qGm.SetGlobalBuffer((__gm__ bfloat16_t*)q, rows * H_IDX * D_HEAD);
        kGm.SetGlobalBuffer((__gm__ bfloat16_t*)k, keys * D_HEAD);
        scalesGm.SetGlobalBuffer((__gm__ float*)scales, keys);
        weightsGm.SetGlobalBuffer((__gm__ float*)weights, rows * H_IDX);
        startsGm.SetGlobalBuffer((__gm__ int32_t*)starts, rows);
        endsGm.SetGlobalBuffer((__gm__ int32_t*)ends, rows);
        outGm.SetGlobalBuffer((__gm__ int32_t*)out_idx, rows * topk);
        scoresGm.SetGlobalBuffer((__gm__ float*)scores_ws, rows * keys);

        this->rows = rows;
        this->keys = keys;
        this->topk = topk;

        // Total UB ~ 128 KB (well within 192 KB)
        pipe.InitBuffer(qBf16Buf, H_IDX * D_HEAD * sizeof(bfloat16_t));   // 8 KB
        pipe.InitBuffer(qF32Buf,  H_IDX * D_HEAD * sizeof(float));        // 16 KB
        pipe.InitBuffer(wF32Buf,  H_IDX * sizeof(float));                 // 128 B
        pipe.InitBuffer(kBf16Buf, TILE_K * D_HEAD * sizeof(bfloat16_t));  // 16 KB
        pipe.InitBuffer(kF32Buf,  TILE_K * D_HEAD * sizeof(float));       // 32 KB
        pipe.InitBuffer(prodBuf,  TILE_K * D_HEAD * sizeof(float));       // 32 KB
        pipe.InitBuffer(foldBuf,  TILE_K * 64 * sizeof(float));           // 16 KB
        pipe.InitBuffer(dotsBuf,  TILE_K * sizeof(float));                // 256 B
        pipe.InitBuffer(scTileBuf, TILE_K * sizeof(float));               // 256 B
        pipe.InitBuffer(sclTileBuf, TILE_K * sizeof(float));              // 256 B
        pipe.InitBuffer(scanBuf,  SCAN_BLK * sizeof(float));              // 4 KB
        pipe.InitBuffer(outBuf,   2048 * sizeof(int32_t));                // 8 KB
        pipe.InitBuffer(seBuf,    16 * sizeof(int32_t));                  // 64 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        LocalTensor<bfloat16_t> qBf16 = qBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf.Get<float>();
        LocalTensor<float> wF32 = wF32Buf.Get<float>();
        LocalTensor<bfloat16_t> kBf16 = kBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kF32 = kF32Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> fold = foldBuf.Get<float>();
        LocalTensor<float> dots = dotsBuf.Get<float>();
        LocalTensor<float> scTile = scTileBuf.Get<float>();
        LocalTensor<float> sclTile = sclTileBuf.Get<float>();
        LocalTensor<float> scan = scanBuf.Get<float>();
        LocalTensor<int32_t> outLoc = outBuf.Get<int32_t>();
        LocalTensor<int32_t> seLoc = seBuf.Get<int32_t>();

        int32_t hist[256];

        for (int64_t r = coreIdx; r < rows; r += coreNum) {
            DataCopyExtParams oneI32{1, sizeof(int32_t), 0, 0, 0};
            DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
            DataCopyPad(seLoc[0], startsGm[r], oneI32, padI32);
            DataCopyPad(seLoc[8], endsGm[r], oneI32, padI32);
            PipeBarrier<PIPE_ALL>();
            int32_t st = seLoc.GetValue(0);
            int32_t en = seLoc.GetValue(8);
            if (st < 0) st = 0;
            if (en > static_cast<int32_t>(keys)) en = static_cast<int32_t>(keys);
            int32_t nVis = en - st;
            if (nVis <= 0) {
                for (int32_t i = 0; i < topk; ++i) outLoc.SetValue(i, -1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[r * topk], outLoc, topk);
                PipeBarrier<PIPE_ALL>();
                continue;
            }
            if (nVis <= topk) {
                for (int32_t i = 0; i < nVis; ++i) outLoc.SetValue(i, st + i);
                for (int32_t i = nVis; i < topk; ++i) outLoc.SetValue(i, -1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[r * topk], outLoc, topk);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            // Load Q[r, 32, 128] and weights[r, 32] once per row
            DataCopy(qBf16, qGm[r * H_IDX * D_HEAD], H_IDX * D_HEAD);
            DataCopy(wF32, weightsGm[r * H_IDX], H_IDX);
            PipeBarrier<PIPE_ALL>();
            Cast(qF32, qBf16, RoundMode::CAST_NONE, H_IDX * D_HEAD);
            PipeBarrier<PIPE_ALL>();
            float wArr[H_IDX];
            for (int32_t h = 0; h < H_IDX; ++h) wArr[h] = wF32.GetValue(h);

            // Stage 1: compute scores for visible keys [st, en) in tiles of TILE_K=64
            for (int32_t base = 0; base < nVis; base += TILE_K) {
                int32_t curK = nVis - base;
                if (curK > TILE_K) curK = TILE_K;
                DataCopy(kBf16, kGm[static_cast<int64_t>(st + base) * D_HEAD], curK * D_HEAD);
                DataCopyExtParams scCopy{1, static_cast<uint32_t>(curK * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> scPad{false, 0, 0, 0.0f};
                DataCopyPad(sclTile, scalesGm[st + base], scCopy, scPad);
                PipeBarrier<PIPE_ALL>();
                Cast(kF32, kBf16, RoundMode::CAST_NONE, curK * D_HEAD);
                Duplicate(scTile, 0.0f, TILE_K);
                PipeBarrier<PIPE_V>();

                for (int32_t h = 0; h < H_IDX; ++h) {
                    for (int32_t jj = 0; jj < curK; ++jj) {
                        Mul(prod[jj * D_HEAD], kF32[jj * D_HEAD], qF32[h * D_HEAD], D_HEAD);
                    }
                    PipeBarrier<PIPE_V>();
                    for (int32_t jj = 0; jj < curK; ++jj) {
                        Add(fold[jj * 64], prod[jj * D_HEAD], prod[jj * D_HEAD + 64], 64);
                    }
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(dots, fold, 64, curK, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                    Maxs(dots, dots, 0.0f, curK);
                    PipeBarrier<PIPE_V>();
                    Axpy(scTile, dots, wArr[h], curK);
                    PipeBarrier<PIPE_V>();
                }
                Mul(scTile, scTile, sclTile, curK);
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams outCopy{1, static_cast<uint32_t>(curK * sizeof(float)), 0, 0, 0};
                DataCopyPad(scoresGm[r * keys + base], scTile, outCopy);
                PipeBarrier<PIPE_ALL>();
            }

            // Stage 2: Exact 4-pass 8-bit MSB radix select over scoresGm[r, 0..nVis-1]
            uint32_t prefix = 0u;
            uint32_t maskAbove = 0u;
            int32_t rem = topk;
            for (int32_t pass = 0; pass < 4; ++pass) {
                int32_t shift = 24 - pass * 8;
                for (int32_t b = 0; b < 256; ++b) hist[b] = 0;
                for (int32_t base = 0; base < nVis; base += SCAN_BLK) {
                    int32_t cnt = nVis - base;
                    if (cnt > SCAN_BLK) cnt = SCAN_BLK;
                    DataCopyExtParams cpy{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                    DataCopyPad(scan, scoresGm[r * keys + base], cpy, pad);
                    PipeBarrier<PIPE_ALL>();
                    for (int32_t i = 0; i < cnt; ++i) {
                        uint32_t key = fp32_to_sortable(scan.GetValue(i));
                        if ((key & maskAbove) == prefix) {
                            hist[(key >> shift) & 0xFFu]++;
                        }
                    }
                }
                for (int32_t b = 255; b >= 0; --b) {
                    if (hist[b] < rem) {
                        rem -= hist[b];
                    } else {
                        prefix |= (static_cast<uint32_t>(b) << shift);
                        break;
                    }
                }
                maskAbove |= (0xFFu << shift);
            }

            // Stage 3: Gather strictly greater than prefix, then exact ties == prefix
            int32_t written = 0;
            for (int32_t base = 0; base < nVis && written < topk; base += SCAN_BLK) {
                int32_t cnt = nVis - base;
                if (cnt > SCAN_BLK) cnt = SCAN_BLK;
                DataCopyExtParams cpy{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                DataCopyPad(scan, scoresGm[r * keys + base], cpy, pad);
                PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < cnt && written < topk; ++i) {
                    if (fp32_to_sortable(scan.GetValue(i)) > prefix) {
                        outLoc.SetValue(written++, st + base + i);
                    }
                }
            }
            for (int32_t base = 0; base < nVis && written < topk; base += SCAN_BLK) {
                int32_t cnt = nVis - base;
                if (cnt > SCAN_BLK) cnt = SCAN_BLK;
                DataCopyExtParams cpy{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                DataCopyPad(scan, scoresGm[r * keys + base], cpy, pad);
                PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < cnt && written < topk; ++i) {
                    if (fp32_to_sortable(scan.GetValue(i)) == prefix) {
                        outLoc.SetValue(written++, st + base + i);
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[r * topk], outLoc, topk);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qF32Buf, wF32Buf;
    TBuf<TPosition::VECCALC> kBf16Buf, kF32Buf, prodBuf, foldBuf, dotsBuf, scTileBuf, sclTileBuf;
    TBuf<TPosition::VECCALC> scanBuf, outBuf, seBuf;
    GlobalTensor<bfloat16_t> qGm, kGm;
    GlobalTensor<float> scalesGm, weightsGm, scoresGm;
    GlobalTensor<int32_t> startsGm, endsGm, outGm;
    int64_t rows, keys;
    int32_t topk;
};

extern "C" __global__ __aicore__ void dsa_mqa_topk_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR scales, GM_ADDR weights,
    GM_ADDR starts, GM_ADDR ends, GM_ADDR out_idx, GM_ADDR scores_ws,
    int64_t rows, int64_t keys, int32_t topk) {
    DsaMqaTopkOracle op;
    op.Init(q, k, scales, weights, starts, ends, out_idx, scores_ws, rows, keys, topk);
    op.Process();
}

void launch_dsa_mqa_topk(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* scales, void* weights,
    void* starts, void* ends, void* out_idx, void* scores_ws,
    int64_t rows, int64_t keys, int32_t topk) {
    dsa_mqa_topk_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(scales), reinterpret_cast<uint8_t*>(weights),
        reinterpret_cast<uint8_t*>(starts), reinterpret_cast<uint8_t*>(ends),
        reinterpret_cast<uint8_t*>(out_idx), reinterpret_cast<uint8_t*>(scores_ws),
        rows, keys, topk);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def dsa_fused_mqa_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    return c2a_ext.dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, int(topk))
SOL_EOF

bash build.sh
python3 dev_bench.py
