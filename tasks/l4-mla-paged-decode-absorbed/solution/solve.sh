#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t DC = 512;
constexpr int32_t DPE = 64;
constexpr int32_t MAX_H_BLK = 8;
constexpr int32_t T_BLK = 8;

class MlaPagedDecodeOracle {
public:
    __aicore__ inline MlaPagedDecodeOracle() {}
    __aicore__ inline void Init(
        GM_ADDR q_nope, GM_ADDR q_pe, GM_ADDR ckv_cache, GM_ADDR kpe_cache,
        GM_ADDR page_table, GM_ADDR seq_lens, GM_ADDR out,
        int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
        int32_t h_blk, float sm_scale) {
        qnGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_nope, B * H * DC);
        qpGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_pe, B * H * DPE);
        ckGm.SetGlobalBuffer((__gm__ bfloat16_t*)ckv_cache, num_pages * page_size * DC);
        kpGm.SetGlobalBuffer((__gm__ bfloat16_t*)kpe_cache, num_pages * page_size * DPE);
        ptGm.SetGlobalBuffer((__gm__ int32_t*)page_table, B * max_pages);
        slGm.SetGlobalBuffer((__gm__ int32_t*)seq_lens, B);
        outGm.SetGlobalBuffer((__gm__ bfloat16_t*)out, B * H * DC);

        this->B = B; this->H = H;
        this->page_size = page_size; this->max_pages = max_pages;
        this->h_blk = h_blk; this->sm_scale = sm_scale;

        // Total UB ~ 86 KB (safely within 192 KB)
        pipe.InitBuffer(qnBf16Buf,  MAX_H_BLK * DC * sizeof(bfloat16_t));   // 8 KB
        pipe.InitBuffer(qnF32Buf,   MAX_H_BLK * DC * sizeof(float));        // 16 KB
        pipe.InitBuffer(qpBf16Buf,  MAX_H_BLK * DPE * sizeof(bfloat16_t));  // 1 KB
        pipe.InitBuffer(qpF32Buf,   MAX_H_BLK * DPE * sizeof(float));       // 2 KB
        pipe.InitBuffer(outAccBuf,  MAX_H_BLK * DC * sizeof(float));        // 16 KB
        pipe.InitBuffer(outBf16Buf, MAX_H_BLK * DC * sizeof(bfloat16_t));   // 8 KB
        pipe.InitBuffer(ckBf16Buf,  T_BLK * DC * sizeof(bfloat16_t));       // 8 KB
        pipe.InitBuffer(ckF32Buf,   T_BLK * DC * sizeof(float));            // 16 KB
        pipe.InitBuffer(kpBf16Buf,  T_BLK * DPE * sizeof(bfloat16_t));      // 1 KB
        pipe.InitBuffer(kpF32Buf,   T_BLK * DPE * sizeof(float));           // 2 KB
        pipe.InitBuffer(prodBuf,    DC * sizeof(float));                    // 2 KB
        pipe.InitBuffer(workBuf,    DC * sizeof(float));                    // 2 KB
        pipe.InitBuffer(redBuf,     16 * sizeof(float));                    // 64 B
        pipe.InitBuffer(expInBuf,   16 * sizeof(float));                    // 64 B
        pipe.InitBuffer(expOutBuf,  16 * sizeof(float));                    // 64 B
        pipe.InitBuffer(metaBuf,    64 * sizeof(int32_t));                  // 256 B
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t numHBlks = (H + h_blk - 1) / h_blk;
        int64_t totalWork = B * numHBlks;

        LocalTensor<bfloat16_t> qnBf16 = qnBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qnF32 = qnF32Buf.Get<float>();
        LocalTensor<bfloat16_t> qpBf16 = qpBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qpF32 = qpF32Buf.Get<float>();
        LocalTensor<float> outAcc = outAccBuf.Get<float>();
        LocalTensor<bfloat16_t> outBf16 = outBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> ckBf16 = ckBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> ckF32 = ckF32Buf.Get<float>();
        LocalTensor<bfloat16_t> kpBf16 = kpBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kpF32 = kpF32Buf.Get<float>();
        LocalTensor<float> prod = prodBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> redOut = redBuf.Get<float>();
        LocalTensor<float> expIn = expInBuf.Get<float>();
        LocalTensor<float> expOut = expOutBuf.Get<float>();
        LocalTensor<int32_t> meta = metaBuf.Get<int32_t>();

        DataCopyExtParams oneI32{1, sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

        for (int64_t wi = coreIdx; wi < totalWork; wi += coreNum) {
            int64_t b = wi / numHBlks;
            int64_t h0 = (wi % numHBlks) * h_blk;
            int32_t hCnt = static_cast<int32_t>(H - h0);
            if (hCnt > h_blk) hCnt = h_blk;

            DataCopyPad(meta[0], slGm[b], oneI32, padI32);
            PipeBarrier<PIPE_ALL>();
            int32_t seqLen = meta.GetValue(0);

            if (seqLen <= 0) {
                Duplicate(outAcc, 0.0f, hCnt * DC);
                PipeBarrier<PIPE_V>();
                Cast(outBf16, outAcc, RoundMode::CAST_RINT, hCnt * DC);
                PipeBarrier<PIPE_ALL>();
                DataCopy(outGm[(b * H + h0) * DC], outBf16, hCnt * DC);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            DataCopy(qnBf16, qnGm[(b * H + h0) * DC], hCnt * DC);
            DataCopy(qpBf16, qpGm[(b * H + h0) * DPE], hCnt * DPE);
            Duplicate(outAcc, 0.0f, hCnt * DC);
            PipeBarrier<PIPE_ALL>();
            Cast(qnF32, qnBf16, RoundMode::CAST_NONE, hCnt * DC);
            Cast(qpF32, qpBf16, RoundMode::CAST_NONE, hCnt * DPE);
            PipeBarrier<PIPE_V>();

            float mMax[MAX_H_BLK];
            float lSum[MAX_H_BLK];
            for (int32_t hh = 0; hh < hCnt; ++hh) {
                mMax[hh] = -3.4e38f;
                lSum[hh] = 0.0f;
            }

            int32_t nPages = (seqLen + static_cast<int32_t>(page_size) - 1) / static_cast<int32_t>(page_size);
            for (int32_t pBase = 0; pBase < nPages; pBase += 64) {
                int32_t curP = nPages - pBase;
                if (curP > 64) curP = 64;
                DataCopyExtParams ptCp{1, static_cast<uint32_t>(curP * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(meta, ptGm[b * max_pages + pBase], ptCp, padI32);
                PipeBarrier<PIPE_ALL>();

                for (int32_t pi = 0; pi < curP; ++pi) {
                    int32_t pIdx = pBase + pi;
                    int32_t physPage = meta.GetValue(pi);
                    int32_t tokInPage = seqLen - pIdx * static_cast<int32_t>(page_size);
                    if (tokInPage > static_cast<int32_t>(page_size)) tokInPage = static_cast<int32_t>(page_size);

                    for (int32_t tOff = 0; tOff < tokInPage; tOff += T_BLK) {
                        int32_t curT = tokInPage - tOff;
                        if (curT > T_BLK) curT = T_BLK;
                        int64_t slotBase = static_cast<int64_t>(physPage) * page_size + tOff;

                        DataCopy(ckBf16, ckGm[slotBase * DC], curT * DC);
                        DataCopy(kpBf16, kpGm[slotBase * DPE], curT * DPE);
                        PipeBarrier<PIPE_ALL>();
                        Cast(ckF32, ckBf16, RoundMode::CAST_NONE, curT * DC);
                        Cast(kpF32, kpBf16, RoundMode::CAST_NONE, curT * DPE);
                        PipeBarrier<PIPE_V>();

                        for (int32_t hh = 0; hh < hCnt; ++hh) {
                            float scArr[T_BLK];
                            float tileMax = -3.4e38f;
                            for (int32_t tt = 0; tt < curT; ++tt) {
                                Mul(prod, qnF32[hh * DC], ckF32[tt * DC], DC);
                                PipeBarrier<PIPE_V>();
                                ReduceSum<float>(redOut, prod, work, DC);
                                PipeBarrier<PIPE_ALL>();
                                float d1 = redOut.GetValue(0);

                                Mul(prod, qpF32[hh * DPE], kpF32[tt * DPE], DPE);
                                PipeBarrier<PIPE_V>();
                                ReduceSum<float>(redOut, prod, work, DPE);
                                PipeBarrier<PIPE_ALL>();
                                float sc = (d1 + redOut.GetValue(0)) * sm_scale;
                                scArr[tt] = sc;
                                if (sc > tileMax) tileMax = sc;
                            }

                            float mNew = (mMax[hh] > tileMax) ? mMax[hh] : tileMax;
                            expIn.SetValue(0, (lSum[hh] > 0.0f) ? (mMax[hh] - mNew) : -80.0f);
                            for (int32_t tt = 0; tt < curT; ++tt) {
                                expIn.SetValue(1 + tt, scArr[tt] - mNew);
                            }
                            for (int32_t tt = 1 + curT; tt < 16; ++tt) {
                                expIn.SetValue(tt, -80.0f);
                            }
                            PipeBarrier<PIPE_ALL>();
                            Exp(expOut, expIn, 16);
                            PipeBarrier<PIPE_ALL>();

                            float alpha = (lSum[hh] > 0.0f) ? expOut.GetValue(0) : 0.0f;
                            Muls(outAcc[hh * DC], outAcc[hh * DC], alpha, DC);
                            PipeBarrier<PIPE_V>();
                            float lNew = lSum[hh] * alpha;
                            for (int32_t tt = 0; tt < curT; ++tt) {
                                float p = expOut.GetValue(1 + tt);
                                lNew += p;
                                Muls(prod, ckF32[tt * DC], p, DC);
                                PipeBarrier<PIPE_V>();
                                Add(outAcc[hh * DC], outAcc[hh * DC], prod, DC);
                                PipeBarrier<PIPE_V>();
                            }
                            mMax[hh] = mNew;
                            lSum[hh] = lNew;
                        }
                    }
                }
            }

            for (int32_t hh = 0; hh < hCnt; ++hh) {
                float invL = (lSum[hh] > 0.0f) ? (1.0f / lSum[hh]) : 0.0f;
                Muls(outAcc[hh * DC], outAcc[hh * DC], invL, DC);
            }
            PipeBarrier<PIPE_V>();
            Cast(outBf16, outAcc, RoundMode::CAST_RINT, hCnt * DC);
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[(b * H + h0) * DC], outBf16, hCnt * DC);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qnBf16Buf, qnF32Buf, qpBf16Buf, qpF32Buf, outAccBuf, outBf16Buf;
    TBuf<TPosition::VECCALC> ckBf16Buf, ckF32Buf, kpBf16Buf, kpF32Buf;
    TBuf<TPosition::VECCALC> prodBuf, workBuf, redBuf, expInBuf, expOutBuf, metaBuf;
    GlobalTensor<bfloat16_t> qnGm, qpGm, ckGm, kpGm, outGm;
    GlobalTensor<int32_t> ptGm, slGm;
    int64_t B, H, page_size, max_pages;
    int32_t h_blk;
    float sm_scale;
};

extern "C" __global__ __aicore__ void mla_paged_decode_absorbed_kernel(
    GM_ADDR q_nope, GM_ADDR q_pe, GM_ADDR ckv_cache, GM_ADDR kpe_cache,
    GM_ADDR page_table, GM_ADDR seq_lens, GM_ADDR out,
    int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
    int32_t h_blk, float sm_scale) {
    MlaPagedDecodeOracle op;
    op.Init(q_nope, q_pe, ckv_cache, kpe_cache, page_table, seq_lens, out,
            B, H, num_pages, page_size, max_pages, h_blk, sm_scale);
    op.Process();
}

void launch_mla_paged_decode_absorbed(
    uint32_t blockDim, void* stream,
    void* q_nope, void* q_pe, void* ckv_cache, void* kpe_cache,
    void* page_table, void* seq_lens, void* out,
    int64_t B, int64_t H, int64_t num_pages, int64_t page_size, int64_t max_pages,
    int32_t h_blk, float sm_scale) {
    mla_paged_decode_absorbed_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_nope), reinterpret_cast<uint8_t*>(q_pe),
        reinterpret_cast<uint8_t*>(ckv_cache), reinterpret_cast<uint8_t*>(kpe_cache),
        reinterpret_cast<uint8_t*>(page_table), reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(out),
        B, H, num_pages, page_size, max_pages, h_blk, sm_scale);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import c2a_ext

def mla_paged_decode_absorbed(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return c2a_ext.mla_paged_decode_absorbed(
        q_nope, q_pe, ckv_cache, kpe_cache, page_table, seq_lens, float(sm_scale)
    )
SOL_EOF

bash build.sh
