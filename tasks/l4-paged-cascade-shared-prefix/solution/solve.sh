#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Genuine Ascend C Oracle baseline: GQA-grouped online-softmax over shared prefix
// + paged suffix in UB (shares each KV load across GQA query heads).
// Leaves massive cross-batch shared-prefix Cube MatMul + cascade LSE merge headroom!
constexpr int32_t MAX_GQA = 8;
constexpr int32_t HEAD_D = 128;
constexpr int32_t KV_BLK = 16;

class PagedCascadeOracle {
public:
    __aicore__ inline PagedCascadeOracle() {}

    __aicore__ inline void Init(
        GM_ADDR q, GM_ADDR prefix_k, GM_ADDR prefix_v,
        GM_ADDR suffix_k_cache, GM_ADDR suffix_v_cache,
        GM_ADDR page_table, GM_ADDR suffix_lens, GM_ADDR out,
        int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
        int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
        float sm_scale) {
        this->B = B;
        this->H_q = H_q;
        this->H_kv = H_kv;
        this->D = D;
        this->gqa = H_q / H_kv;
        this->S_pre = S_pre;
        this->num_pages = num_pages;
        this->page_size = page_size;
        this->max_pages = max_pages;
        this->sm_scale = sm_scale;

        int64_t qLen = static_cast<int64_t>(B) * H_q * D;
        int64_t preLen = static_cast<int64_t>(S_pre) * H_kv * D;
        int64_t sufLen = static_cast<int64_t>(num_pages) * page_size * H_kv * D;
        int64_t ptLen = static_cast<int64_t>(B) * max_pages;

        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q), qLen > 0 ? qLen : 1);
        pkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(prefix_k), preLen > 0 ? preLen : 1);
        pvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(prefix_v), preLen > 0 ? preLen : 1);
        skGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(suffix_k_cache), sufLen > 0 ? sufLen : 1);
        svGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(suffix_v_cache), sufLen > 0 ? sufLen : 1);
        ptGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(page_table), ptLen > 0 ? ptLen : 1);
        slGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(suffix_lens), B > 0 ? B : 1);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out), qLen > 0 ? qLen : 1);

        pipe.InitBuffer(qBf16Buf, MAX_GQA * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(qF32Buf, MAX_GQA * HEAD_D * sizeof(float));
        pipe.InitBuffer(accF32Buf, MAX_GQA * HEAD_D * sizeof(float));
        pipe.InitBuffer(outBf16Buf, MAX_GQA * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kBf16Buf, KV_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(vBf16Buf, KV_BLK * HEAD_D * sizeof(bfloat16_t));
        pipe.InitBuffer(kF32Buf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(vF32Buf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(tmpBuf, KV_BLK * HEAD_D * sizeof(float));
        pipe.InitBuffer(fold64Buf, KV_BLK * 64 * sizeof(float));
        pipe.InitBuffer(scoresBuf, 64 * sizeof(float));
        pipe.InitBuffer(expInBuf, 64 * sizeof(float));
        pipe.InitBuffer(expOutBuf, 64 * sizeof(float));
        pipe.InitBuffer(ptChunkBuf, 64 * sizeof(int32_t));
        pipe.InitBuffer(i32TmpBuf, 32);
    }

    __aicore__ inline void ProcessKVBlock(
        LocalTensor<bfloat16_t>& kBf16, LocalTensor<bfloat16_t>& vBf16,
        LocalTensor<float>& kF32, LocalTensor<float>& vF32,
        LocalTensor<float>& qF32, LocalTensor<float>& accF32,
        LocalTensor<float>& tmp, LocalTensor<float>& fold64,
        LocalTensor<float>& scores, LocalTensor<float>& expIn, LocalTensor<float>& expOut,
        float* mArr, float* lArr, int32_t L) {
        Cast(kF32, kBf16, RoundMode::CAST_NONE, L * HEAD_D);
        Cast(vF32, vBf16, RoundMode::CAST_NONE, L * HEAD_D);
        PipeBarrier<PIPE_V>();

        for (int32_t g = 0; g < gqa; ++g) {
            for (int32_t t = 0; t < L; ++t) {
                Mul(tmp[t * HEAD_D], kF32[t * HEAD_D], qF32[g * HEAD_D], HEAD_D);
            }
            PipeBarrier<PIPE_V>();
            for (int32_t t = 0; t < L; ++t) {
                Add(fold64[t * 64], tmp[t * HEAD_D], tmp[t * HEAD_D + 64], 64);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float>(scores, fold64, 64, L, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();

            float blkMax = scores.GetValue(0);
            for (int32_t t = 1; t < L; ++t) {
                float sv = scores.GetValue(t);
                if (sv > blkMax) blkMax = sv;
            }
            float mOld = mArr[g];
            float mNew = (mOld > blkMax) ? mOld : blkMax;
            expIn.SetValue(0, (mOld > -1e29f) ? (mOld - mNew) : -80.0f);
            for (int32_t t = 0; t < L; ++t) {
                expIn.SetValue(1 + t, scores.GetValue(t) - mNew);
            }
            PipeBarrier<PIPE_ALL>();
            Exp(expOut, expIn, 64);
            PipeBarrier<PIPE_ALL>();

            float alpha = (mOld > -1e29f) ? expOut.GetValue(0) : 0.0f;
            float pSum = 0.0f;
            for (int32_t t = 0; t < L; ++t) {
                pSum += expOut.GetValue(1 + t);
            }
            lArr[g] = lArr[g] * alpha + pSum;
            mArr[g] = mNew;

            Muls(accF32[g * HEAD_D], accF32[g * HEAD_D], alpha, HEAD_D);
            PipeBarrier<PIPE_V>();
            for (int32_t t = 0; t < L; ++t) {
                Axpy(accF32[g * HEAD_D], vF32[t * HEAD_D], expOut.GetValue(1 + t), HEAD_D);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = static_cast<int32_t>(GetBlockIdx());
        int32_t numCores = static_cast<int32_t>(GetBlockNum());
        int32_t totalTasks = B * H_kv;

        LocalTensor<bfloat16_t> qBf16 = qBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> qF32 = qF32Buf.Get<float>();
        LocalTensor<float> accF32 = accF32Buf.Get<float>();
        LocalTensor<bfloat16_t> outBf16 = outBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> kBf16 = kBf16Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> vBf16 = vBf16Buf.Get<bfloat16_t>();
        LocalTensor<float> kF32 = kF32Buf.Get<float>();
        LocalTensor<float> vF32 = vF32Buf.Get<float>();
        LocalTensor<float> tmp = tmpBuf.Get<float>();
        LocalTensor<float> fold64 = fold64Buf.Get<float>();
        LocalTensor<float> scores = scoresBuf.Get<float>();
        LocalTensor<float> expIn = expInBuf.Get<float>();
        LocalTensor<float> expOut = expOutBuf.Get<float>();
        LocalTensor<int32_t> ptChunk = ptChunkBuf.Get<int32_t>();
        LocalTensor<int32_t> i32Tmp = i32TmpBuf.Get<int32_t>();

        DataCopyExtParams cp1I32{1, sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
        DataCopyExtParams cpQ{1, static_cast<uint32_t>(gqa * HEAD_D * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyExtParams cpVec{1, static_cast<uint32_t>(HEAD_D * sizeof(bfloat16_t)), 0, 0, 0};

        for (int32_t task = coreIdx; task < totalTasks; task += numCores) {
            int32_t b = task / H_kv;
            int32_t hkv = task % H_kv;

            DataCopyPad(i32Tmp, slGm[b], cp1I32, padI32);
            PipeBarrier<PIPE_ALL>();
            int32_t sl = i32Tmp.GetValue(0);

            int64_t qOff = (static_cast<int64_t>(b) * H_q + hkv * gqa) * HEAD_D;
            if (S_pre + sl <= 0) {
                Duplicate(accF32, 0.0f, gqa * HEAD_D);
                PipeBarrier<PIPE_V>();
                Cast(outBf16, accF32, RoundMode::CAST_RINT, gqa * HEAD_D);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(outGm[qOff], outBf16, cpQ);
                PipeBarrier<PIPE_ALL>();
                continue;
            }

            DataCopyPad(qBf16, qGm[qOff], cpQ, padBf16);
            Duplicate(accF32, 0.0f, gqa * HEAD_D);
            Duplicate(expIn, 0.0f, 64);
            PipeBarrier<PIPE_ALL>();

            Cast(qF32, qBf16, RoundMode::CAST_NONE, gqa * HEAD_D);
            PipeBarrier<PIPE_V>();
            Muls(qF32, qF32, sm_scale, gqa * HEAD_D);
            PipeBarrier<PIPE_V>();

            float mArr[MAX_GQA];
            float lArr[MAX_GQA];
            for (int32_t g = 0; g < gqa; ++g) {
                mArr[g] = -1e30f;
                lArr[g] = 0.0f;
            }

            // Phase 1: Shared Prefix KV
            for (int32_t s0 = 0; s0 < S_pre; s0 += KV_BLK) {
                int32_t L = (s0 + KV_BLK <= S_pre) ? KV_BLK : (S_pre - s0);
                for (int32_t t = 0; t < L; ++t) {
                    int64_t off = (static_cast<int64_t>(s0 + t) * H_kv + hkv) * HEAD_D;
                    DataCopyPad(kBf16[t * HEAD_D], pkGm[off], cpVec, padBf16);
                    DataCopyPad(vBf16[t * HEAD_D], pvGm[off], cpVec, padBf16);
                }
                PipeBarrier<PIPE_ALL>();
                ProcessKVBlock(kBf16, vBf16, kF32, vF32, qF32, accF32, tmp, fold64, scores, expIn, expOut, mArr, lArr, L);
            }

            // Phase 2: Per-Request Paged Suffix KV
            if (sl > 0) {
                int32_t nPages = (sl + page_size - 1) / page_size;
                for (int32_t pgBase = 0; pgBase < nPages; pgBase += 64) {
                    int32_t pgCnt = (pgBase + 64 <= nPages) ? 64 : (nPages - pgBase);
                    DataCopyExtParams cpPt{1, static_cast<uint32_t>(pgCnt * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(ptChunk, ptGm[static_cast<int64_t>(b) * max_pages + pgBase], cpPt, padI32);
                    PipeBarrier<PIPE_ALL>();

                    for (int32_t pi = 0; pi < pgCnt; ++pi) {
                        int32_t pg = pgBase + pi;
                        int32_t pid = ptChunk.GetValue(pi);
                        int32_t pgTokens = (pg * page_size + page_size <= sl) ? page_size : (sl - pg * page_size);
                        for (int32_t t0 = 0; t0 < pgTokens; t0 += KV_BLK) {
                            int32_t L = (t0 + KV_BLK <= pgTokens) ? KV_BLK : (pgTokens - t0);
                            for (int32_t t = 0; t < L; ++t) {
                                int64_t off = ((static_cast<int64_t>(pid) * page_size + (t0 + t)) * H_kv + hkv) * HEAD_D;
                                DataCopyPad(kBf16[t * HEAD_D], skGm[off], cpVec, padBf16);
                                DataCopyPad(vBf16[t * HEAD_D], svGm[off], cpVec, padBf16);
                            }
                            PipeBarrier<PIPE_ALL>();
                            ProcessKVBlock(kBf16, vBf16, kF32, vF32, qF32, accF32, tmp, fold64, scores, expIn, expOut, mArr, lArr, L);
                        }
                    }
                }
            }

            for (int32_t g = 0; g < gqa; ++g) {
                float invL = (lArr[g] > 0.0f) ? (1.0f / lArr[g]) : 0.0f;
                Muls(accF32[g * HEAD_D], accF32[g * HEAD_D], invL, HEAD_D);
            }
            PipeBarrier<PIPE_V>();
            Cast(outBf16, accF32, RoundMode::CAST_RINT, gqa * HEAD_D);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(outGm[qOff], outBf16, cpQ);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> qBf16Buf, qF32Buf, accF32Buf, outBf16Buf;
    TBuf<TPosition::VECCALC> kBf16Buf, vBf16Buf, kF32Buf, vF32Buf;
    TBuf<TPosition::VECCALC> tmpBuf, fold64Buf, scoresBuf, expInBuf, expOutBuf;
    TBuf<TPosition::VECCALC> ptChunkBuf, i32TmpBuf;
    GlobalTensor<bfloat16_t> qGm, pkGm, pvGm, skGm, svGm, outGm;
    GlobalTensor<int32_t> ptGm, slGm;
    int32_t B, H_q, H_kv, D, gqa, S_pre, num_pages, page_size, max_pages;
    float sm_scale;
};

extern "C" __global__ __aicore__ void paged_cascade_shared_prefix_kernel(
    GM_ADDR q, GM_ADDR prefix_k, GM_ADDR prefix_v,
    GM_ADDR suffix_k_cache, GM_ADDR suffix_v_cache,
    GM_ADDR page_table, GM_ADDR suffix_lens, GM_ADDR out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
    int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
    float sm_scale) {
    PagedCascadeOracle op;
    op.Init(q, prefix_k, prefix_v, suffix_k_cache, suffix_v_cache, page_table, suffix_lens, out,
            B, H_q, H_kv, D, S_pre, num_pages, page_size, max_pages, sm_scale);
    op.Process();
}

void launch_paged_cascade_shared_prefix(
    uint32_t blockDim, void* stream,
    void* q, void* prefix_k, void* prefix_v,
    void* suffix_k_cache, void* suffix_v_cache,
    void* page_table, void* suffix_lens, void* out,
    int32_t B, int32_t H_q, int32_t H_kv, int32_t D,
    int32_t S_pre, int32_t num_pages, int32_t page_size, int32_t max_pages,
    float sm_scale) {
    paged_cascade_shared_prefix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(prefix_k),
        reinterpret_cast<uint8_t*>(prefix_v), reinterpret_cast<uint8_t*>(suffix_k_cache),
        reinterpret_cast<uint8_t*>(suffix_v_cache), reinterpret_cast<uint8_t*>(page_table),
        reinterpret_cast<uint8_t*>(suffix_lens), reinterpret_cast<uint8_t*>(out),
        B, H_q, H_kv, D, S_pre, num_pages, page_size, max_pages, sm_scale);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def paged_cascade_shared_prefix(
    q: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    suffix_k_cache: torch.Tensor,
    suffix_v_cache: torch.Tensor,
    page_table: torch.Tensor,
    suffix_lens: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    return c2a_ext.paged_cascade_shared_prefix(
        q.contiguous(),
        prefix_k.contiguous(),
        prefix_v.contiguous(),
        suffix_k_cache.contiguous(),
        suffix_v_cache.contiguous(),
        page_table.contiguous(),
        suffix_lens.contiguous(),
        float(sm_scale),
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
