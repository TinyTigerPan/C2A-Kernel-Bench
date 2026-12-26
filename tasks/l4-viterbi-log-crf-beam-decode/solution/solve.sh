#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t MAX_S = 1024;
constexpr int32_t MAX_T_BUF = 1024;

class ViterbiLogCrfKernel {
public:
    __aicore__ inline ViterbiLogCrfKernel() {}
    __aicore__ inline void Init(
        GM_ADDR trans_scores, GM_ADDR init_scores, GM_ADDR backptr_ws,
        GM_ADDR best_path, GM_ADDR best_score,
        int32_t B, int32_t T, int32_t S) {
        trGm.SetGlobalBuffer((__gm__ float*)trans_scores, (uint64_t)B * T * S * 4);
        inGm.SetGlobalBuffer((__gm__ float*)init_scores, (uint64_t)B * S);
        bpGm.SetGlobalBuffer((__gm__ int32_t*)backptr_ws, (uint64_t)B * T * S);
        pathGm.SetGlobalBuffer((__gm__ int32_t*)best_path, (uint64_t)B * T);
        scGm.SetGlobalBuffer((__gm__ float*)best_score, (uint64_t)B);

        this->B = B;
        this->T = T;
        this->S = S;

        pipe.InitBuffer(curBuf, MAX_S * sizeof(float));          // 4 KB
        pipe.InitBuffer(bestBuf, MAX_S * sizeof(float));         // 4 KB
        pipe.InitBuffer(repBuf, MAX_S * sizeof(float));          // 4 KB
        pipe.InitBuffer(candBuf, MAX_S * sizeof(float));         // 4 KB
        pipe.InitBuffer(trBuf, 4 * MAX_S * sizeof(float));       // 16 KB
        pipe.InitBuffer(bpF32Buf, MAX_S * sizeof(float));        // 4 KB
        pipe.InitBuffer(bpI32Buf, MAX_S * sizeof(int32_t));      // 4 KB
        pipe.InitBuffer(c1Buf, MAX_S * sizeof(float));           // 4 KB
        pipe.InitBuffer(c2Buf, MAX_S * sizeof(float));           // 4 KB
        pipe.InitBuffer(c3Buf, MAX_S * sizeof(float));           // 4 KB
        pipe.InitBuffer(cmpBuf, MAX_S / 8);                      // 128 B
        pipe.InitBuffer(pathBuf, MAX_T_BUF * sizeof(int32_t));   // 4 KB
        pipe.InitBuffer(oneI32Buf, 8 * sizeof(int32_t));         // 32 B
        pipe.InitBuffer(oneF32Buf, 8 * sizeof(float));           // 32 B
    }

    __aicore__ inline void Process() {
        int32_t coreIdx = GetBlockIdx();
        int32_t coreNum = GetBlockNum();

        LocalTensor<float> curLoc = curBuf.Get<float>();
        LocalTensor<float> bestLoc = bestBuf.Get<float>();
        LocalTensor<float> repLoc = repBuf.Get<float>();
        LocalTensor<float> candLoc = candBuf.Get<float>();
        LocalTensor<float> trLoc = trBuf.Get<float>();
        LocalTensor<float> bpF32 = bpF32Buf.Get<float>();
        LocalTensor<int32_t> bpI32 = bpI32Buf.Get<int32_t>();
        LocalTensor<float> c1Loc = c1Buf.Get<float>();
        LocalTensor<float> c2Loc = c2Buf.Get<float>();
        LocalTensor<float> c3Loc = c3Buf.Get<float>();
        LocalTensor<uint8_t> cmpMask = cmpBuf.Get<uint8_t>();
        LocalTensor<int32_t> pathLoc = pathBuf.Get<int32_t>();
        LocalTensor<int32_t> oneI32 = oneI32Buf.Get<int32_t>();
        LocalTensor<float> oneF32 = oneF32Buf.Get<float>();

        Duplicate(c1Loc, 1.0f, S);
        Duplicate(c2Loc, 2.0f, S);
        Duplicate(c3Loc, 3.0f, S);
        PipeBarrier<PIPE_ALL>();

        int32_t stride = S >> 2;
        DataCopyExtParams oneI32Params{1, sizeof(int32_t), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
        DataCopyExtParams oneF32Params{1, sizeof(float), 0, 0, 0};

        for (int32_t b = coreIdx; b < B; b += coreNum) {
            DataCopy(curLoc, inGm[(uint64_t)b * S], S);
            PipeBarrier<PIPE_ALL>();

            uint64_t tr_b_off = (uint64_t)b * T * S * 4;
            uint64_t bp_b_off = (uint64_t)b * T * S;

            for (int32_t t = 0; t < T; ++t) {
                DataCopy(trLoc, trGm[tr_b_off + (uint64_t)t * S * 4], S * 4);
                PipeBarrier<PIPE_ALL>();

                // r = 0
                for (int32_t q = 0; q < stride; ++q) {
                    float v = curLoc.GetValue(q);
                    int32_t d = q << 2;
                    repLoc.SetValue(d, v);
                    repLoc.SetValue(d + 1, v);
                    repLoc.SetValue(d + 2, v);
                    repLoc.SetValue(d + 3, v);
                }
                PipeBarrier<PIPE_ALL>();
                Add(bestLoc, repLoc, trLoc[0], S);
                Duplicate(bpF32, 0.0f, S);
                PipeBarrier<PIPE_V>();

                // r = 1, 2, 3
                for (int32_t r = 1; r < 4; ++r) {
                    int32_t base_p = r * stride;
                    for (int32_t q = 0; q < stride; ++q) {
                        float v = curLoc.GetValue(base_p + q);
                        int32_t d = q << 2;
                        repLoc.SetValue(d, v);
                        repLoc.SetValue(d + 1, v);
                        repLoc.SetValue(d + 2, v);
                        repLoc.SetValue(d + 3, v);
                    }
                    PipeBarrier<PIPE_ALL>();
                    Add(candLoc, repLoc, trLoc[r * S], S);
                    PipeBarrier<PIPE_V>();
                    Compare(cmpMask, candLoc, bestLoc, CMPMODE::GT, S);
                    PipeBarrier<PIPE_V>();
                    Select(bestLoc, cmpMask, candLoc, bestLoc, SELMODE::VSEL_TENSOR_TENSOR_MODE, S);
                    if (r == 1) {
                        Select(bpF32, cmpMask, c1Loc, bpF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, S);
                    } else if (r == 2) {
                        Select(bpF32, cmpMask, c2Loc, bpF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, S);
                    } else {
                        Select(bpF32, cmpMask, c3Loc, bpF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, S);
                    }
                    PipeBarrier<PIPE_V>();
                }

                Cast(bpI32, bpF32, RoundMode::CAST_RINT, S);
                DataCopy(curLoc, bestLoc, S);
                PipeBarrier<PIPE_ALL>();
                DataCopy(bpGm[bp_b_off + (uint64_t)t * S], bpI32, S);
                PipeBarrier<PIPE_ALL>();
            }

            // Argmax over final states (tie break: smaller state index)
            float best_v = curLoc.GetValue(0);
            int32_t cur_s = 0;
            for (int32_t s = 1; s < S; ++s) {
                float v = curLoc.GetValue(s);
                if (v > best_v) {
                    best_v = v;
                    cur_s = s;
                }
            }
            oneF32.SetValue(0, best_v);
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(scGm[b], oneF32, oneF32Params);
            PipeBarrier<PIPE_ALL>();

            // Traceback
            for (int32_t t = T - 1; t >= 0; --t) {
                int32_t base = cur_s & 3;
                if (T <= MAX_T_BUF) {
                    pathLoc.SetValue(t, base);
                } else {
                    oneI32.SetValue(0, base);
                    PipeBarrier<PIPE_ALL>();
                    DataCopyPad(pathGm[(uint64_t)b * T + t], oneI32, oneI32Params);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopyPad(oneI32, bpGm[bp_b_off + (uint64_t)t * S + cur_s], oneI32Params, padI32);
                PipeBarrier<PIPE_ALL>();
                int32_t r = oneI32.GetValue(0);
                cur_s = (cur_s >> 2) + r * stride;
            }
            if (T <= MAX_T_BUF) {
                PipeBarrier<PIPE_ALL>();
                DataCopyExtParams pathParams{1, static_cast<uint32_t>(T * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(pathGm[(uint64_t)b * T], pathLoc, pathParams);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> curBuf, bestBuf, repBuf, candBuf, trBuf, bpF32Buf, bpI32Buf, c1Buf, c2Buf, c3Buf, cmpBuf, pathBuf, oneI32Buf, oneF32Buf;
    GlobalTensor<float> trGm, inGm, scGm;
    GlobalTensor<int32_t> bpGm, pathGm;
    int32_t B, T, S;
};

extern "C" __global__ __aicore__ void viterbi_log_crf_kernel(
    GM_ADDR trans_scores, GM_ADDR init_scores, GM_ADDR backptr_ws,
    GM_ADDR best_path, GM_ADDR best_score,
    int32_t B, int32_t T, int32_t S) {
    ViterbiLogCrfKernel op;
    op.Init(trans_scores, init_scores, backptr_ws, best_path, best_score, B, T, S);
    op.Process();
}

void launch_viterbi_log_crf(
    uint32_t blockDim, void* stream,
    void* trans_scores, void* init_scores, void* backptr_ws,
    void* best_path, void* best_score,
    int32_t B, int32_t T, int32_t S) {
    viterbi_log_crf_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(trans_scores), reinterpret_cast<uint8_t*>(init_scores),
        reinterpret_cast<uint8_t*>(backptr_ws), reinterpret_cast<uint8_t*>(best_path),
        reinterpret_cast<uint8_t*>(best_score), B, T, S);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def viterbi_log_crf_decode(
    trans_scores: torch.Tensor,
    init_scores: torch.Tensor,
):
    return c2a_ext.viterbi_log_crf_decode(
        trans_scores.contiguous(),
        init_scores.contiguous(),
    )
SOL_EOF

bash build.sh
