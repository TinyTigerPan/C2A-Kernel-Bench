#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t P = 16;
constexpr int32_t P2 = 256; // 16 x 16 = 256 floats (1 KB, exact 4x64 vector width!)
constexpr int32_t MAX_K = 128;

class FmmM2LOracle {
public:
    __aicore__ inline FmmM2LOracle() {}

    __aicore__ inline void Init(
        GM_ADDR M_re, GM_ADDR M_im, GM_ADDR interact_src, GM_ADDR interact_type,
        GM_ADDR T_re, GM_ADDR T_im, GM_ADDR L_re, GM_ADDR L_im,
        int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops) {
        this->N_src = N_src; this->N_tgt = N_tgt;
        this->K = K; this->T_ops = T_ops;

        mReGm.SetGlobalBuffer((__gm__ float*)M_re, N_src * P);
        mImGm.SetGlobalBuffer((__gm__ float*)M_im, N_src * P);
        srcGm.SetGlobalBuffer((__gm__ int32_t*)interact_src, N_tgt * K);
        typGm.SetGlobalBuffer((__gm__ int32_t*)interact_type, N_tgt * K);
        tReGm.SetGlobalBuffer((__gm__ float*)T_re, T_ops * P2);
        tImGm.SetGlobalBuffer((__gm__ float*)T_im, T_ops * P2);
        lReGm.SetGlobalBuffer((__gm__ float*)L_re, N_tgt * P);
        lImGm.SetGlobalBuffer((__gm__ float*)L_im, N_tgt * P);

        // Total UB ~16 KB:
        pipe.InitBuffer(srcBuf, MAX_K * sizeof(int32_t));
        pipe.InitBuffer(typBuf, MAX_K * sizeof(int32_t));
        pipe.InitBuffer(mReBuf, P * sizeof(float));
        pipe.InitBuffer(mImBuf, P * sizeof(float));
        pipe.InitBuffer(mReBcastBuf, P2 * sizeof(float));
        pipe.InitBuffer(mImBcastBuf, P2 * sizeof(float));
        pipe.InitBuffer(tReBuf, P2 * sizeof(float));
        pipe.InitBuffer(tImBuf, P2 * sizeof(float));
        pipe.InitBuffer(sumReBuf, P2 * sizeof(float));
        pipe.InitBuffer(sumImBuf, P2 * sizeof(float));
        pipe.InitBuffer(p1Buf, P2 * sizeof(float));
        pipe.InitBuffer(p2Buf, P2 * sizeof(float));
        pipe.InitBuffer(p3Buf, P2 * sizeof(float));
        pipe.InitBuffer(p4Buf, P2 * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(outReBuf, P * sizeof(float));
        pipe.InitBuffer(outImBuf, P * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();
        int64_t perCore = (N_tgt + coreNum - 1) / coreNum;
        int64_t tStart = coreIdx * perCore;
        int64_t tEnd = tStart + perCore;
        if (tEnd > N_tgt) tEnd = N_tgt;
        if (tStart >= tEnd) return;

        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};

        LocalTensor<int32_t> srcU = srcBuf.Get<int32_t>();
        LocalTensor<int32_t> typU = typBuf.Get<int32_t>();
        LocalTensor<float> mRe = mReBuf.Get<float>();
        LocalTensor<float> mIm = mImBuf.Get<float>();
        LocalTensor<float> mReB = mReBcastBuf.Get<float>();
        LocalTensor<float> mImB = mImBcastBuf.Get<float>();
        LocalTensor<float> tRe = tReBuf.Get<float>();
        LocalTensor<float> tIm = tImBuf.Get<float>();
        LocalTensor<float> sumRe = sumReBuf.Get<float>();
        LocalTensor<float> sumIm = sumImBuf.Get<float>();
        LocalTensor<float> p1 = p1Buf.Get<float>();
        LocalTensor<float> p2 = p2Buf.Get<float>();
        LocalTensor<float> p3 = p3Buf.Get<float>();
        LocalTensor<float> p4 = p4Buf.Get<float>();
        LocalTensor<float> redU = redBuf.Get<float>();
        LocalTensor<float> outRe = outReBuf.Get<float>();
        LocalTensor<float> outIm = outImBuf.Get<float>();

        CopyRepeatParams bcastParams{1, 1, 2, 0}; // 16 floats (2 blocks = 64B) repeated 16x from m[0..15]

        for (int64_t tgt = tStart; tgt < tEnd; ++tgt) {
            Duplicate(sumRe, 0.0f, P2);
            Duplicate(sumIm, 0.0f, P2);
            if (K > 0) {
                DataCopyPad(srcU, srcGm[tgt * K], {1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0}, padI);
                DataCopyPad(typU, typGm[tgt * K], {1, static_cast<uint32_t>(K * sizeof(int32_t)), 0, 0, 0}, padI);
            }
            PipeBarrier<PIPE_ALL>();

            for (int32_t k = 0; k < K; ++k) {
                int32_t s = srcU.GetValue(k);
                if (s < 0) continue;
                int32_t t = typU.GetValue(k);

                // All 4 DataCopy transfers are 32B-aligned (64B and 1024B) and L2-cached!
                DataCopy(mRe, mReGm[static_cast<int64_t>(s) * P], P);
                DataCopy(mIm, mImGm[static_cast<int64_t>(s) * P], P);
                DataCopy(tRe, tReGm[static_cast<int64_t>(t) * P2], P2);
                DataCopy(tIm, tImGm[static_cast<int64_t>(t) * P2], P2);
                PipeBarrier<PIPE_ALL>();

                // Single-instruction hardware broadcast of 16-float multipole to 16x16 matrix!
                Copy(mReB, mRe, 16, 16, bcastParams);
                Copy(mImB, mIm, 16, 16, bcastParams);
                PipeBarrier<PIPE_V>();

                // 256-wide complex elementwise multiply-accumulate (zero inner-loop reductions!)
                Mul(p1, tRe, mReB, P2);
                Mul(p2, tIm, mImB, P2);
                Mul(p3, tRe, mImB, P2);
                Mul(p4, tIm, mReB, P2);
                PipeBarrier<PIPE_V>();

                Sub(p1, p1, p2, P2);
                Add(p3, p3, p4, P2);
                PipeBarrier<PIPE_V>();

                Add(sumRe, sumRe, p1, P2);
                Add(sumIm, sumIm, p3, P2);
                PipeBarrier<PIPE_ALL>();
            }

            // Reduce each of the 16 rows (16 floats = 2 datablocks of 8 floats) ONCE per target box!
            BlockReduceSum(redU, sumRe, 4, 64, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t u = 0; u < P; ++u) {
                outRe.SetValue(u, redU.GetValue(u * 2) + redU.GetValue(u * 2 + 1));
            }
            PipeBarrier<PIPE_ALL>();

            BlockReduceSum(redU, sumIm, 4, 64, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            for (int32_t u = 0; u < P; ++u) {
                outIm.SetValue(u, redU.GetValue(u * 2) + redU.GetValue(u * 2 + 1));
            }
            PipeBarrier<PIPE_ALL>();

            DataCopy(lReGm[tgt * P], outRe, P);
            DataCopy(lImGm[tgt * P], outIm, P);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> srcBuf, typBuf, mReBuf, mImBuf, mReBcastBuf, mImBcastBuf;
    TBuf<QuePosition::VECCALC> tReBuf, tImBuf, sumReBuf, sumImBuf, p1Buf, p2Buf, p3Buf, p4Buf;
    TBuf<QuePosition::VECCALC> redBuf, outReBuf, outImBuf;
    GlobalTensor<float> mReGm, mImGm, tReGm, tImGm, lReGm, lImGm;
    GlobalTensor<int32_t> srcGm, typGm;
    int64_t N_src, N_tgt, T_ops;
    int32_t K;
};

extern "C" __global__ __aicore__ void fmm_m2l_translation_kernel(
    GM_ADDR M_re, GM_ADDR M_im, GM_ADDR interact_src, GM_ADDR interact_type,
    GM_ADDR T_re, GM_ADDR T_im, GM_ADDR L_re, GM_ADDR L_im,
    int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops) {
    FmmM2LOracle op;
    op.Init(M_re, M_im, interact_src, interact_type, T_re, T_im, L_re, L_im, N_src, N_tgt, K, T_ops);
    op.Process();
}

void launch_fmm_m2l_translation(
    uint32_t blockDim, void* stream,
    void* M_re, void* M_im, void* interact_src, void* interact_type,
    void* T_re, void* T_im, void* L_re, void* L_im,
    int64_t N_src, int64_t N_tgt, int32_t K, int64_t T_ops) {
    fmm_m2l_translation_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(M_re), reinterpret_cast<uint8_t*>(M_im),
        reinterpret_cast<uint8_t*>(interact_src), reinterpret_cast<uint8_t*>(interact_type),
        reinterpret_cast<uint8_t*>(T_re), reinterpret_cast<uint8_t*>(T_im),
        reinterpret_cast<uint8_t*>(L_re), reinterpret_cast<uint8_t*>(L_im),
        N_src, N_tgt, K, T_ops);
}
KERNEL_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu
import c2a_ext

def fmm_m2l_translation(
    M_re: torch.Tensor,
    M_im: torch.Tensor,
    interact_src: torch.Tensor,
    interact_type: torch.Tensor,
    T_re: torch.Tensor,
    T_im: torch.Tensor,
):
    res = c2a_ext.fmm_m2l_translation(M_re, M_im, interact_src, interact_type, T_re, T_im)
    return res[0], res[1]
SOL_EOF

bash build.sh
python3 dev_bench.py
