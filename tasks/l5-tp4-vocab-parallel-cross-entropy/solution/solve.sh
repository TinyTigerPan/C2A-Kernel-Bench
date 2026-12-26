#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Ascend C Oracle for TP4 Vocab-Parallel Cross-Entropy:
//   1. vp_ce_max_target_kernel: tiled streaming (TILE_V=2048 in UB, zero MAX_V limit)
//      computing per-row FP32 local_max[m] and local_target_logit[m] (targets via DataCopyPad).
//   2. vp_ce_sumexp_kernel: tiled streaming computing per-row FP32 local_sum_exp[m]
//      using Ascend C vector Cast + Adds + Exp + ReduceSum.
//   3. vp_ce_finalize_kernel: Ascend C vector Ln + Sub + Add computing
//      loss[m] = (targets[m] == ignore_index) ? 0.0f : (global_max[m] - target_logit[m]) + ln(global_sum_exp[m]).
// All 3 kernels partition rows in contiguous 8-row-aligned chunks (32-byte aligned FP32 slices)
// across AI Vector Cores to guarantee zero cross-core false sharing for arbitrary M and V_local.

constexpr int32_t TILE_V = 2048;
constexpr int32_t ROW_CHUNK = 64;
constexpr int32_t FINAL_CHUNK = 256;

class VpCeMaxTargetKernel {
public:
    __aicore__ inline VpCeMaxTargetKernel() {}

    __aicore__ inline void Init(
        GM_ADDR vocab_logits, GM_ADDR targets,
        GM_ADDR local_max, GM_ADDR local_target_logit,
        int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
        int64_t ignore_index) {
        this->M = M;
        this->VLocal = V_local;
        this->vocabStart = vocab_start;
        this->vocabEnd = vocab_end;
        this->ignoreIndex = ignore_index;

        logitsGm.SetGlobalBuffer((__gm__ bfloat16_t*)vocab_logits, M * V_local);
        targetsGm.SetGlobalBuffer((__gm__ int64_t*)targets, M);
        localMaxGm.SetGlobalBuffer((__gm__ float*)local_max, M);
        localTgtGm.SetGlobalBuffer((__gm__ float*)local_target_logit, M);

        pipe.InitBuffer(tgtBuf, ROW_CHUNK * sizeof(int64_t));
        pipe.InitBuffer(maxOutBuf, ROW_CHUNK * sizeof(float));
        pipe.InitBuffer(tgtOutBuf, ROW_CHUNK * sizeof(float));

        pipe.InitBuffer(bfBuf, TILE_V * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        int64_t totalGroups = (M + 7) / 8;
        int64_t groupsPerCore = (totalGroups + coreNum - 1) / coreNum;
        int64_t mStart = coreIdx * groupsPerCore * 8;
        int64_t mEnd = mStart + groupsPerCore * 8;
        if (mEnd > M) mEnd = M;
        if (mStart >= mEnd) return;

        LocalTensor<int64_t> tgtUb = tgtBuf.Get<int64_t>();
        LocalTensor<float> maxOutUb = maxOutBuf.Get<float>();
        LocalTensor<float> tgtOutUb = tgtOutBuf.Get<float>();
        LocalTensor<bfloat16_t> bfUb = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> fUb = fBuf.Get<float>();
        LocalTensor<float> workUb = workBuf.Get<float>();
        LocalTensor<float> redUb = redBuf.Get<float>();

        for (int64_t base = mStart; base < mEnd; base += ROW_CHUNK) {
            int32_t chunk = static_cast<int32_t>(
                (mEnd - base < ROW_CHUNK) ? (mEnd - base) : ROW_CHUNK);

            DataCopyExtParams tgtIn{1, static_cast<uint32_t>(chunk * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> tgtPad{false, 0, 0, 0};
            DataCopyPad(tgtUb, targetsGm[base], tgtIn, tgtPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t r = 0; r < chunk; ++r) {
                int64_t tgt = tgtUb.GetValue(r);
                bool hasLocalTgt = (tgt != ignoreIndex) && (tgt >= vocabStart) && (tgt < vocabEnd);
                int64_t localTgt = hasLocalTgt ? (tgt - vocabStart) : -1;

                int64_t rowBase = (base + r) * VLocal;
                float curMax = 0.0f;
                float tgtVal = 0.0f;

                for (int64_t off = 0; off < VLocal; off += TILE_V) {
                    int32_t len = static_cast<int32_t>(
                        (VLocal - off < TILE_V) ? (VLocal - off) : TILE_V);
                    if (((len & 15) == 0) && (((rowBase + off) & 15) == 0)) {
                        DataCopy(bfUb, logitsGm[rowBase + off], len);
                    } else {
                        DataCopyExtParams logIn{
                            1, static_cast<uint32_t>(len * sizeof(bfloat16_t)), 0, 0, 0};
                        DataCopyPadExtParams<bfloat16_t> logPad{false, 0, 0, 0};
                        DataCopyPad(bfUb, logitsGm[rowBase + off], logIn, logPad);
                    }
                    PipeBarrier<PIPE_ALL>();

                    Cast(fUb, bfUb, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_ALL>();

                    if (hasLocalTgt && localTgt >= off && localTgt < off + len) {
                        tgtVal = fUb.GetValue(static_cast<int32_t>(localTgt - off));
                    }

                    ReduceMax<float>(redUb, fUb, workUb, len, false);
                    PipeBarrier<PIPE_ALL>();
                    float tileMax = redUb.GetValue(0);
                    curMax = (off == 0) ? tileMax : ((tileMax > curMax) ? tileMax : curMax);
                }

                maxOutUb.SetValue(r, curMax);
                tgtOutUb.SetValue(r, tgtVal);
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outP{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPad(localMaxGm[base], maxOutUb, outP);
            DataCopyPad(localTgtGm[base], tgtOutUb, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tgtBuf, maxOutBuf, tgtOutBuf;
    TBuf<TPosition::VECCALC> bfBuf, fBuf, workBuf, redBuf;
    GlobalTensor<bfloat16_t> logitsGm;
    GlobalTensor<int64_t> targetsGm;
    GlobalTensor<float> localMaxGm, localTgtGm;
    int64_t M, VLocal, vocabStart, vocabEnd, ignoreIndex;
};

class VpCeSumExpKernel {
public:
    __aicore__ inline VpCeSumExpKernel() {}

    __aicore__ inline void Init(
        GM_ADDR vocab_logits, GM_ADDR global_max, GM_ADDR local_sum_exp,
        int64_t M, int64_t V_local) {
        this->M = M;
        this->VLocal = V_local;

        logitsGm.SetGlobalBuffer((__gm__ bfloat16_t*)vocab_logits, M * V_local);
        globalMaxGm.SetGlobalBuffer((__gm__ float*)global_max, M);
        localSumGm.SetGlobalBuffer((__gm__ float*)local_sum_exp, M);

        pipe.InitBuffer(gmaxBuf, ROW_CHUNK * sizeof(float));
        pipe.InitBuffer(sumOutBuf, ROW_CHUNK * sizeof(float));

        pipe.InitBuffer(bfBuf, TILE_V * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_V * sizeof(float));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        int64_t totalGroups = (M + 7) / 8;
        int64_t groupsPerCore = (totalGroups + coreNum - 1) / coreNum;
        int64_t mStart = coreIdx * groupsPerCore * 8;
        int64_t mEnd = mStart + groupsPerCore * 8;
        if (mEnd > M) mEnd = M;
        if (mStart >= mEnd) return;

        LocalTensor<float> gmaxUb = gmaxBuf.Get<float>();
        LocalTensor<float> sumOutUb = sumOutBuf.Get<float>();
        LocalTensor<bfloat16_t> bfUb = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> fUb = fBuf.Get<float>();
        LocalTensor<float> workUb = workBuf.Get<float>();
        LocalTensor<float> redUb = redBuf.Get<float>();

        for (int64_t base = mStart; base < mEnd; base += ROW_CHUNK) {
            int32_t chunk = static_cast<int32_t>(
                (mEnd - base < ROW_CHUNK) ? (mEnd - base) : ROW_CHUNK);

            DataCopyExtParams gmIn{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> gmPad{false, 0, 0, 0.0f};
            DataCopyPad(gmaxUb, globalMaxGm[base], gmIn, gmPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t r = 0; r < chunk; ++r) {
                float gmax = gmaxUb.GetValue(r);
                int64_t rowBase = (base + r) * VLocal;
                float curSum = 0.0f;

                for (int64_t off = 0; off < VLocal; off += TILE_V) {
                    int32_t len = static_cast<int32_t>(
                        (VLocal - off < TILE_V) ? (VLocal - off) : TILE_V);
                    if (((len & 15) == 0) && (((rowBase + off) & 15) == 0)) {
                        DataCopy(bfUb, logitsGm[rowBase + off], len);
                    } else {
                        DataCopyExtParams logIn{
                            1, static_cast<uint32_t>(len * sizeof(bfloat16_t)), 0, 0, 0};
                        DataCopyPadExtParams<bfloat16_t> logPad{false, 0, 0, 0};
                        DataCopyPad(bfUb, logitsGm[rowBase + off], logIn, logPad);
                    }
                    PipeBarrier<PIPE_ALL>();

                    Cast(fUb, bfUb, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                    Adds(fUb, fUb, -gmax, len);
                    PipeBarrier<PIPE_V>();
                    Exp(fUb, fUb, len);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(redUb, fUb, workUb, len);
                    PipeBarrier<PIPE_ALL>();
                    curSum += redUb.GetValue(0);
                }

                sumOutUb.SetValue(r, curSum);
            }

            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outP{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPad(localSumGm[base], sumOutUb, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> gmaxBuf, sumOutBuf;
    TBuf<TPosition::VECCALC> bfBuf, fBuf, workBuf, redBuf;
    GlobalTensor<bfloat16_t> logitsGm;
    GlobalTensor<float> globalMaxGm, localSumGm;
    int64_t M, VLocal;
};

class VpCeFinalizeKernel {
public:
    __aicore__ inline VpCeFinalizeKernel() {}

    __aicore__ inline void Init(
        GM_ADDR targets, GM_ADDR global_max, GM_ADDR global_sum_exp,
        GM_ADDR target_logit, GM_ADDR loss_out,
        int64_t M, int64_t ignore_index) {
        this->M = M;
        this->ignoreIndex = ignore_index;

        targetsGm.SetGlobalBuffer((__gm__ int64_t*)targets, M);
        globalMaxGm.SetGlobalBuffer((__gm__ float*)global_max, M);
        globalSumGm.SetGlobalBuffer((__gm__ float*)global_sum_exp, M);
        tgtLogitGm.SetGlobalBuffer((__gm__ float*)target_logit, M);
        lossGm.SetGlobalBuffer((__gm__ float*)loss_out, M);

        pipe.InitBuffer(tgtBuf, FINAL_CHUNK * sizeof(int64_t));
        pipe.InitBuffer(maxBuf, FINAL_CHUNK * sizeof(float));
        pipe.InitBuffer(sumBuf, FINAL_CHUNK * sizeof(float));
        pipe.InitBuffer(tgtLogitBuf, FINAL_CHUNK * sizeof(float));
        pipe.InitBuffer(lnSumBuf, FINAL_CHUNK * sizeof(float));
        pipe.InitBuffer(tmpBuf, FINAL_CHUNK * sizeof(float));
        pipe.InitBuffer(lossBuf, FINAL_CHUNK * sizeof(float));
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        int64_t totalGroups = (M + 7) / 8;
        int64_t groupsPerCore = (totalGroups + coreNum - 1) / coreNum;
        int64_t mStart = coreIdx * groupsPerCore * 8;
        int64_t mEnd = mStart + groupsPerCore * 8;
        if (mEnd > M) mEnd = M;
        if (mStart >= mEnd) return;

        LocalTensor<int64_t> tgtUb = tgtBuf.Get<int64_t>();
        LocalTensor<float> maxUb = maxBuf.Get<float>();
        LocalTensor<float> sumUb = sumBuf.Get<float>();
        LocalTensor<float> tgtLogitUb = tgtLogitBuf.Get<float>();
        LocalTensor<float> lnSumUb = lnSumBuf.Get<float>();
        LocalTensor<float> tmpUb = tmpBuf.Get<float>();
        LocalTensor<float> lossUb = lossBuf.Get<float>();

        for (int64_t base = mStart; base < mEnd; base += FINAL_CHUNK) {
            int32_t chunk = static_cast<int32_t>(
                (mEnd - base < FINAL_CHUNK) ? (mEnd - base) : FINAL_CHUNK);
            int32_t vecLen = ((chunk + 7) / 8) * 8;

            // Pre-initialize padding lanes so vector Ln never sees 0 or garbage
            Duplicate(sumUb, 1.0f, vecLen);
            Duplicate(maxUb, 0.0f, vecLen);
            Duplicate(tgtLogitUb, 0.0f, vecLen);
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams tgtIn{1, static_cast<uint32_t>(chunk * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> tgtPad{false, 0, 0, 0};
            DataCopyPad(tgtUb, targetsGm[base], tgtIn, tgtPad);

            DataCopyExtParams fIn{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> fPadZero{false, 0, 0, 0.0f};
            DataCopyPadExtParams<float> fPadOne{false, 0, 0, 1.0f};
            DataCopyPad(maxUb, globalMaxGm[base], fIn, fPadZero);
            DataCopyPad(sumUb, globalSumGm[base], fIn, fPadOne);
            DataCopyPad(tgtLogitUb, tgtLogitGm[base], fIn, fPadZero);
            PipeBarrier<PIPE_ALL>();

            Ln(lnSumUb, sumUb, vecLen);
            Sub(tmpUb, maxUb, tgtLogitUb, vecLen);
            PipeBarrier<PIPE_V>();
            Add(lossUb, tmpUb, lnSumUb, vecLen);
            PipeBarrier<PIPE_ALL>();

            for (int32_t r = 0; r < chunk; ++r) {
                if (tgtUb.GetValue(r) == ignoreIndex) {
                    lossUb.SetValue(r, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams outP{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
            DataCopyPad(lossGm[base], lossUb, outP);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tgtBuf, maxBuf, sumBuf, tgtLogitBuf, lnSumBuf, tmpBuf, lossBuf;
    GlobalTensor<int64_t> targetsGm;
    GlobalTensor<float> globalMaxGm, globalSumGm, tgtLogitGm, lossGm;
    int64_t M, ignoreIndex;
};

extern "C" __global__ __aicore__ void vp_ce_max_target_kernel(
    GM_ADDR vocab_logits, GM_ADDR targets,
    GM_ADDR local_max, GM_ADDR local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index) {
    VpCeMaxTargetKernel op;
    op.Init(vocab_logits, targets, local_max, local_target_logit,
            M, V_local, vocab_start, vocab_end, ignore_index);
    op.Process();
}

extern "C" __global__ __aicore__ void vp_ce_sumexp_kernel(
    GM_ADDR vocab_logits, GM_ADDR global_max, GM_ADDR local_sum_exp,
    int64_t M, int64_t V_local) {
    VpCeSumExpKernel op;
    op.Init(vocab_logits, global_max, local_sum_exp, M, V_local);
    op.Process();
}

extern "C" __global__ __aicore__ void vp_ce_finalize_kernel(
    GM_ADDR targets, GM_ADDR global_max, GM_ADDR global_sum_exp,
    GM_ADDR target_logit, GM_ADDR loss_out,
    int64_t M, int64_t ignore_index) {
    VpCeFinalizeKernel op;
    op.Init(targets, global_max, global_sum_exp, target_logit, loss_out, M, ignore_index);
    op.Process();
}

void launch_vp_ce_max_target(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* targets,
    void* local_max, void* local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index) {
    vp_ce_max_target_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vocab_logits),
        reinterpret_cast<uint8_t*>(targets),
        reinterpret_cast<uint8_t*>(local_max),
        reinterpret_cast<uint8_t*>(local_target_logit),
        M, V_local, vocab_start, vocab_end, ignore_index);
}

void launch_vp_ce_sumexp(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* global_max, void* local_sum_exp,
    int64_t M, int64_t V_local) {
    vp_ce_sumexp_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(vocab_logits),
        reinterpret_cast<uint8_t*>(global_max),
        reinterpret_cast<uint8_t*>(local_sum_exp),
        M, V_local);
}

void launch_vp_ce_finalize(
    uint32_t blockDim, void* stream,
    void* targets, void* global_max, void* global_sum_exp,
    void* target_logit, void* loss_out,
    int64_t M, int64_t ignore_index) {
    vp_ce_finalize_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(targets),
        reinterpret_cast<uint8_t*>(global_max),
        reinterpret_cast<uint8_t*>(global_sum_exp),
        reinterpret_cast<uint8_t*>(target_logit),
        reinterpret_cast<uint8_t*>(loss_out),
        M, ignore_index);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_vp_ce_max_target(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* targets,
    void* local_max, void* local_target_logit,
    int64_t M, int64_t V_local, int64_t vocab_start, int64_t vocab_end,
    int64_t ignore_index);

void launch_vp_ce_sumexp(
    uint32_t blockDim, void* stream,
    void* vocab_logits, void* global_max, void* local_sum_exp,
    int64_t M, int64_t V_local);

void launch_vp_ce_finalize(
    uint32_t blockDim, void* stream,
    void* targets, void* global_max, void* global_sum_exp,
    void* target_logit, void* loss_out,
    int64_t M, int64_t ignore_index);

std::tuple<torch::Tensor, torch::Tensor> vp_ce_max_target_op(
    torch::Tensor vocab_logits, torch::Tensor targets,
    int64_t rank, int64_t ignore_index) {
    TORCH_CHECK(vocab_logits.dim() == 2, "vocab_logits must be 2D [M, V_local]");
    TORCH_CHECK(targets.dim() == 1, "targets must be 1D [M]");
    TORCH_CHECK(vocab_logits.size(0) == targets.size(0), "M mismatch between vocab_logits and targets");
    TORCH_CHECK(vocab_logits.scalar_type() == torch::kBFloat16, "vocab_logits must be bfloat16");
    TORCH_CHECK(targets.scalar_type() == torch::kInt64, "targets must be int64");
    TORCH_CHECK(!vocab_logits.is_cpu(), "vocab_logits must be on NPU device");
    TORCH_CHECK(vocab_logits.device() == targets.device(), "vocab_logits and targets must be on the same device");
    TORCH_CHECK(rank >= 0, "rank must be non-negative");

    int64_t M = vocab_logits.size(0);
    int64_t V_local = vocab_logits.size(1);
    auto opts = vocab_logits.options().dtype(torch::kFloat32);
    auto local_max = torch::empty({M}, opts);
    auto local_target_logit = torch::empty({M}, opts);
    if (M == 0) {
        return std::make_tuple(local_max, local_target_logit);
    }
    TORCH_CHECK(V_local > 0, "V_local must be positive when M > 0");

    auto logits_c = vocab_logits.contiguous();
    auto targets_c = targets.contiguous();
    int64_t vocab_start = rank * V_local;
    int64_t vocab_end = vocab_start + V_local;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_groups = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_groups, 40));
    launch_vp_ce_max_target(
        blockDim, stream,
        logits_c.data_ptr(), targets_c.data_ptr(),
        local_max.data_ptr(), local_target_logit.data_ptr(),
        M, V_local, vocab_start, vocab_end, ignore_index);
    return std::make_tuple(local_max, local_target_logit);
}

torch::Tensor vp_ce_sumexp_op(torch::Tensor vocab_logits, torch::Tensor global_max) {
    TORCH_CHECK(vocab_logits.dim() == 2, "vocab_logits must be 2D [M, V_local]");
    TORCH_CHECK(global_max.dim() == 1, "global_max must be 1D [M]");
    TORCH_CHECK(vocab_logits.size(0) == global_max.size(0), "M mismatch between vocab_logits and global_max");
    TORCH_CHECK(vocab_logits.scalar_type() == torch::kBFloat16, "vocab_logits must be bfloat16");
    TORCH_CHECK(global_max.scalar_type() == torch::kFloat32, "global_max must be float32");
    TORCH_CHECK(!vocab_logits.is_cpu(), "vocab_logits must be on NPU device");
    TORCH_CHECK(vocab_logits.device() == global_max.device(), "vocab_logits and global_max must be on the same device");

    int64_t M = vocab_logits.size(0);
    int64_t V_local = vocab_logits.size(1);
    auto opts = vocab_logits.options().dtype(torch::kFloat32);
    auto local_sum_exp = torch::empty({M}, opts);
    if (M == 0) {
        return local_sum_exp;
    }
    TORCH_CHECK(V_local > 0, "V_local must be positive when M > 0");

    auto logits_c = vocab_logits.contiguous();
    auto gmax_c = global_max.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_groups = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_groups, 40));
    launch_vp_ce_sumexp(
        blockDim, stream,
        logits_c.data_ptr(), gmax_c.data_ptr(), local_sum_exp.data_ptr(),
        M, V_local);
    return local_sum_exp;
}

torch::Tensor vp_ce_finalize_op(
    torch::Tensor targets, torch::Tensor global_max,
    torch::Tensor global_sum_exp, torch::Tensor target_logit,
    int64_t ignore_index) {
    TORCH_CHECK(targets.dim() == 1, "targets must be 1D [M]");
    TORCH_CHECK(global_max.dim() == 1, "global_max must be 1D [M]");
    TORCH_CHECK(global_sum_exp.dim() == 1, "global_sum_exp must be 1D [M]");
    TORCH_CHECK(target_logit.dim() == 1, "target_logit must be 1D [M]");
    int64_t M = targets.size(0);
    TORCH_CHECK(global_max.size(0) == M && global_sum_exp.size(0) == M && target_logit.size(0) == M,
                "M mismatch across finalize inputs");
    TORCH_CHECK(targets.scalar_type() == torch::kInt64, "targets must be int64");
    TORCH_CHECK(global_max.scalar_type() == torch::kFloat32, "global_max must be float32");
    TORCH_CHECK(global_sum_exp.scalar_type() == torch::kFloat32, "global_sum_exp must be float32");
    TORCH_CHECK(target_logit.scalar_type() == torch::kFloat32, "target_logit must be float32");
    TORCH_CHECK(!global_max.is_cpu(), "inputs must be on NPU device");
    TORCH_CHECK(targets.device() == global_max.device() &&
                global_sum_exp.device() == global_max.device() &&
                target_logit.device() == global_max.device(),
                "all finalize inputs must be on the same device");

    auto loss_out = torch::empty({M}, global_max.options().dtype(torch::kFloat32));
    if (M == 0) {
        return loss_out;
    }

    auto targets_c = targets.contiguous();
    auto gmax_c = global_max.contiguous();
    auto gsum_c = global_sum_exp.contiguous();
    auto tgt_logit_c = target_logit.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_groups = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_groups, 40));
    launch_vp_ce_finalize(
        blockDim, stream,
        targets_c.data_ptr(), gmax_c.data_ptr(), gsum_c.data_ptr(),
        tgt_logit_c.data_ptr(), loss_out.data_ptr(), M, ignore_index);
    return loss_out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("vp_ce_max_target", &vp_ce_max_target_op, "Vocab-Parallel CE local max and target logit");
    m.def("vp_ce_sumexp", &vp_ce_sumexp_op, "Vocab-Parallel CE local sum_exp");
    m.def("vp_ce_finalize", &vp_ce_finalize_op, "Vocab-Parallel CE finalize loss");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext


def tp4_vocab_parallel_cross_entropy(
    vocab_logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    group=None,
) -> torch.Tensor:
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank(group) if is_dist else 0
    world = dist.get_world_size(group) if is_dist else 1

    local_max, target_logit = c2a_ext.vp_ce_max_target(
        vocab_logits, targets, int(rank), int(ignore_index)
    )
    if vocab_logits.size(0) == 0:
        return local_max

    if world > 1:
        dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=group)
        dist.all_reduce(target_logit, op=dist.ReduceOp.SUM, group=group)

    sum_exp = c2a_ext.vp_ce_sumexp(vocab_logits, local_max)
    if world > 1:
        dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=group)

    return c2a_ext.vp_ce_finalize(
        targets, local_max, sum_exp, target_logit, int(ignore_index)
    )
SOL_EOF

bash build.sh
