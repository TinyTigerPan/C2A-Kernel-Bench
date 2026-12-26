#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE1 = 2048;
constexpr int32_t TILE2 = 8192;
constexpr int32_t SLOT_STRIDE = 16;  // 64-byte stride per core to eliminate cross-core store sharing
constexpr float EXP_INF_THRESH = 2135000000.0f;  // Midpoint between 254*2^23 (2130706432) and 255*2^23 (2139095040)

class GradSqSumNonFinitePart1 {
public:
    __aicore__ inline void Init(
        GM_ADDR grad_shard, GM_ADDR partial_sq, GM_ADDR partial_inf, int64_t N_shard) {
        this->N = N_shard;
        gradGm.SetGlobalBuffer((__gm__ float*)grad_shard, N_shard);
        int64_t cnum = GetBlockNum();
        partSqGm.SetGlobalBuffer((__gm__ float*)partial_sq, cnum * SLOT_STRIDE);
        partInfGm.SetGlobalBuffer((__gm__ int32_t*)partial_inf, cnum * SLOT_STRIDE);

        pipe.InitBuffer(xBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(expMaskBuf, TILE1 * sizeof(int32_t));
        pipe.InitBuffer(maskedBuf, TILE1 * sizeof(int32_t));
        pipe.InitBuffer(maskedFBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(cleanXBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(sqBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(accSqBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(maxMaskedFBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(workBuf, TILE1 * sizeof(float));
        pipe.InitBuffer(selMaskBuf, (TILE1 / 8 + 64) * sizeof(uint8_t));
        pipe.InitBuffer(redBuf, 64 * sizeof(float));
        pipe.InitBuffer(outSqBuf, 8 * sizeof(float));
        pipe.InitBuffer(outInfBuf, 8 * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();
        int64_t totalTiles = (N + TILE1 - 1) / TILE1;

        LocalTensor<float> x = xBuf.Get<float>();
        LocalTensor<int32_t> expMask32 = expMaskBuf.Get<int32_t>();
        LocalTensor<int32_t> masked32 = maskedBuf.Get<int32_t>();
        LocalTensor<float> maskedF = maskedFBuf.Get<float>();
        LocalTensor<float> cleanX = cleanXBuf.Get<float>();
        LocalTensor<float> sq = sqBuf.Get<float>();
        LocalTensor<float> accSq = accSqBuf.Get<float>();
        LocalTensor<float> maxMaskedF = maxMaskedFBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<uint8_t> selMask = selMaskBuf.Get<uint8_t>();
        LocalTensor<float> red = redBuf.Get<float>();
        LocalTensor<float> outSq = outSqBuf.Get<float>();
        LocalTensor<int32_t> outInf = outInfBuf.Get<int32_t>();

        Duplicate<int32_t>(expMask32, static_cast<int32_t>(0x7F800000), TILE1);
        Duplicate<float>(accSq, 0.0f, TILE1);
        Duplicate<float>(maxMaskedF, 0.0f, TILE1);
        Duplicate<float>(outSq, 0.0f, 8);
        Duplicate<int32_t>(outInf, 0, 8);
        PipeBarrier<PIPE_ALL>();

        LocalTensor<uint16_t> expMask16 = expMask32.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> x16 = x.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> masked16 = masked32.ReinterpretCast<uint16_t>();
        for (int64_t t = cid; t < totalTiles; t += cnum) {
            int64_t off = t * TILE1;
            int64_t cur = N - off;
            if (cur > TILE1) cur = TILE1;
            int32_t curAligned = static_cast<int32_t>(((cur + 63) / 64) * 64);

            if (cur < curAligned) {
                Duplicate<float>(x, 0.0f, curAligned);
                PipeBarrier<PIPE_ALL>();
            }
            uint8_t rightPad = static_cast<uint8_t>((8 - (cur & 7)) & 7);
            DataCopyPadExtParams<float> fPp{rightPad > 0, 0, rightPad, 0.0f};
            DataCopyExtParams fCp{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
            DataCopyPad(x, gradGm[off], fCp, fPp);
            PipeBarrier<PIPE_ALL>();

            // Exact IEEE-754 FP32 exponent extraction: (bits & 0x7F800000)
            And(masked16, x16, expMask16, curAligned * 2);
            PipeBarrier<PIPE_V>();

            // Exact integer-to-float conversion of exp * 2^23 (0..255 * 2^23 are exact in FP32)
            Cast(maskedF, masked32, RoundMode::CAST_NONE, curAligned);
            PipeBarrier<PIPE_V>();

            // Track maximum exponent across tiles for non-finite detection (exp == 255 -> NaN or +/-Inf)
            Max(maxMaskedF, maxMaskedF, maskedF, curAligned);
            CompareScalar(selMask, maskedF, EXP_INF_THRESH, CMPMODE::LT, curAligned);
            PipeBarrier<PIPE_V>();

            // Zero non-finite elements before squaring so local_sq_sum stays strictly finite/clean
            Select(cleanX, selMask, x, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, curAligned);
            PipeBarrier<PIPE_V>();

            Mul(sq, cleanX, cleanX, curAligned);
            PipeBarrier<PIPE_V>();

            Add(accSq, accSq, sq, curAligned);
            PipeBarrier<PIPE_ALL>();
        }

        ReduceSum<float>(red, accSq, work, TILE1);
        PipeBarrier<PIPE_ALL>();
        float coreSq = red.GetValue(0);

        ReduceMax<float>(red, maxMaskedF, work, TILE1, false);
        PipeBarrier<PIPE_ALL>();
        float coreMaxExp = red.GetValue(0);
        int32_t coreInf = (coreMaxExp > EXP_INF_THRESH) ? 1 : 0;

        outSq.SetValue(0, coreSq);
        outInf.SetValue(0, coreInf);
        PipeBarrier<PIPE_ALL>();

        DataCopy(partSqGm[cid * SLOT_STRIDE], outSq, 8);
        DataCopy(partInfGm[cid * SLOT_STRIDE], outInf, 8);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf, expMaskBuf, maskedBuf, maskedFBuf, cleanXBuf;
    TBuf<TPosition::VECCALC> sqBuf, accSqBuf, maxMaskedFBuf, workBuf, selMaskBuf;
    TBuf<TPosition::VECCALC> redBuf, outSqBuf, outInfBuf;
    GlobalTensor<float> gradGm, partSqGm;
    GlobalTensor<int32_t> partInfGm;
    int64_t N;
};

class GradSqSumFinalize {
public:
    __aicore__ inline void Init(
        GM_ADDR partial_sq, GM_ADDR partial_inf,
        GM_ADDR local_sq_sum, GM_ADDR local_found_inf, int32_t num_blocks) {
        this->numBlocks = num_blocks;
        int32_t totalElems = num_blocks * SLOT_STRIDE;
        partSqGm.SetGlobalBuffer((__gm__ float*)partial_sq, totalElems);
        partInfGm.SetGlobalBuffer((__gm__ int32_t*)partial_inf, totalElems);
        localSqGm.SetGlobalBuffer((__gm__ float*)local_sq_sum, 1);
        localInfGm.SetGlobalBuffer((__gm__ int32_t*)local_found_inf, 1);

        pipe.InitBuffer(pSqBuf, totalElems * sizeof(float));
        pipe.InitBuffer(pInfBuf, totalElems * sizeof(int32_t));
        pipe.InitBuffer(outSqBuf, 8 * sizeof(float));
        pipe.InitBuffer(outInfBuf, 8 * sizeof(int32_t));
    }

    __aicore__ inline void Process() {
        LocalTensor<float> pSq = pSqBuf.Get<float>();
        LocalTensor<int32_t> pInf = pInfBuf.Get<int32_t>();
        LocalTensor<float> outSq = outSqBuf.Get<float>();
        LocalTensor<int32_t> outInf = outInfBuf.Get<int32_t>();

        int32_t totalElems = numBlocks * SLOT_STRIDE;
        DataCopy(pSq, partSqGm, totalElems);
        DataCopy(pInf, partInfGm, totalElems);
        PipeBarrier<PIPE_ALL>();

        float totalSq = 0.0f;
        int32_t anyInf = 0;
        for (int32_t i = 0; i < numBlocks; ++i) {
            totalSq += pSq.GetValue(i * SLOT_STRIDE);
            if (pInf.GetValue(i * SLOT_STRIDE) != 0) {
                anyInf = 1;
            }
        }

        outSq.SetValue(0, totalSq);
        outInf.SetValue(0, anyInf);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams sCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(localSqGm, outSq, sCp);
        DataCopyPad(localInfGm, outInf, sCp);
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> pSqBuf, pInfBuf, outSqBuf, outInfBuf;
    GlobalTensor<float> partSqGm, localSqGm;
    GlobalTensor<int32_t> partInfGm, localInfGm;
    int32_t numBlocks;
};

class GradClipScaleOracle {
public:
    __aicore__ inline void Init(
        GM_ADDR grad_shard, GM_ADDR global_sq_sum, GM_ADDR global_found_inf,
        GM_ADDR grad_clipped, GM_ADDR global_norm_out, GM_ADDR found_inf_out,
        int64_t N_shard, float max_norm, float eps) {
        this->N = N_shard;
        this->maxNorm = max_norm;
        this->eps = eps;

        if (N_shard > 0) {
            gradGm.SetGlobalBuffer((__gm__ float*)grad_shard, N_shard);
            outGm.SetGlobalBuffer((__gm__ float*)grad_clipped, N_shard);
        }
        sqGm.SetGlobalBuffer((__gm__ float*)global_sq_sum, 1);
        infGm.SetGlobalBuffer((__gm__ int32_t*)global_found_inf, 1);
        gnormGm.SetGlobalBuffer((__gm__ float*)global_norm_out, 1);
        finfGm.SetGlobalBuffer((__gm__ int32_t*)found_inf_out, 1);

        pipe.InitBuffer(sqBuf, 8 * sizeof(float));
        pipe.InitBuffer(normBuf, 8 * sizeof(float));
        pipe.InitBuffer(infBuf, 8 * sizeof(int32_t));
        pipe.InitBuffer(outInfBuf, 8 * sizeof(int32_t));
        if (N_shard > 0) {
            pipe.InitBuffer(xBuf, TILE2 * sizeof(float));
        }
    }

    __aicore__ inline void Process() {
        int64_t cid = GetBlockIdx();
        int64_t cnum = GetBlockNum();

        LocalTensor<float> sq = sqBuf.Get<float>();
        LocalTensor<float> norm = normBuf.Get<float>();
        LocalTensor<int32_t> infIn = infBuf.Get<int32_t>();
        LocalTensor<int32_t> outInf = outInfBuf.Get<int32_t>();

        Duplicate<float>(sq, 0.0f, 8);
        Duplicate<int32_t>(infIn, 0, 8);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams sCp{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> fPpScalar{true, 0, 7, 0.0f};
        DataCopyPadExtParams<int32_t> iPpScalar{true, 0, 7, 0};
        DataCopyPad(sq, sqGm, sCp, fPpScalar);
        DataCopyPad(infIn, infGm, sCp, iPpScalar);
        PipeBarrier<PIPE_ALL>();

        int32_t fi = (infIn.GetValue(0) != 0) ? 1 : 0;

        Sqrt(norm, sq, 8);
        PipeBarrier<PIPE_ALL>();
        float gnorm = norm.GetValue(0);

        float clipCoef = 0.0f;
        if (fi != 0) {
            norm.ReinterpretCast<uint32_t>().SetValue(0, 0x7F800000u);
            outInf.SetValue(0, 1);
        } else {
            norm.SetValue(0, gnorm);
            outInf.SetValue(0, 0);
            float denom = gnorm + eps;
            float ratio = (denom > 0.0f) ? (maxNorm / denom) : 1.0f;
            clipCoef = (ratio < 1.0f) ? ratio : 1.0f;
        }
        PipeBarrier<PIPE_ALL>();

        if (cid == 0) {
            DataCopyPad(gnormGm, norm, sCp);
            DataCopyPad(finfGm, outInf, sCp);
            PipeBarrier<PIPE_ALL>();
        }

        if (N <= 0) {
            return;
        }

        LocalTensor<float> x = xBuf.Get<float>();
        int64_t totalTiles = (N + TILE2 - 1) / TILE2;

        if (fi != 0) {
            Duplicate<float>(x, 0.0f, TILE2);
            PipeBarrier<PIPE_ALL>();
            for (int64_t t = cid; t < totalTiles; t += cnum) {
                int64_t off = t * TILE2;
                int64_t cur = N - off;
                if (cur > TILE2) cur = TILE2;
                DataCopyExtParams fCp{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
                DataCopyPad(outGm[off], x, fCp);
            }
            PipeBarrier<PIPE_ALL>();
        } else {
            for (int64_t t = cid; t < totalTiles; t += cnum) {
                int64_t off = t * TILE2;
                int64_t cur = N - off;
                if (cur > TILE2) cur = TILE2;
                int32_t curAligned = static_cast<int32_t>(((cur + 7) / 8) * 8);
                if (cur < curAligned) {
                    Duplicate<float>(x, 0.0f, curAligned);
                    PipeBarrier<PIPE_ALL>();
                }
                uint8_t rightPad = static_cast<uint8_t>((8 - (cur & 7)) & 7);
                DataCopyPadExtParams<float> fPpTile{rightPad > 0, 0, rightPad, 0.0f};
                DataCopyExtParams fCp{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
                DataCopyPad(x, gradGm[off], fCp, fPpTile);
                PipeBarrier<PIPE_ALL>();

                Muls(x, x, clipCoef, curAligned);
                PipeBarrier<PIPE_ALL>();

                DataCopyPad(outGm[off], x, fCp);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> sqBuf, normBuf, infBuf, outInfBuf, xBuf;
    GlobalTensor<float> gradGm, outGm, sqGm, gnormGm;
    GlobalTensor<int32_t> infGm, finfGm;
    int64_t N;
    float maxNorm, eps;
};

extern "C" __global__ __aicore__ void grad_sqsum_nonfinite_part1_kernel(
    GM_ADDR grad_shard, GM_ADDR partial_sq, GM_ADDR partial_inf, int64_t N_shard) {
    GradSqSumNonFinitePart1 op;
    op.Init(grad_shard, partial_sq, partial_inf, N_shard);
    op.Process();
}

extern "C" __global__ __aicore__ void grad_sqsum_finalize_kernel(
    GM_ADDR partial_sq, GM_ADDR partial_inf,
    GM_ADDR local_sq_sum, GM_ADDR local_found_inf, int32_t num_blocks) {
    GradSqSumFinalize op;
    op.Init(partial_sq, partial_inf, local_sq_sum, local_found_inf, num_blocks);
    op.Process();
}

extern "C" __global__ __aicore__ void grad_clip_scale_kernel(
    GM_ADDR grad_shard, GM_ADDR global_sq_sum, GM_ADDR global_found_inf,
    GM_ADDR grad_clipped, GM_ADDR global_norm_out, GM_ADDR found_inf_out,
    int64_t N_shard, float max_norm, float eps) {
    GradClipScaleOracle op;
    op.Init(grad_shard, global_sq_sum, global_found_inf,
            grad_clipped, global_norm_out, found_inf_out,
            N_shard, max_norm, eps);
    op.Process();
}

void launch_grad_sqsum_nonfinite(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* partial_sq, void* partial_inf, int64_t N_shard) {
    grad_sqsum_nonfinite_part1_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard),
        reinterpret_cast<uint8_t*>(partial_sq),
        reinterpret_cast<uint8_t*>(partial_inf),
        N_shard);
}

void launch_grad_sqsum_finalize(
    void* stream,
    void* partial_sq, void* partial_inf,
    void* local_sq_sum, void* local_found_inf, int32_t num_blocks) {
    grad_sqsum_finalize_kernel<<<1, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_sq),
        reinterpret_cast<uint8_t*>(partial_inf),
        reinterpret_cast<uint8_t*>(local_sq_sum),
        reinterpret_cast<uint8_t*>(local_found_inf),
        num_blocks);
}

void launch_grad_clip_scale(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* global_sq_sum, void* global_found_inf,
    void* grad_clipped, void* global_norm_out, void* found_inf_out,
    int64_t N_shard, float max_norm, float eps) {
    grad_clip_scale_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(grad_shard),
        reinterpret_cast<uint8_t*>(global_sq_sum),
        reinterpret_cast<uint8_t*>(global_found_inf),
        reinterpret_cast<uint8_t*>(grad_clipped),
        reinterpret_cast<uint8_t*>(global_norm_out),
        reinterpret_cast<uint8_t*>(found_inf_out),
        N_shard, max_norm, eps);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_grad_sqsum_nonfinite(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* partial_sq, void* partial_inf, int64_t N_shard);

void launch_grad_sqsum_finalize(
    void* stream,
    void* partial_sq, void* partial_inf,
    void* local_sq_sum, void* local_found_inf, int32_t num_blocks);

void launch_grad_clip_scale(
    uint32_t blockDim, void* stream,
    void* grad_shard, void* global_sq_sum, void* global_found_inf,
    void* grad_clipped, void* global_norm_out, void* found_inf_out,
    int64_t N_shard, float max_norm, float eps);

std::tuple<torch::Tensor, torch::Tensor> grad_sqsum_nonfinite_op(torch::Tensor grad_shard) {
    TORCH_CHECK(grad_shard.device().type() == c10::DeviceType::PrivateUse1, "grad_shard must be an NPU tensor");
    TORCH_CHECK(grad_shard.scalar_type() == torch::kFloat32, "grad_shard must have dtype float32");
    TORCH_CHECK(grad_shard.dim() == 1, "grad_shard must be 1D");
    TORCH_CHECK(grad_shard.is_contiguous(), "grad_shard must be contiguous");

    auto opts_f = grad_shard.options().dtype(torch::kFloat32);
    auto opts_i = grad_shard.options().dtype(torch::kInt32);
    int64_t N_shard = grad_shard.numel();
    if (N_shard == 0) {
        return {torch::zeros({1}, opts_f), torch::zeros({1}, opts_i)};
    }

    int64_t tiles = (N_shard + 2047) / 2048;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));

    auto partial_sq = torch::empty({static_cast<int64_t>(blockDim) * 16}, opts_f);
    auto partial_inf = torch::empty({static_cast<int64_t>(blockDim) * 16}, opts_i);
    auto local_sq_sum = torch::empty({1}, opts_f);
    auto local_found_inf = torch::empty({1}, opts_i);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_grad_sqsum_nonfinite(
        blockDim, stream,
        grad_shard.data_ptr(), partial_sq.data_ptr(), partial_inf.data_ptr(), N_shard);
    launch_grad_sqsum_finalize(
        stream,
        partial_sq.data_ptr(), partial_inf.data_ptr(),
        local_sq_sum.data_ptr(), local_found_inf.data_ptr(),
        static_cast<int32_t>(blockDim));
    return {local_sq_sum, local_found_inf};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> grad_clip_scale_op(
    torch::Tensor grad_shard,
    torch::Tensor global_sq_sum,
    torch::Tensor global_found_inf,
    double max_norm,
    double eps) {
    TORCH_CHECK(grad_shard.device().type() == c10::DeviceType::PrivateUse1, "grad_shard must be an NPU tensor");
    TORCH_CHECK(global_sq_sum.device() == grad_shard.device(), "global_sq_sum must be on same NPU device");
    TORCH_CHECK(global_found_inf.device() == grad_shard.device(), "global_found_inf must be on same NPU device");
    TORCH_CHECK(grad_shard.scalar_type() == torch::kFloat32, "grad_shard must have dtype float32");
    TORCH_CHECK(grad_shard.dim() == 1 && grad_shard.is_contiguous(), "grad_shard must be 1D contiguous");
    TORCH_CHECK(global_sq_sum.scalar_type() == torch::kFloat32 && global_sq_sum.numel() == 1 && global_sq_sum.is_contiguous(),
                "global_sq_sum must be contiguous float32 [1]");
    TORCH_CHECK(global_found_inf.scalar_type() == torch::kInt32 && global_found_inf.numel() == 1 && global_found_inf.is_contiguous(),
                "global_found_inf must be contiguous int32 [1]");
    TORCH_CHECK(max_norm >= 0.0, "max_norm must be >= 0");
    TORCH_CHECK(eps >= 0.0, "eps must be >= 0");

    auto opts_f = grad_shard.options().dtype(torch::kFloat32);
    auto opts_i = grad_shard.options().dtype(torch::kInt32);
    int64_t N_shard = grad_shard.numel();

    auto grad_clipped = torch::empty({N_shard}, opts_f);
    auto global_norm_out = torch::empty({1}, opts_f);
    auto found_inf_out = torch::empty({1}, opts_i);

    int64_t tiles = (N_shard > 0) ? ((N_shard + 8191) / 8192) : 1;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(tiles, 40));

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_grad_clip_scale(
        blockDim, stream,
        (N_shard > 0) ? grad_shard.data_ptr() : nullptr,
        global_sq_sum.data_ptr(),
        global_found_inf.data_ptr(),
        (N_shard > 0) ? grad_clipped.data_ptr() : nullptr,
        global_norm_out.data_ptr(),
        found_inf_out.data_ptr(),
        N_shard,
        static_cast<float>(max_norm),
        static_cast<float>(eps));
    return {grad_clipped, global_norm_out, found_inf_out};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("grad_sqsum_nonfinite", &grad_sqsum_nonfinite_op, "Pass 1: fused local sq_sum + non-finite check");
    m.def("grad_clip_scale", &grad_clip_scale_op, "Pass 2: fused global norm + clip scaling");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext

def dp4_grad_clip_global_norm(
    grad_shard: torch.Tensor,
    max_norm: float = 1.0,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_contig = grad_shard.contiguous()
    sq_sum, found_inf = c2a_ext.grad_sqsum_nonfinite(g_contig)
    dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(found_inf, op=dist.ReduceOp.MAX, group=group)
    return c2a_ext.grad_clip_scale(g_contig, sq_sum, found_inf, float(max_norm), float(eps))
SOL_EOF

bash build.sh
