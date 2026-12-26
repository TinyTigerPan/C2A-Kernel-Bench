#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

constexpr int32_t TILE_H = 512;
constexpr int32_t MAX_CACHE_H = 8192;

class AddRmsNormInt8QuantOracle {
public:
    __aicore__ inline AddRmsNormInt8QuantOracle() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
        GM_ADDR q_out, GM_ADDR scale_out, GM_ADDR x_res_out,
        int64_t M, int64_t H, float eps) {
        int64_t total = M * H;
        xGm.SetGlobalBuffer((__gm__ bfloat16_t*)x, total);
        resGm.SetGlobalBuffer((__gm__ bfloat16_t*)residual, total);
        wGm.SetGlobalBuffer((__gm__ bfloat16_t*)weight, H);
        qGm.SetGlobalBuffer((__gm__ int8_t*)q_out, total);
        scaleGm.SetGlobalBuffer((__gm__ float*)scale_out, M);
        xResGm.SetGlobalBuffer((__gm__ bfloat16_t*)x_res_out, total);
        this->M = M;
        this->H = H;
        this->eps = eps;

        pipe.InitBuffer(bf0Buf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(bf1Buf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(bfOutBuf, TILE_H * sizeof(bfloat16_t));
        pipe.InitBuffer(f0Buf, TILE_H * sizeof(float));
        pipe.InitBuffer(f1Buf, TILE_H * sizeof(float));
        pipe.InitBuffer(workBuf, TILE_H * sizeof(float));
        pipe.InitBuffer(i32Buf, TILE_H * sizeof(int32_t));
        pipe.InitBuffer(h16Buf, TILE_H * sizeof(half));
        pipe.InitBuffer(i8Buf, TILE_H * sizeof(int8_t));
        pipe.InitBuffer(scBuf, 8 * sizeof(float));
        pipe.InitBuffer(yRowBuf, MAX_CACHE_H * sizeof(float));
        pipe.InitBuffer(wRowBuf, MAX_CACHE_H * sizeof(float));
    }

    __aicore__ inline void LoadBf16(
        LocalTensor<bfloat16_t>& dst, const GlobalTensor<bfloat16_t>& src,
        int64_t offset, int32_t len) {
        if ((len & 15) == 0 && (offset & 15) == 0) {
            DataCopy(dst, src[offset], len);
        } else {
            DataCopyExtParams ext{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, bfloat16_t{}};
            DataCopyPad(dst, src[offset], ext, pad);
        }
    }

    __aicore__ inline void StoreBf16(
        const GlobalTensor<bfloat16_t>& dst, const LocalTensor<bfloat16_t>& src,
        int64_t offset, int32_t len) {
        if ((len & 15) == 0 && (offset & 15) == 0) {
            DataCopy(dst[offset], src, len);
        } else {
            DataCopyExtParams ext{1, static_cast<uint32_t>(len * 2), 0, 0, 0};
            DataCopyPad(dst[offset], src, ext);
        }
    }

    __aicore__ inline void StoreInt8(
        const GlobalTensor<int8_t>& dst, const LocalTensor<int8_t>& src,
        int64_t offset, int32_t len) {
        if ((len & 31) == 0 && (offset & 31) == 0) {
            DataCopy(dst[offset], src, len);
        } else {
            DataCopyExtParams ext{1, static_cast<uint32_t>(len), 0, 0, 0};
            DataCopyPad(dst[offset], src, ext);
        }
    }

    __aicore__ inline float ComputeRmsInv(
        float sumSq, float invH,
        LocalTensor<float>& f0, LocalTensor<float>& f1) {
        float meanSqEps = sumSq * invH + eps;
        Duplicate(f0, meanSqEps, 8);
        PipeBarrier<PIPE_V>();
        Rsqrt(f1, f0, 8);
        PipeBarrier<PIPE_ALL>();
        float rmsInv = f1.GetValue(0);
        // 1 Newton-Raphson refinement step for full FP32 precision
        rmsInv = rmsInv * (1.5f - 0.5f * meanSqEps * rmsInv * rmsInv);
        PipeBarrier<PIPE_ALL>();
        return rmsInv;
    }

    __aicore__ inline void QuantizeAndStoreTile(
        LocalTensor<float>& yTile, float invScale, int64_t gmOffset, int32_t len,
        LocalTensor<float>& f0, LocalTensor<int32_t>& i32,
        LocalTensor<half>& h16, LocalTensor<int8_t>& i8) {
        Muls(f0, yTile, invScale, len);
        PipeBarrier<PIPE_V>();
        Mins(f0, f0, 127.0f, len);
        PipeBarrier<PIPE_V>();
        Maxs(f0, f0, -127.0f, len);
        PipeBarrier<PIPE_V>();
        Cast(i32, f0, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_V>();
        Cast(f0, i32, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(h16, f0, RoundMode::CAST_NONE, len);
        PipeBarrier<PIPE_V>();
        Cast(i8, h16, RoundMode::CAST_RINT, len);
        PipeBarrier<PIPE_ALL>();
        StoreInt8(qGm, i8, gmOffset, len);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        // Contiguous 8-row-aligned partitioning eliminates 32B scaleGm false sharing
        int64_t totalGroups = (M + 7) / 8;
        int64_t baseG = totalGroups / coreNum;
        int64_t remG = totalGroups % coreNum;
        int64_t gStart = coreIdx * baseG + (coreIdx < remG ? coreIdx : remG);
        int64_t gCount = baseG + (coreIdx < remG ? 1 : 0);
        int64_t rowStart = gStart * 8;
        int64_t rowEnd = rowStart + gCount * 8;
        if (rowEnd > M) rowEnd = M;
        if (rowStart >= rowEnd) return;

        LocalTensor<bfloat16_t> bf0 = bf0Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bf1 = bf1Buf.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> bfOut = bfOutBuf.Get<bfloat16_t>();
        LocalTensor<float> f0 = f0Buf.Get<float>();
        LocalTensor<float> f1 = f1Buf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<int32_t> i32 = i32Buf.Get<int32_t>();
        LocalTensor<half> h16 = h16Buf.Get<half>();
        LocalTensor<int8_t> i8 = i8Buf.Get<int8_t>();
        LocalTensor<float> sc = scBuf.Get<float>();
        LocalTensor<float> yRow = yRowBuf.Get<float>();
        LocalTensor<float> wRow = wRowBuf.Get<float>();

        float invH = 1.0f / static_cast<float>(H);
        DataCopyExtParams cp1f{1, 4, 0, 0, 0};

        if (H <= MAX_CACHE_H) {
            // Fast UB-cached path: preload weight [H] once per AI Core
            for (int64_t off = 0; off < H; off += TILE_H) {
                int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                LoadBf16(bf0, wGm, off, len);
                PipeBarrier<PIPE_ALL>();
                Cast(wRow[off], bf0, RoundMode::CAST_NONE, len);
                PipeBarrier<PIPE_V>();
            }

            for (int64_t row = rowStart; row < rowEnd; ++row) {
                int64_t rowBase = row * H;

                // Pass 1: x_res = bf16(x + residual), write x_res, keep exact bf16-rounded FP32 in yRow, sum squares
                float sumSq = 0.0f;
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    LoadBf16(bf0, xGm, rowBase + off, len);
                    LoadBf16(bf1, resGm, rowBase + off, len);
                    PipeBarrier<PIPE_ALL>();

                    Cast(f0, bf0, RoundMode::CAST_NONE, len);
                    Cast(f1, bf1, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();

                    Add(f0, f0, f1, len);
                    PipeBarrier<PIPE_V>();

                    Cast(bfOut, f0, RoundMode::CAST_RINT, len);
                    PipeBarrier<PIPE_ALL>();
                    StoreBf16(xResGm, bfOut, rowBase + off, len);

                    Cast(yRow[off], bfOut, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();

                    Mul(f1, yRow[off], yRow[off], len);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f0, f1, work, len);
                    PipeBarrier<PIPE_ALL>();
                    sumSq += f0.GetValue(0);
                    PipeBarrier<PIPE_ALL>();
                }

                float rmsInv = ComputeRmsInv(sumSq, invH, f0, f1);

                // Pass 2: y = x_res * rmsInv * weight in UB, track row absmax
                float rowMax = 0.0f;
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    Muls(f0, yRow[off], rmsInv, len);
                    PipeBarrier<PIPE_V>();
                    Mul(yRow[off], f0, wRow[off], len);
                    PipeBarrier<PIPE_V>();
                    Abs(f1, yRow[off], len);
                    PipeBarrier<PIPE_V>();
                    ReduceMax<float>(f0, f1, work, len, false);
                    PipeBarrier<PIPE_ALL>();
                    float tMax = f0.GetValue(0);
                    if (tMax > rowMax) rowMax = tMax;
                    PipeBarrier<PIPE_ALL>();
                }

                float clampedMax = (rowMax < 1e-6f) ? 1e-6f : rowMax;
                float scale = clampedMax / 127.0f;
                float invScale = 127.0f / clampedMax;

                sc.SetValue(0, scale);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(scaleGm[row], sc, cp1f);
                PipeBarrier<PIPE_ALL>();

                // Pass 3: quantize yRow to int8 and write to GM
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    LocalTensor<float> ySlice = yRow[off];
                    QuantizeAndStoreTile(ySlice, invScale, rowBase + off, len, f0, i32, h16, i8);
                }
            }
        } else {
            // Tiled streaming fallback for arbitrary H > MAX_CACHE_H (zero UB overflow)
            for (int64_t row = rowStart; row < rowEnd; ++row) {
                int64_t rowBase = row * H;

                // Pass 1: x_res = bf16(x + residual), write x_res, accumulate sum_sq
                float sumSq = 0.0f;
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    LoadBf16(bf0, xGm, rowBase + off, len);
                    LoadBf16(bf1, resGm, rowBase + off, len);
                    PipeBarrier<PIPE_ALL>();

                    Cast(f0, bf0, RoundMode::CAST_NONE, len);
                    Cast(f1, bf1, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();

                    Add(f0, f0, f1, len);
                    PipeBarrier<PIPE_V>();

                    Cast(bfOut, f0, RoundMode::CAST_RINT, len);
                    PipeBarrier<PIPE_ALL>();
                    StoreBf16(xResGm, bfOut, rowBase + off, len);

                    Cast(f0, bfOut, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();
                    Mul(f1, f0, f0, len);
                    PipeBarrier<PIPE_V>();
                    ReduceSum<float>(f0, f1, work, len);
                    PipeBarrier<PIPE_ALL>();
                    sumSq += f0.GetValue(0);
                    PipeBarrier<PIPE_ALL>();
                }

                float rmsInv = ComputeRmsInv(sumSq, invH, f0, f1);

                // Pass 2: re-read x_res & weight tiles, compute row absmax
                float rowMax = 0.0f;
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    LoadBf16(bf0, xResGm, rowBase + off, len);
                    LoadBf16(bf1, wGm, off, len);
                    PipeBarrier<PIPE_ALL>();

                    Cast(f0, bf0, RoundMode::CAST_NONE, len);
                    Cast(f1, bf1, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();

                    Muls(f0, f0, rmsInv, len);
                    PipeBarrier<PIPE_V>();
                    Mul(f0, f0, f1, len);
                    PipeBarrier<PIPE_V>();
                    Abs(f1, f0, len);
                    PipeBarrier<PIPE_V>();
                    ReduceMax<float>(f0, f1, work, len, false);
                    PipeBarrier<PIPE_ALL>();
                    float tMax = f0.GetValue(0);
                    if (tMax > rowMax) rowMax = tMax;
                    PipeBarrier<PIPE_ALL>();
                }

                float clampedMax = (rowMax < 1e-6f) ? 1e-6f : rowMax;
                float scale = clampedMax / 127.0f;
                float invScale = 127.0f / clampedMax;

                sc.SetValue(0, scale);
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(scaleGm[row], sc, cp1f);
                PipeBarrier<PIPE_ALL>();

                // Pass 3: re-read x_res & weight tiles, quantize to int8
                for (int64_t off = 0; off < H; off += TILE_H) {
                    int32_t len = static_cast<int32_t>((H - off < TILE_H) ? (H - off) : TILE_H);
                    LoadBf16(bf0, xResGm, rowBase + off, len);
                    LoadBf16(bf1, wGm, off, len);
                    PipeBarrier<PIPE_ALL>();

                    Cast(f0, bf0, RoundMode::CAST_NONE, len);
                    Cast(f1, bf1, RoundMode::CAST_NONE, len);
                    PipeBarrier<PIPE_V>();

                    Muls(f0, f0, rmsInv, len);
                    PipeBarrier<PIPE_V>();
                    Mul(f1, f0, f1, len);
                    PipeBarrier<PIPE_V>();
                    QuantizeAndStoreTile(f1, invScale, rowBase + off, len, f0, i32, h16, i8);
                }
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf0Buf, bf1Buf, bfOutBuf;
    TBuf<TPosition::VECCALC> f0Buf, f1Buf, workBuf;
    TBuf<TPosition::VECCALC> i32Buf, h16Buf, i8Buf, scBuf;
    TBuf<TPosition::VECCALC> yRowBuf, wRowBuf;
    GlobalTensor<bfloat16_t> xGm, resGm, wGm, xResGm;
    GlobalTensor<int8_t> qGm;
    GlobalTensor<float> scaleGm;
    int64_t M, H;
    float eps;
};

extern "C" __global__ __aicore__ void add_rmsnorm_int8_quant_kernel(
    GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR q_out, GM_ADDR scale_out, GM_ADDR x_res_out,
    int64_t M, int64_t H, float eps) {
    AddRmsNormInt8QuantOracle op;
    op.Init(x, residual, weight, q_out, scale_out, x_res_out, M, H, eps);
    op.Process();
}

void launch_add_rmsnorm_int8_quant(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps) {
    add_rmsnorm_int8_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(residual),
        reinterpret_cast<uint8_t*>(weight), reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(scale_out), reinterpret_cast<uint8_t*>(x_res_out),
        M, H, eps);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>

void launch_add_rmsnorm_int8_quant(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> add_rmsnorm_int8_quant_op(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps) {
    TORCH_CHECK(x.dim() == 2, "x must be 2D [M, H], got dim=", x.dim());
    TORCH_CHECK(residual.dim() == 2, "residual must be 2D [M, H], got dim=", residual.dim());
    TORCH_CHECK(weight.dim() == 1, "weight must be 1D [H], got dim=", weight.dim());
    TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual shapes must match");
    TORCH_CHECK(weight.size(0) == x.size(1), "weight size must match x.size(1)");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(residual.scalar_type() == torch::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(weight.scalar_type() == torch::kBFloat16, "weight must be bfloat16");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(residual.is_contiguous(), "residual must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(!x.is_cpu(), "x must be on NPU device");
    TORCH_CHECK(x.device() == residual.device() && x.device() == weight.device(),
                "x, residual, and weight must be on the same device");
    TORCH_CHECK(std::isfinite(eps) && eps >= 0.0, "eps must be finite and non-negative");

    int64_t M = x.size(0);
    int64_t H = x.size(1);
    auto q_out = torch::empty({M, H}, x.options().dtype(torch::kInt8));
    auto scale_out = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto x_res_out = torch::empty_like(x);
    if (M == 0 || H == 0) {
        return std::make_tuple(q_out, scale_out, x_res_out);
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = 1;
    if ((H & 31) == 0) {
        int64_t groups8 = (M + 7) / 8;
        blockDim = static_cast<uint32_t>(std::min<int64_t>(groups8, 40));
    }
    launch_add_rmsnorm_int8_quant(
        blockDim, stream,
        x.data_ptr(), residual.data_ptr(), weight.data_ptr(),
        q_out.data_ptr(), scale_out.data_ptr(), x_res_out.data_ptr(),
        M, H, static_cast<float>(eps));
    return std::make_tuple(q_out, scale_out, x_res_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("add_rmsnorm_int8_quant", &add_rmsnorm_int8_quant_op,
          "Fused Residual-Add + RMSNorm + Dynamic Per-Row INT8 Quantization");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import c2a_ext


def tp4_layernorm_allgather_quant(
    x_local: torch.Tensor,
    residual_local: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M_local = x_local.size(0)
    H = x_local.size(1)
    dev = x_local.device
    world = dist.get_world_size(group) if dist.is_initialized() else 1
    if M_local == 0:
        return (
            torch.empty((0, H), dtype=torch.int8, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
            torch.empty((0, H), dtype=torch.bfloat16, device=dev),
        )

    q_local, scale_local, x_res_local = c2a_ext.add_rmsnorm_int8_quant(
        x_local.contiguous(),
        residual_local.contiguous(),
        weight.contiguous(),
        float(eps),
    )

    if world == 1:
        return q_local, scale_local, x_res_local

    q_full = torch.empty((world * M_local, H), dtype=torch.int8, device=dev)
    scale_full = torch.empty((world * M_local,), dtype=torch.float32, device=dev)
    dist.all_gather_into_tensor(q_full, q_local, group=group)
    dist.all_gather_into_tensor(scale_full, scale_local, group=group)
    return q_full, scale_full, x_res_local
SOL_EOF

bash build.sh
