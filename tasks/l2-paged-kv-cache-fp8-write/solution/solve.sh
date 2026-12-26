#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

// Clean Ascend C Oracle for Paged KV-Cache Dynamic Per-Head INT8 Quantization & Scatter Write.
// Loads slot_mapping into UB via DataCopyPad (guaranteed GM coherency on Ascend 910B3),
// processes all Hk heads per token in UB, and scatters quantized INT8 vectors + FP32 scales.
constexpr int32_t SLOT_CHUNK = 256;
constexpr int32_t MAX_HD = 4096;  // supports up to Hk*D <= 4096 (e.g. 8*256=2048)
constexpr int32_t MAX_HK = 64;

class PagedKvCacheInt8Oracle {
public:
    __aicore__ inline PagedKvCacheInt8Oracle() {}

    __aicore__ inline void Init(
        GM_ADDR key, GM_ADDR value,
        GM_ADDR k_cache, GM_ADDR v_cache,
        GM_ADDR k_scale, GM_ADDR v_scale,
        GM_ADDR slot_mapping,
        int64_t T, int64_t Hk, int64_t D, int64_t BlockSize) {
        this->T = T;
        this->Hk = Hk;
        this->D = D;
        this->BlockSize = BlockSize;
        this->HD = Hk * D;

        keyGm.SetGlobalBuffer((__gm__ bfloat16_t*)key, T * HD);
        valGm.SetGlobalBuffer((__gm__ bfloat16_t*)value, T * HD);
        kCacheGm.SetGlobalBuffer((__gm__ int8_t*)k_cache);
        vCacheGm.SetGlobalBuffer((__gm__ int8_t*)v_cache);
        kScaleGm.SetGlobalBuffer((__gm__ float*)k_scale);
        vScaleGm.SetGlobalBuffer((__gm__ float*)v_scale);
        slotGm.SetGlobalBuffer((__gm__ int64_t*)slot_mapping, T);

        pipe.InitBuffer(slotBuf, SLOT_CHUNK * sizeof(int64_t));
        pipe.InitBuffer(bfBuf, MAX_HD * sizeof(bfloat16_t));
        pipe.InitBuffer(fBuf, MAX_HD * sizeof(float));
        pipe.InitBuffer(absBuf, MAX_HD * sizeof(float));
        pipe.InitBuffer(i32Buf, MAX_HD * sizeof(int32_t));
        pipe.InitBuffer(hBuf, MAX_HD * sizeof(half));
        pipe.InitBuffer(i8Buf, MAX_HD * sizeof(int8_t));
        pipe.InitBuffer(workBuf, MAX_HD * sizeof(float));
        pipe.InitBuffer(maxBuf, 64 * sizeof(float));
        pipe.InitBuffer(scBuf, MAX_HK * sizeof(float));
    }

    __aicore__ inline void QuantizeAndStore(
        GlobalTensor<bfloat16_t>& srcGm,
        GlobalTensor<int8_t>& dstCacheGm,
        GlobalTensor<float>& dstScaleGm,
        int64_t t, int64_t slot,
        LocalTensor<bfloat16_t>& bfUb,
        LocalTensor<float>& fUb,
        LocalTensor<float>& absUb,
        LocalTensor<int32_t>& i32Ub,
        LocalTensor<half>& hUb,
        LocalTensor<int8_t>& i8Ub,
        LocalTensor<float>& workUb,
        LocalTensor<float>& maxUb,
        LocalTensor<float>& scUb) {
        int32_t hd32 = static_cast<int32_t>(HD);
        int32_t d32 = static_cast<int32_t>(D);

        // Load all Hk heads for token t in one burst
        DataCopyExtParams copyIn{1, static_cast<uint32_t>(hd32 * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padIn{false, 0, 0, 0};
        DataCopyPad(bfUb, srcGm[t * HD], copyIn, padIn);
        PipeBarrier<PIPE_ALL>();

        Cast(fUb, bfUb, RoundMode::CAST_NONE, hd32);
        PipeBarrier<PIPE_V>();
        Abs(absUb, fUb, hd32);
        PipeBarrier<PIPE_V>();

        for (int64_t h = 0; h < Hk; ++h) {
            int32_t hOff = static_cast<int32_t>(h * D);
            ReduceMax<float>(maxUb, absUb[hOff], workUb, d32, false);
            PipeBarrier<PIPE_ALL>();
            float amax = maxUb.GetValue(0);
            float sc = ((amax > 1e-6f) ? amax : 1e-6f) / 127.0f;
            float invSc = 1.0f / sc;
            scUb.SetValue(static_cast<int32_t>(h), sc);
            PipeBarrier<PIPE_ALL>();

            Muls(fUb[hOff], fUb[hOff], invSc, d32);
            PipeBarrier<PIPE_V>();
            Mins(fUb[hOff], fUb[hOff], 127.0f, d32);
            PipeBarrier<PIPE_V>();
            Maxs(fUb[hOff], fUb[hOff], -127.0f, d32);
            PipeBarrier<PIPE_V>();
        }

        // Exact FP32 round-to-even -> INT32 -> FP32 -> FP16 -> INT8 (all integers in [-127, 127] are exact in FP16)
        Cast(i32Ub, fUb, RoundMode::CAST_RINT, hd32);
        PipeBarrier<PIPE_V>();
        Cast(fUb, i32Ub, RoundMode::CAST_NONE, hd32);
        PipeBarrier<PIPE_V>();
        Cast(hUb, fUb, RoundMode::CAST_NONE, hd32);
        PipeBarrier<PIPE_V>();
        Cast(i8Ub, hUb, RoundMode::CAST_RINT, hd32);
        PipeBarrier<PIPE_ALL>();

        // Scatter-write quantized [Hk, D] int8 and [Hk] fp32 scales to slot
        DataCopyExtParams copyOutQ{1, static_cast<uint32_t>(hd32 * sizeof(int8_t)), 0, 0, 0};
        DataCopyPad(dstCacheGm[slot * HD], i8Ub, copyOutQ);

        DataCopyExtParams copyOutS{1, static_cast<uint32_t>(Hk * sizeof(float)), 0, 0, 0};
        DataCopyPad(dstScaleGm[slot * Hk], scUb, copyOutS);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        int64_t coreIdx = GetBlockIdx();
        int64_t coreNum = GetBlockNum();

        int64_t tokPerCore = (T + coreNum - 1) / coreNum;
        int64_t tStart = coreIdx * tokPerCore;
        int64_t tEnd = tStart + tokPerCore;
        if (tEnd > T) tEnd = T;
        if (tStart >= tEnd) return;

        LocalTensor<int64_t> slotUb = slotBuf.Get<int64_t>();
        LocalTensor<bfloat16_t> bfUb = bfBuf.Get<bfloat16_t>();
        LocalTensor<float> fUb = fBuf.Get<float>();
        LocalTensor<float> absUb = absBuf.Get<float>();
        LocalTensor<int32_t> i32Ub = i32Buf.Get<int32_t>();
        LocalTensor<half> hUb = hBuf.Get<half>();
        LocalTensor<int8_t> i8Ub = i8Buf.Get<int8_t>();
        LocalTensor<float> workUb = workBuf.Get<float>();
        LocalTensor<float> maxUb = maxBuf.Get<float>();
        LocalTensor<float> scUb = scBuf.Get<float>();

        for (int64_t base = tStart; base < tEnd; base += SLOT_CHUNK) {
            int32_t chunk = static_cast<int32_t>((tEnd - base < SLOT_CHUNK) ? (tEnd - base) : SLOT_CHUNK);
            // Load slot_mapping into UB via DataCopyPad (never stale GM GetValue)
            DataCopyExtParams slotParams{1, static_cast<uint32_t>(chunk * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> slotPad{false, 0, 0, 0};
            DataCopyPad(slotUb, slotGm[base], slotParams, slotPad);
            PipeBarrier<PIPE_ALL>();

            for (int32_t i = 0; i < chunk; ++i) {
                int64_t slot = slotUb.GetValue(i);
                if (slot < 0) continue;
                int64_t t = base + i;
                QuantizeAndStore(keyGm, kCacheGm, kScaleGm, t, slot,
                                 bfUb, fUb, absUb, i32Ub, hUb, i8Ub, workUb, maxUb, scUb);
                QuantizeAndStore(valGm, vCacheGm, vScaleGm, t, slot,
                                 bfUb, fUb, absUb, i32Ub, hUb, i8Ub, workUb, maxUb, scUb);
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> slotBuf, bfBuf, fBuf, absBuf, i32Buf, hBuf, i8Buf, workBuf, maxBuf, scBuf;
    GlobalTensor<bfloat16_t> keyGm, valGm;
    GlobalTensor<int8_t> kCacheGm, vCacheGm;
    GlobalTensor<float> kScaleGm, vScaleGm;
    GlobalTensor<int64_t> slotGm;
    int64_t T, Hk, D, BlockSize, HD;
};

extern "C" __global__ __aicore__ void paged_kv_cache_int8_write_kernel(
    GM_ADDR key, GM_ADDR value,
    GM_ADDR k_cache, GM_ADDR v_cache,
    GM_ADDR k_scale, GM_ADDR v_scale,
    GM_ADDR slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize) {
    PagedKvCacheInt8Oracle op;
    op.Init(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping, T, Hk, D, BlockSize);
    op.Process();
}

void launch_paged_kv_cache_int8_write(
    uint32_t blockDim, void* stream,
    void* key, void* value,
    void* k_cache, void* v_cache,
    void* k_scale, void* v_scale,
    void* slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize) {
    paged_kv_cache_int8_write_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(key), reinterpret_cast<uint8_t*>(value),
        reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(v_cache),
        reinterpret_cast<uint8_t*>(k_scale), reinterpret_cast<uint8_t*>(v_scale),
        reinterpret_cast<uint8_t*>(slot_mapping),
        T, Hk, D, BlockSize);
}
KERNEL_EOF

cat << 'BIND_EOF' > csrc/binding.cpp
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_paged_kv_cache_int8_write(
    uint32_t blockDim, void* stream,
    void* key, void* value,
    void* k_cache, void* v_cache,
    void* k_scale, void* v_scale,
    void* slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> paged_kv_cache_int8_write_op(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor slot_mapping) {
    TORCH_CHECK(key.dim() == 3 && value.dim() == 3, "key and value must be 3D [T, Hk, D]");
    TORCH_CHECK(key.sizes() == value.sizes(), "key and value shapes must match");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4, "k_cache and v_cache must be 4D");
    TORCH_CHECK(k_scale.dim() == 3 && v_scale.dim() == 3, "k_scale and v_scale must be 3D");
    TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == key.size(0), "slot_mapping must be 1D [T]");
    int64_t T = key.size(0);
    int64_t Hk = key.size(1);
    int64_t D = key.size(2);
    int64_t BlockSize = k_cache.size(1);
    TORCH_CHECK(Hk <= 64 && Hk * D <= 4096 && D % 16 == 0,
                "Unsupported dimensions: require Hk <= 64, Hk * D <= 4096, and D % 16 == 0");
    if (T == 0 || Hk == 0 || D == 0) {
        return std::make_tuple(k_cache, v_cache, k_scale, v_scale);
    }
    auto key_c = key.contiguous();
    auto val_c = value.contiguous();
    auto sm_c = slot_mapping.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(T, 40));
    launch_paged_kv_cache_int8_write(
        blockDim, stream,
        key_c.data_ptr(), val_c.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(),
        k_scale.data_ptr(), v_scale.data_ptr(),
        sm_c.data_ptr(),
        T, Hk, D, BlockSize);
    return std::make_tuple(k_cache, v_cache, k_scale, v_scale);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("paged_kv_cache_int8_write", &paged_kv_cache_int8_write_op, "Ascend C Paged KV-Cache INT8 Write");
}
BIND_EOF

cat << 'SOL_EOF' > solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def paged_kv_cache_int8_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return c2a_ext.paged_kv_cache_int8_write(
        key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping
    )
SOL_EOF

bash build.sh
python3 dev_bench.py
