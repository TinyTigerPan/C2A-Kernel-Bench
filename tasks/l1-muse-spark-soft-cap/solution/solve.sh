#!/usr/bin/env bash
set -euo pipefail
cd /workspace

cat << 'KERNEL_EOF' > /workspace/csrc/kernel.cpp
#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_ELEMS = 4096;

template <typename InT>
class SoftCapKernel {
public:
    __aicore__ inline SoftCapKernel() {}

    __aicore__ inline void Init(GM_ADDR out_gm, GM_ADDR in_gm, int64_t total_elems,
                                float multiplier, float soft_cap_temp, uint32_t block_num) {
        this->soft_cap_temp = soft_cap_temp;
        this->scale_in = multiplier / soft_cap_temp;

        int64_t core_id = GetBlockIdx();
        constexpr int64_t ALIGN = 16; // 32B for fp16/bf16, 64B for fp32
        int64_t total_chunks = (total_elems + ALIGN - 1) / ALIGN;
        int64_t chunks_per_core = (total_chunks + block_num - 1) / block_num;
        int64_t start_elem = core_id * chunks_per_core * ALIGN;
        int64_t end_elem = start_elem + chunks_per_core * ALIGN;
        if (end_elem > total_elems) end_elem = total_elems;
        this->core_elems = (start_elem < end_elem) ? (end_elem - start_elem) : 0;

        inGm.SetGlobalBuffer(reinterpret_cast<__gm__ InT*>(in_gm) + start_elem, this->core_elems);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm) + start_elem, this->core_elems);

        pipe.InitBuffer(inQueue, BUFFER_NUM, TILE_ELEMS * sizeof(InT));
        pipe.InitBuffer(outQueue, BUFFER_NUM, TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(tmpBuf1, TILE_ELEMS * sizeof(float));
        pipe.InitBuffer(tmpBuf2, TILE_ELEMS * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (core_elems <= 0) return;
        int64_t offset = 0;
        constexpr int32_t IN_BLK = 32 / sizeof(InT); // 8 for fp32, 16 for fp16/bf16
        while (offset < core_elems) {
            int32_t cur = static_cast<int32_t>((core_elems - offset) > TILE_ELEMS ? TILE_ELEMS : (core_elems - offset));
            int32_t aligned_in = ((cur + IN_BLK - 1) / IN_BLK) * IN_BLK;
            int32_t aligned_comp = ((cur + 7) / 8) * 8;
            CopyIn(offset, cur, aligned_in);
            Compute(aligned_comp);
            CopyOut(offset, cur, aligned_comp);
            offset += cur;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t cur, int32_t aligned_in) {
        LocalTensor<InT> inLocal = inQueue.AllocTensor<InT>();
        if (cur == aligned_in) {
            DataCopy(inLocal, inGm[offset], aligned_in);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(cur * sizeof(InT)), 0, 0, 0};
            DataCopyPadExtParams<InT> padParams{true, 0, static_cast<uint8_t>(aligned_in - cur), static_cast<InT>(0)};
            DataCopyPad(inLocal, inGm[offset], copyParams, padParams);
        }
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(int32_t aligned_comp) {
        LocalTensor<InT> inLocal = inQueue.DeQue<InT>();
        LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
        LocalTensor<float> x = tmpBuf1.Get<float>();
        LocalTensor<float> two = tmpBuf2.Get<float>();

        if constexpr (std::is_same<InT, float>::value) {
            Muls(x, inLocal, scale_in, aligned_comp);
        } else {
            Cast(x, inLocal, RoundMode::CAST_NONE, aligned_comp);
            Muls(x, x, scale_in, aligned_comp);
        }
        inQueue.FreeTensor(inLocal);

        Mins(x, x, 12.0f, aligned_comp);
        Maxs(x, x, -12.0f, aligned_comp);
        Muls(x, x, -2.0f, aligned_comp);
        Exp(x, x, aligned_comp);
        Adds(x, x, 1.0f, aligned_comp);
        Duplicate(two, 2.0f, aligned_comp);
        Div(outLocal, two, x, aligned_comp);
        Adds(outLocal, outLocal, -1.0f, aligned_comp);
        Muls(outLocal, outLocal, soft_cap_temp, aligned_comp);

        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t cur, int32_t aligned_comp) {
        LocalTensor<float> outLocal = outQueue.DeQue<float>();
        if (cur == aligned_comp) {
            DataCopy(outGm[offset], outLocal, aligned_comp);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
            DataCopyPad(outGm[offset], outLocal, copyParams);
        }
        outQueue.FreeTensor(outLocal);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;
    GlobalTensor<InT> inGm;
    GlobalTensor<float> outGm;
    int64_t core_elems = 0;
    float soft_cap_temp = 1.0f;
    float scale_in = 1.0f;
};
} // namespace

extern "C" __global__ __aicore__ void soft_cap_fp32_kernel(
    GM_ADDR out_gm, GM_ADDR in_gm, int64_t total_elems,
    float multiplier, float soft_cap_temp, uint32_t block_num) {
    SoftCapKernel<float> op;
    op.Init(out_gm, in_gm, total_elems, multiplier, soft_cap_temp, block_num);
    op.Process();
}

extern "C" __global__ __aicore__ void soft_cap_fp16_kernel(
    GM_ADDR out_gm, GM_ADDR in_gm, int64_t total_elems,
    float multiplier, float soft_cap_temp, uint32_t block_num) {
    SoftCapKernel<half> op;
    op.Init(out_gm, in_gm, total_elems, multiplier, soft_cap_temp, block_num);
    op.Process();
}

extern "C" __global__ __aicore__ void soft_cap_bf16_kernel(
    GM_ADDR out_gm, GM_ADDR in_gm, int64_t total_elems,
    float multiplier, float soft_cap_temp, uint32_t block_num) {
    SoftCapKernel<bfloat16_t> op;
    op.Init(out_gm, in_gm, total_elems, multiplier, soft_cap_temp, block_num);
    op.Process();
}

void launch_soft_cap(void* stream, void* out_ptr, void* in_ptr,
                     int64_t total_elems, float multiplier, float soft_cap_temp,
                     int dtype_code, uint32_t block_num) {
    if (dtype_code == 0) {
        soft_cap_fp32_kernel<<<block_num, nullptr, stream>>>(out_ptr, in_ptr, total_elems, multiplier, soft_cap_temp, block_num);
    } else if (dtype_code == 1) {
        soft_cap_fp16_kernel<<<block_num, nullptr, stream>>>(out_ptr, in_ptr, total_elems, multiplier, soft_cap_temp, block_num);
    } else {
        soft_cap_bf16_kernel<<<block_num, nullptr, stream>>>(out_ptr, in_ptr, total_elems, multiplier, soft_cap_temp, block_num);
    }
}
KERNEL_EOF

cat << 'BIND_EOF' > /workspace/csrc/binding.cpp
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include <cstdint>

void launch_soft_cap(void* stream, void* out_ptr, void* in_ptr,
                     int64_t total_elems, float multiplier, float soft_cap_temp,
                     int dtype_code, uint32_t block_num);

void muse_spark_mul_tanh_soft_cap(at::Tensor out, at::Tensor input,
                                  double multiplier, double soft_cap_temp) {
    TORCH_CHECK(input.is_contiguous() && out.is_contiguous(), "Tensors must be contiguous");
    TORCH_CHECK(out.scalar_type() == at::ScalarType::Float, "out must be float32");
    TORCH_CHECK(out.numel() == input.numel(), "numel mismatch");
    TORCH_CHECK(soft_cap_temp != 0.0, "soft_cap_temp must be nonzero");
    int64_t total = input.numel();
    if (total == 0) return;

    int dtype_code = 0;
    if (input.scalar_type() == at::ScalarType::Float) dtype_code = 0;
    else if (input.scalar_type() == at::ScalarType::Half) dtype_code = 1;
    else if (input.scalar_type() == at::ScalarType::BFloat16) dtype_code = 2;
    else TORCH_CHECK(false, "Unsupported input dtype");

    void* out_ptr = out.data_ptr();
    void* in_ptr = input.data_ptr();
    float mul_f = static_cast<float>(multiplier);
    float cap_f = static_cast<float>(soft_cap_temp);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    at_npu::native::OpCommand cmd;
    cmd.Name("c2a_muse_spark_soft_cap");
    cmd.SetCustomHandler([stream, out_ptr, in_ptr, total, mul_f, cap_f, dtype_code]() -> int {
        int64_t aiv_num = 40;
        aclGetDeviceCapability(0, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num);
        uint32_t block_num = static_cast<uint32_t>(aiv_num > 0 ? aiv_num : 40);
        launch_soft_cap(stream, out_ptr, in_ptr, total, mul_f, cap_f, dtype_code, block_num);
        return 0;
    });
    cmd.Run();
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("muse_spark_mul_tanh_soft_cap", &muse_spark_mul_tanh_soft_cap, "Ascend C Muse Spark SoftCap");
}
BIND_EOF

cat << 'SOL_EOF' > /workspace/solution.py
import torch
import torch_npu  # noqa: F401
import c2a_ext


def muse_spark_mul_tanh_soft_cap(
    out: torch.Tensor,
    inp: torch.Tensor,
    multiplier: float,
    soft_cap_temp: float,
) -> None:
    c2a_ext.muse_spark_mul_tanh_soft_cap(out, inp, float(multiplier), float(soft_cap_temp))
SOL_EOF

bash /workspace/build.sh
python3 /workspace/dev_bench.py
