#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_swiglu_per_row_int8_quant(
    uint32_t blockDim, void* stream,
    void* gate_up, void* q_out, void* scale_out,
    int64_t M, int64_t D);

std::tuple<torch::Tensor, torch::Tensor> swiglu_per_row_int8_quant_op(
    torch::Tensor gate_up) {
    int64_t M = gate_up.size(0);
    int64_t D = gate_up.size(1) / 2;
    auto opts_i8 = gate_up.options().dtype(torch::kInt8);
    auto opts_f32 = gate_up.options().dtype(torch::kFloat32);
    auto q_out = torch::empty({M, D}, opts_i8);
    auto scale_out = torch::empty({M}, opts_f32);
    if (M == 0 || D == 0) {
        return std::make_tuple(q_out, scale_out);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t groups8 = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(groups8, 40));
    launch_swiglu_per_row_int8_quant(
        blockDim, stream,
        gate_up.data_ptr(), q_out.data_ptr(), scale_out.data_ptr(),
        M, D);
    return std::make_tuple(q_out, scale_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("swiglu_per_row_int8_quant", &swiglu_per_row_int8_quant_op,
          "Fused SwiGLU + Dynamic Per-Row INT8 Quantization Ascend C");
}
