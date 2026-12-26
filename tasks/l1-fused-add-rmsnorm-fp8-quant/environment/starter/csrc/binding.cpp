#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_fused_add_rmsnorm_int8_quant(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* weight,
    void* q_out, void* scale_out, void* x_res_out,
    int64_t M, int64_t H, float eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_add_rmsnorm_int8_quant_op(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps) {
    int64_t M = x.size(0);
    int64_t H = x.size(1);
    auto opts_i8 = x.options().dtype(torch::kInt8);
    auto opts_f32 = x.options().dtype(torch::kFloat32);
    auto q_out = torch::empty({M, H}, opts_i8);
    auto scale_out = torch::empty({M}, opts_f32);
    auto x_res_out = torch::empty_like(x);
    if (M == 0 || H == 0) {
        return std::make_tuple(q_out, scale_out, x_res_out);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t groups8 = (M + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(groups8, 40));
    launch_fused_add_rmsnorm_int8_quant(
        blockDim, stream,
        x.data_ptr(), residual.data_ptr(), weight.data_ptr(),
        q_out.data_ptr(), scale_out.data_ptr(), x_res_out.data_ptr(),
        M, H, static_cast<float>(eps));
    return std::make_tuple(q_out, scale_out, x_res_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fused_add_rmsnorm_int8_quant", &fused_add_rmsnorm_int8_quant_op,
          "Fused Add + RMSNorm + Dynamic Per-Row INT8 Quantization Ascend C");
}
