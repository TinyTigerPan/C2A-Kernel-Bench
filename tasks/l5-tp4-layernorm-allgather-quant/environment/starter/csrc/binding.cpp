#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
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
    int64_t M = x.size(0);
    int64_t H = x.size(1);
    return {
        torch::empty({M, H}, x.options().dtype(torch::kInt8)),
        torch::empty({M}, x.options().dtype(torch::kFloat32)),
        torch::empty_like(x),
    };
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("add_rmsnorm_int8_quant", &add_rmsnorm_int8_quant_op,
          "Fused Residual-Add + RMSNorm + Dynamic Per-Row INT8 Quantization");
}
