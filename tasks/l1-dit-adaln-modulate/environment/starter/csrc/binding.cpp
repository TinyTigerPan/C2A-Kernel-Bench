#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_dit_adaln_modulate(
    uint32_t blockDim, void* stream,
    void* x, void* residual, void* gate_msa, void* scale, void* shift,
    void* mod_out, void* res_out,
    int64_t B, int64_t S, int64_t D, float eps);

std::tuple<torch::Tensor, torch::Tensor> dit_adaln_modulate_op(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor gate_msa,
    torch::Tensor scale,
    torch::Tensor shift,
    double eps) {
    int64_t B = x.size(0);
    int64_t S = x.size(1);
    int64_t D = x.size(2);
    auto mod_out = torch::empty_like(x);
    auto res_out = torch::empty_like(x);
    int64_t total_rows = B * S;
    if (total_rows == 0 || D == 0) {
        return std::make_tuple(mod_out, res_out);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_dit_adaln_modulate(
        blockDim, stream,
        x.data_ptr(), residual.data_ptr(), gate_msa.data_ptr(),
        scale.data_ptr(), shift.data_ptr(),
        mod_out.data_ptr(), res_out.data_ptr(),
        B, S, D, static_cast<float>(eps));
    return std::make_tuple(mod_out, res_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dit_adaln_modulate", &dit_adaln_modulate_op, "DiT Fused AdaLN-Zero + Gated Residual Ascend C");
}
