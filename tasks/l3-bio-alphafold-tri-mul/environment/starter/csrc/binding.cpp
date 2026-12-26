#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_triangle_mul_outgoing(
    uint32_t blockDim, void* stream,
    void* a_proj, void* a_gate, void* b_proj, void* b_gate,
    void* out_gate, void* ln_w, void* ln_b, void* out,
    int64_t B, int64_t N, int64_t C, float eps);

torch::Tensor triangle_mul_outgoing_op(
    torch::Tensor a_proj,
    torch::Tensor a_gate,
    torch::Tensor b_proj,
    torch::Tensor b_gate,
    torch::Tensor out_gate,
    torch::Tensor ln_weight,
    torch::Tensor ln_bias,
    double eps) {
    int64_t B = a_proj.size(0);
    int64_t N = a_proj.size(1);
    int64_t C = a_proj.size(3);
    auto out = torch::empty_like(a_proj);
    if (B == 0 || N == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_rows = B * N;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_triangle_mul_outgoing(
        blockDim, stream,
        a_proj.data_ptr(), a_gate.data_ptr(),
        b_proj.data_ptr(), b_gate.data_ptr(),
        out_gate.data_ptr(), ln_weight.data_ptr(), ln_bias.data_ptr(),
        out.data_ptr(), B, N, C, static_cast<float>(eps));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("triangle_mul_outgoing", &triangle_mul_outgoing_op, "AlphaFold3 Triangle Multiplicative Update Outgoing Ascend C");
}
