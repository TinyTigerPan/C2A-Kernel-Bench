#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_mamba_silu_gate_rmsnorm(
    uint32_t blockDim, void* stream,
    void* x, void* z, void* weight, void* out,
    int64_t M, int64_t N, int64_t group_size,
    int32_t norm_before_gate, float eps);

void mamba_silu_gate_rmsnorm_op(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor weight,
    torch::Tensor out,
    int64_t group_size,
    bool norm_before_gate,
    double eps) {
    int64_t M = x.size(0);
    if (M == 0) return;
    int64_t N = x.size(1);
    int64_t total_groups = M * (N / group_size);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_groups, 40));
    launch_mamba_silu_gate_rmsnorm(
        blockDim, stream,
        x.data_ptr(), z.data_ptr(), weight.data_ptr(), out.data_ptr(),
        M, N, group_size, norm_before_gate ? 1 : 0, static_cast<float>(eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mamba_silu_gate_rmsnorm", &mamba_silu_gate_rmsnorm_op, "Mamba SiLU-Gated RMSNorm Ascend C");
}
