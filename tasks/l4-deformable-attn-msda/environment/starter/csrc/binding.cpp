#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_deformable_attn_msda(
    uint32_t blockDim, void* stream,
    void* value, void* spatial_shapes, void* level_start_index,
    void* sampling_locations, void* attention_weights, void* output,
    int64_t B, int64_t S, int64_t Q, int32_t M, int32_t L, int32_t P, int32_t C);

torch::Tensor deformable_attn_msda_op(
    torch::Tensor value, torch::Tensor spatial_shapes, torch::Tensor level_start_index,
    torch::Tensor sampling_locations, torch::Tensor attention_weights) {
    int64_t B = value.size(0), S = value.size(1);
    int32_t M = static_cast<int32_t>(value.size(2));
    int32_t C = static_cast<int32_t>(value.size(3));
    int64_t Q = sampling_locations.size(1);
    int32_t L = static_cast<int32_t>(sampling_locations.size(3));
    int32_t P = static_cast<int32_t>(sampling_locations.size(4));
    auto out = torch::empty({B, Q, M, C}, value.options());
    int64_t total_qm = B * Q * M;
    if (total_qm == 0 || L == 0 || P == 0 || C == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_qm, 40));
    launch_deformable_attn_msda(
        blockDim, stream,
        value.data_ptr(), spatial_shapes.data_ptr(), level_start_index.data_ptr(),
        sampling_locations.data_ptr(), attention_weights.data_ptr(), out.data_ptr(),
        B, S, Q, M, L, P, C);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("deformable_attn_msda", &deformable_attn_msda_op, "Multi-Scale Deformable Attention Ascend C");
}
