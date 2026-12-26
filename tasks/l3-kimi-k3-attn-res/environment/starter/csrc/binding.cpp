#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_kimi_k3_attn_res(
    uint32_t blockDim, void* stream,
    void* prefix, void* delta, void* blocks,
    void* norm_w, void* qk_w, void* out_norm_w, void* output,
    int64_t M, int64_t max_blocks, int64_t num_blocks, int64_t block_write_idx,
    int32_t has_delta, int32_t has_out_norm, float eps, float out_eps);

void kimi_k3_attn_res_op(
    torch::Tensor prefix,
    c10::optional<torch::Tensor> delta,
    torch::Tensor blocks,
    torch::Tensor norm_weight,
    torch::Tensor qk_weight,
    c10::optional<torch::Tensor> output_norm_weight,
    torch::Tensor output,
    int64_t num_blocks,
    int64_t block_write_idx,
    double eps,
    double output_norm_eps) {
    int64_t M = prefix.size(0);
    if (M == 0) return;
    int64_t max_blocks = blocks.size(1);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    void* delta_ptr = delta.has_value() ? delta->data_ptr() : prefix.data_ptr();
    void* onw_ptr = output_norm_weight.has_value() ? output_norm_weight->data_ptr() : norm_weight.data_ptr();
    launch_kimi_k3_attn_res(
        blockDim, stream,
        prefix.data_ptr(), delta_ptr, blocks.data_ptr(),
        norm_weight.data_ptr(), qk_weight.data_ptr(), onw_ptr, output.data_ptr(),
        M, max_blocks, num_blocks, block_write_idx,
        delta.has_value() ? 1 : 0, output_norm_weight.has_value() ? 1 : 0,
        static_cast<float>(eps), static_cast<float>(output_norm_eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("kimi_k3_attn_res", &kimi_k3_attn_res_op, "Kimi-K3 AttnRes Ascend C");
}
