#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_moe_grouped_topk_noaux(
    uint32_t blockDim, void* stream,
    void* logits, void* bias, void* out_w, void* out_ids,
    int64_t M, float scaling_factor);

std::tuple<torch::Tensor, torch::Tensor> moe_grouped_topk_noaux_op(
    torch::Tensor gating_logits,
    torch::Tensor e_score_correction_bias,
    double routed_scaling_factor) {
    TORCH_CHECK(gating_logits.dim() == 2 && gating_logits.size(1) == 256, "gating_logits must be [M, 256]");
    TORCH_CHECK(e_score_correction_bias.dim() == 1 && e_score_correction_bias.size(0) == 256, "bias must be [256]");
    auto logits = gating_logits.to(torch::kFloat32).contiguous();
    auto bias = e_score_correction_bias.to(torch::kFloat32).contiguous();
    int64_t M = logits.size(0);
    auto out_w = torch::empty({M, 8}, logits.options().dtype(torch::kFloat32));
    auto out_ids = torch::empty({M, 8}, logits.options().dtype(torch::kInt32));
    if (M == 0) return std::make_tuple(out_w, out_ids);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(M, 40));
    launch_moe_grouped_topk_noaux(
        blockDim, stream,
        logits.data_ptr(), bias.data_ptr(), out_w.data_ptr(), out_ids.data_ptr(),
        M, static_cast<float>(routed_scaling_factor));
    return std::make_tuple(out_w, out_ids);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("moe_grouped_topk_noaux", &moe_grouped_topk_noaux_op, "DeepSeek-V3/V4 No-Aux Grouped Top-K Ascend C");
}
