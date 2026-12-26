#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_kimi_k3_kda_decode(
    uint32_t blockDim, void* stream,
    void* x, void* weight, void* bias, void* conv_state,
    void* raw_g, void* raw_beta, void* a_log, void* dt_bias,
    void* state_indices, void* state, void* out,
    void* output_gate, void* norm_weight,
    int64_t B, int64_t H, int64_t slots,
    int32_t has_bias, int32_t has_lb, int32_t has_onorm,
    float lower_bound, float norm_eps);

void kimi_k3_kda_decode_op(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor conv_state,
    torch::Tensor raw_g,
    torch::Tensor raw_beta,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    torch::Tensor state_indices,
    torch::Tensor state,
    torch::Tensor out,
    c10::optional<double> lower_bound,
    c10::optional<torch::Tensor> output_gate,
    c10::optional<torch::Tensor> norm_weight,
    double norm_eps) {
    int64_t B = x.size(0);
    if (B == 0) return;
    int64_t H = state.size(1);
    int64_t slots = state.size(0);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(B * H, 40));
    void* bias_ptr = bias.has_value() ? bias->data_ptr() : weight.data_ptr();
    void* og_ptr = output_gate.has_value() ? output_gate->data_ptr() : raw_g.data_ptr();
    void* nw_ptr = norm_weight.has_value() ? norm_weight->data_ptr() : a_log.data_ptr();
    launch_kimi_k3_kda_decode(
        blockDim, stream,
        x.data_ptr(), weight.data_ptr(), bias_ptr, conv_state.data_ptr(),
        raw_g.data_ptr(), raw_beta.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
        state_indices.data_ptr(), state.data_ptr(), out.data_ptr(),
        og_ptr, nw_ptr,
        B, H, slots,
        bias.has_value() ? 1 : 0,
        lower_bound.has_value() ? 1 : 0,
        (output_gate.has_value() && norm_weight.has_value()) ? 1 : 0,
        lower_bound.has_value() ? static_cast<float>(*lower_bound) : 0.0f,
        static_cast<float>(norm_eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("kimi_k3_kda_decode", &kimi_k3_kda_decode_op, "Kimi-K3 Fused KDA Decode Ascend C");
}
