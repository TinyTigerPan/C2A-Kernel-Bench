#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_hy_v4_ihc_superfused(
    uint32_t blockDim, void* stream,
    void* residual_in, void* x, void* post_in,
    void* weight, void* hc_scale, void* hc_base, void* norm_weight,
    void* hidden_out, void* post_out, void* residual_out,
    int64_t M, int64_t H, int32_t has_post,
    float magnitude, float hc_eps, float rms_eps, float var_eps);

void hy_v4_ihc_superfused_op(
    torch::Tensor residual_in,
    c10::optional<torch::Tensor> x,
    c10::optional<torch::Tensor> post_in,
    torch::Tensor weight,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    torch::Tensor norm_weight,
    torch::Tensor hidden_out,
    torch::Tensor post_out,
    torch::Tensor residual_out,
    double magnitude,
    double hc_eps,
    double rms_eps,
    double var_eps) {
    int64_t M = residual_in.size(0);
    if (M == 0) return;
    int64_t H = residual_in.size(2);
    int32_t has_post = x.has_value() ? 1 : 0;
    void* x_ptr = has_post ? x->data_ptr() : residual_in.data_ptr();
    void* p_ptr = has_post ? post_in->data_ptr() : hc_base.data_ptr();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t num_pairs = (M + 1) / 2;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(num_pairs, 40));
    launch_hy_v4_ihc_superfused(
        blockDim, stream,
        residual_in.data_ptr(), x_ptr, p_ptr,
        weight.data_ptr(), hc_scale.data_ptr(), hc_base.data_ptr(), norm_weight.data_ptr(),
        hidden_out.data_ptr(), post_out.data_ptr(), residual_out.data_ptr(),
        M, H, has_post,
        static_cast<float>(magnitude), static_cast<float>(hc_eps),
        static_cast<float>(rms_eps), static_cast<float>(var_eps));
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("hy_v4_ihc_superfused", &hy_v4_ihc_superfused_op, "Hunyuan-V4 iHC Superfused Ascend C");
}
