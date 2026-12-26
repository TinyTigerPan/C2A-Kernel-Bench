#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_fused_qk_rmsnorm_scale(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* q_weight, void* k_weight,
    void* q_out, void* k_out,
    int64_t M, int64_t Hq, int64_t Hk, int64_t D,
    float scale, float eps);

std::tuple<torch::Tensor, torch::Tensor> fused_qk_rmsnorm_scale_op(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    double scale,
    double eps) {
    int64_t M = q.size(0);
    int64_t Hq = q.size(1);
    int64_t D = q.size(2);
    int64_t Hk = k.size(1);
    auto q_out = torch::empty_like(q);
    auto k_out = torch::empty_like(k);
    int64_t total_heads = M * (Hq + Hk);
    if (total_heads == 0 || D == 0) {
        return std::make_tuple(q_out, k_out);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_heads, 40));
    launch_fused_qk_rmsnorm_scale(
        blockDim, stream,
        q.data_ptr(), k.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(),
        M, Hq, Hk, D, static_cast<float>(scale), static_cast<float>(eps));
    return std::make_tuple(q_out, k_out);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fused_qk_rmsnorm_scale", &fused_qk_rmsnorm_scale_op,
          "Fused QK-RMSNorm + Q-Scale Ascend C");
}
