#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_se3_ipa(
    uint32_t blockDim, void* stream,
    void* R, void* t, void* q_s, void* k_s, void* v_s,
    void* q_p, void* k_p, void* v_p, void* pair_bias, void* gamma,
    void* out_s, void* out_p, void* out_p_norm,
    int64_t B, int64_t H, int64_t N, int32_t C, int32_t P_qk, int32_t P_v, float w_L);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> se3_ipa_op(
    torch::Tensor R, torch::Tensor t,
    torch::Tensor q_s, torch::Tensor k_s, torch::Tensor v_s,
    torch::Tensor q_p, torch::Tensor k_p, torch::Tensor v_p,
    torch::Tensor pair_bias, torch::Tensor gamma, double w_L) {
    int64_t B = q_s.size(0);
    int64_t H = q_s.size(1);
    int64_t N = q_s.size(2);
    int32_t C = static_cast<int32_t>(q_s.size(3));
    int32_t P_qk = static_cast<int32_t>(q_p.size(3));
    int32_t P_v = static_cast<int32_t>(v_p.size(3));
    auto opts = q_s.options().dtype(torch::kFloat32);
    auto out_s = torch::empty({B, H, N, C}, opts);
    auto out_p = torch::empty({B, H, N, P_v, 3}, opts);
    auto out_p_norm = torch::empty({B, H, N, P_v}, opts);
    if (B == 0 || H == 0 || N == 0) return {out_s, out_p, out_p_norm};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_rows = B * H * N;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_se3_ipa(
        blockDim, stream,
        R.data_ptr(), t.data_ptr(), q_s.data_ptr(), k_s.data_ptr(), v_s.data_ptr(),
        q_p.data_ptr(), k_p.data_ptr(), v_p.data_ptr(), pair_bias.data_ptr(), gamma.data_ptr(),
        out_s.data_ptr(), out_p.data_ptr(), out_p_norm.data_ptr(),
        B, H, N, C, P_qk, P_v, static_cast<float>(w_L));
    return {out_s, out_p, out_p_norm};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("se3_ipa", &se3_ipa_op, "AlphaFold2/3 SE(3) Invariant Point Attention Ascend C");
}
