#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_evoformer_pair_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* pair_bias, void* mask, void* gate, void* out,
    int64_t B, int64_t H, int64_t N, int64_t D, float scale);

torch::Tensor evoformer_pair_attn_op(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor pair_bias,
    torch::Tensor mask,
    torch::Tensor gate,
    double scale) {
    int64_t B = q.size(0);
    int64_t H = q.size(1);
    int64_t N = q.size(2);
    int64_t D = q.size(3);
    auto out = torch::empty_like(q);
    if (B == 0 || H == 0 || N == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_rows = B * H * N;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_evoformer_pair_attn(
        blockDim, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        pair_bias.data_ptr(), mask.data_ptr(), gate.data_ptr(), out.data_ptr(),
        B, H, N, D, static_cast<float>(scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("evoformer_pair_attn", &evoformer_pair_attn_op, "Evoformer Pair-Biased Gated Attention Ascend C");
}
