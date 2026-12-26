#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_natten_3d_spatiotemporal_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v, void* rpb, void* out,
    int32_t B, int32_t T, int32_t H, int32_t W, int32_t Heads, int32_t D,
    int32_t kt, int32_t kh, int32_t kw, float sm_scale);

torch::Tensor natten_3d_spatiotemporal_attn_op(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor rpb,
    int64_t kt, int64_t kh, int64_t kw, double sm_scale) {
    int32_t B = static_cast<int32_t>(q.size(0));
    int32_t T = static_cast<int32_t>(q.size(1));
    int32_t H = static_cast<int32_t>(q.size(2));
    int32_t W = static_cast<int32_t>(q.size(3));
    int32_t Heads = static_cast<int32_t>(q.size(4));
    int32_t D = static_cast<int32_t>(q.size(5));
    auto out = torch::empty_like(q);
    int64_t total_rows = static_cast<int64_t>(B) * T * H * Heads;
    if (total_rows == 0 || W == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_natten_3d_spatiotemporal_attn(
        blockDim, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(), rpb.data_ptr(), out.data_ptr(),
        B, T, H, W, Heads, D,
        static_cast<int32_t>(kt), static_cast<int32_t>(kh), static_cast<int32_t>(kw),
        static_cast<float>(sm_scale));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("natten_3d_spatiotemporal_attn", &natten_3d_spatiotemporal_attn_op, "NATTEN 3D Spatio-Temporal Attention Ascend C");
}
