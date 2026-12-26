#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_llsa_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    int64_t BH, int64_t N, int64_t M1, int64_t M2);

void launch_llsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    void* out,
    int64_t BH, int64_t N, int64_t M1, int64_t M2);

torch::Tensor video_llsa_forward_op(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
    TORCH_CHECK(D == 128, "video_llsa expects D == 128");
    auto out = torch::empty_like(q);
    if (N == 0 || B == 0 || H == 0) return out;
    int64_t BH = B * H;
    int64_t M1 = (N + 15) / 16;
    int64_t M2 = (M1 + 15) / 16;
    auto f32_opts = q.options().dtype(torch::kFloat32);
    auto q1 = torch::empty({BH, M1, D}, f32_opts);
    auto k1 = torch::empty({BH, M1, D}, f32_opts);
    auto v1 = torch::empty({BH, M1, D}, f32_opts);
    auto q2 = torch::empty({BH, M2, D}, f32_opts);
    auto k2 = torch::empty({BH, M2, D}, f32_opts);
    auto v2 = torch::empty({BH, M2, D}, f32_opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t poolBlocks = static_cast<uint32_t>(std::min<int64_t>(BH, 40));
    launch_llsa_pool(
        poolBlocks, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q1.data_ptr(), k1.data_ptr(), v1.data_ptr(),
        q2.data_ptr(), k2.data_ptr(), v2.data_ptr(),
        BH, N, M1, M2);
    uint32_t attnBlocks = static_cast<uint32_t>(std::min<int64_t>(BH * M1, 40));
    launch_llsa_route_attn(
        attnBlocks, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q1.data_ptr(), k1.data_ptr(), v1.data_ptr(),
        q2.data_ptr(), k2.data_ptr(), v2.data_ptr(),
        out.data_ptr(), BH, N, M1, M2);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("video_llsa_forward", &video_llsa_forward_op, "Video LLSA 2-level hierarchical sparse attention");
}
