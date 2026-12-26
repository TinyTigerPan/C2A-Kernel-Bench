#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_poincare_precompute_kv(
    uint32_t blockDim, void* stream,
    void* k, void* v,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* kt_buf,
    int64_t BH, int64_t N, int64_t D, float c);

void launch_poincare_attn(
    uint32_t blockDim, void* stream,
    void* q, void* kt_buf,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* out,
    int64_t BH, int64_t N, int64_t D, float beta, float c);

torch::Tensor hyperbolic_poincare_attn_forward_op(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, double beta, double c) {
    TORCH_CHECK(q.dim() == 4, "Expected 4D [B, H, N, D]");
    int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
    TORCH_CHECK((D == 32 || D == 64), "Expected D in {32, 64}");
    auto out = torch::empty_like(q);
    int64_t BH = B * H;
    if (BH == 0 || N == 0) return out;

    auto opts = q.options();
    auto nk_buf = torch::empty({BH, N}, opts);
    auto gamma_buf = torch::empty({BH, N}, opts);
    auto vkg_buf = torch::empty({BH, N, D}, opts);
    auto kt_buf = torch::empty({BH, D, N}, opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t kvTiles = BH * ((N + 63) / 64);
    uint32_t kvBlocks = static_cast<uint32_t>(std::min<int64_t>(kvTiles, 40));
    launch_poincare_precompute_kv(
        kvBlocks, stream,
        k.data_ptr(), v.data_ptr(),
        nk_buf.data_ptr(), gamma_buf.data_ptr(), vkg_buf.data_ptr(), kt_buf.data_ptr(),
        BH, N, D, static_cast<float>(c));

    int64_t qTiles = BH * ((N + 31) / 32);
    uint32_t qBlocks = static_cast<uint32_t>(std::min<int64_t>(qTiles, 40));
    launch_poincare_attn(
        qBlocks, stream,
        q.data_ptr(), kt_buf.data_ptr(),
        nk_buf.data_ptr(), gamma_buf.data_ptr(), vkg_buf.data_ptr(), out.data_ptr(),
        BH, N, D, static_cast<float>(beta), static_cast<float>(c));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("hyperbolic_poincare_attn_forward", &hyperbolic_poincare_attn_forward_op,
          "Non-Euclidean Poincare-Ball Hyperbolic Attention");
}
