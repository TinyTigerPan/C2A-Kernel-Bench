#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_softdtw_prep(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* x_t, void* y_rev_t,
    int64_t B, int64_t N, int64_t M, int64_t D);

void launch_softdtw_wavefront(
    uint32_t blockDim, void* stream,
    void* x_t, void* y_rev_t, void* out,
    int64_t B, int64_t N, int64_t M, int64_t D, float gamma);

torch::Tensor soft_dtw_antidiag_forward_op(
    torch::Tensor x, torch::Tensor y, double gamma) {
    TORCH_CHECK(x.dim() == 3 && y.dim() == 3, "Expected 3D tensors [B, N, D] and [B, M, D]");
    int64_t B = x.size(0), N = x.size(1), D = x.size(2), M = y.size(1);
    TORCH_CHECK(y.size(0) == B && y.size(2) == D, "Batch or feature dim mismatch");
    TORCH_CHECK(N <= 512 && M <= 512 && D <= 64, "Supported bounds: N <= 512, M <= 512, D <= 64");
    TORCH_CHECK(gamma > 0.0, "gamma must be positive");
    auto out = torch::empty({B}, x.options());
    if (B == 0) return out;
    TORCH_CHECK(N >= 1 && M >= 1 && D >= 1, "Sequence lengths N, M and feature dim D must be >= 1");

    auto x_t = torch::empty({B, D, N}, x.options());
    auto y_rev_t = torch::empty({B, D, M}, x.options());

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(B, 40));
    launch_softdtw_prep(
        blocks, stream,
        x.data_ptr(), y.data_ptr(), x_t.data_ptr(), y_rev_t.data_ptr(),
        B, N, M, D);
    launch_softdtw_wavefront(
        blocks, stream,
        x_t.data_ptr(), y_rev_t.data_ptr(), out.data_ptr(),
        B, N, M, D, static_cast<float>(gamma));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("soft_dtw_antidiag_forward", &soft_dtw_antidiag_forward_op,
          "Batched Differentiable Soft-DTW Anti-Diagonal Wavefront DP");
}
