#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_bitnet_trit_lut_gemm(
    uint32_t blockDim, void* stream,
    void* x, void* w_packed, void* w_scale, void* out,
    int64_t M, int64_t N, int64_t K);

torch::Tensor bitnet_158_trit_gemm_forward_op(
    torch::Tensor x, torch::Tensor w_packed, torch::Tensor w_scale) {
    TORCH_CHECK(x.dim() == 2 && w_packed.dim() == 2 && w_scale.dim() == 1, "Invalid tensor dims");
    int64_t M = x.size(0), K = x.size(1), N = w_packed.size(0);
    TORCH_CHECK(K % 160 == 0 && w_packed.size(1) == K / 5 && w_scale.size(0) == N,
                "Expected K % 160 == 0, w_packed [N, K//5], w_scale [N]");
    auto out = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0 || K == 0) return out;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t nBlocks = (N + 15) / 16;
    uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(M * nBlocks, 40));
    launch_bitnet_trit_lut_gemm(
        blocks, stream,
        x.data_ptr(), w_packed.data_ptr(), w_scale.data_ptr(), out.data_ptr(),
        M, N, K);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("bitnet_158_trit_gemm_forward", &bitnet_158_trit_gemm_forward_op,
          "BitNet 1.58-bit 5-trits-per-byte base-3 LUT GEMM");
}
