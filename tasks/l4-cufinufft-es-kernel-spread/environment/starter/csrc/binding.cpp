#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_cufinufft_es_spread_3d(
    uint32_t blockDim, void* stream,
    void* x, void* y, void* z, void* c_re, void* c_im,
    void* grid_re, void* grid_im,
    int32_t M, int32_t N, float beta, int32_t w);

std::tuple<torch::Tensor, torch::Tensor> cufinufft_es_spread_3d_op(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor z,
    torch::Tensor c_re,
    torch::Tensor c_im,
    int64_t N,
    double beta,
    int64_t w) {
    int32_t M = static_cast<int32_t>(x.size(0));
    auto grid_re = torch::zeros({N, N, N}, x.options());
    auto grid_im = torch::zeros({N, N, N}, x.options());
    if (M == 0 || N == 0) return {grid_re, grid_im};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(N, 40));
    launch_cufinufft_es_spread_3d(
        blockDim, stream,
        x.data_ptr(), y.data_ptr(), z.data_ptr(), c_re.data_ptr(), c_im.data_ptr(),
        grid_re.data_ptr(), grid_im.data_ptr(),
        M, static_cast<int32_t>(N), static_cast<float>(beta), static_cast<int32_t>(w));
    return {grid_re, grid_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("cufinufft_es_spread_3d", &cufinufft_es_spread_3d_op, "cuFINUFFT 3D ES Kernel Spreading Ascend C");
}
