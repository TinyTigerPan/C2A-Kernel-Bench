#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_hashgrid_encode(
    uint32_t blockDim, void* stream,
    void* coords, void* embeddings, void* resolutions, void* out,
    int32_t N, int32_t L, int32_t T_hash);

torch::Tensor hashgrid_encode_op(
    torch::Tensor coords, torch::Tensor embeddings, torch::Tensor resolutions) {
    int32_t N = static_cast<int32_t>(coords.size(0));
    int32_t L = static_cast<int32_t>(resolutions.size(0));
    int32_t F = static_cast<int32_t>(embeddings.size(1));
    int32_t T_hash = (L > 0) ? static_cast<int32_t>(embeddings.size(0) / L) : 0;
    auto out = torch::empty({N, L * F}, coords.options());
    if (N == 0 || L == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = (N + 255) / 256;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(tiles, 40));
    launch_hashgrid_encode(
        blockDim, stream,
        coords.data_ptr(), embeddings.data_ptr(), resolutions.data_ptr(), out.data_ptr(),
        N, L, T_hash);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("hashgrid_encode", &hashgrid_encode_op, "Instant-NGP 3D Hash-Grid Encoding Ascend C");
}
