#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_hilbert_3d(
    uint32_t blockDim, void* stream,
    void* points, void* aabb_min, void* aabb_max, void* hilbert_keys,
    int32_t N, int32_t bits);

torch::Tensor hilbert_curve_spatial_hash_op(
    torch::Tensor points, torch::Tensor aabb_min, torch::Tensor aabb_max, int64_t bits) {
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3 && points.scalar_type() == torch::kFloat32 && points.is_contiguous());
    TORCH_CHECK(aabb_min.dim() == 1 && aabb_min.size(0) == 3 && aabb_min.scalar_type() == torch::kFloat32 && aabb_min.is_contiguous());
    TORCH_CHECK(aabb_max.dim() == 1 && aabb_max.size(0) == 3 && aabb_max.scalar_type() == torch::kFloat32 && aabb_max.is_contiguous());
    TORCH_CHECK(bits >= 1 && bits <= 20, "bits must be in [1, 20]");
    int32_t N = static_cast<int32_t>(points.size(0));
    auto keys = torch::empty({N}, points.options().dtype(torch::kInt64));
    if (N == 0) return keys;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t p_tile = 2048;
    int64_t n_tiles = (N + p_tile - 1) / p_tile;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(n_tiles, 40));
    launch_hilbert_3d(
        blockDim, stream,
        points.data_ptr(), aabb_min.data_ptr(), aabb_max.data_ptr(), keys.data_ptr(),
        N, static_cast<int32_t>(bits));
    return keys;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("hilbert_curve_spatial_hash", &hilbert_curve_spatial_hash_op,
          "3D Skilling (2004) Gray-Code Hilbert Curve Spatial Key Generation",
          py::arg("points"), py::arg("aabb_min"), py::arg("aabb_max"), py::arg("bits") = 20);
}
