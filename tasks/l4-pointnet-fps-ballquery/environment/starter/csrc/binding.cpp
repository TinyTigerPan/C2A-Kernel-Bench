#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <vector>

void launch_pointnet_fps_ballquery(
    uint32_t fpsBlockDim, uint32_t bqBlockDim, void* stream,
    void* xyz, void* centroids, void* ball_idx,
    int32_t B, int32_t N, int32_t M, float radius2, int32_t max_nbr);

std::vector<torch::Tensor> pointnet_fps_ballquery_op(
    torch::Tensor xyz, int64_t n_sample, double radius, int64_t max_nbr) {
    TORCH_CHECK(xyz.dim() == 3 && xyz.size(2) == 3, "xyz must have shape [B, N, 3]");
    int32_t B = static_cast<int32_t>(xyz.size(0));
    int32_t N = static_cast<int32_t>(xyz.size(1));
    int32_t M = static_cast<int32_t>(n_sample);
    int32_t K = static_cast<int32_t>(max_nbr);
    TORCH_CHECK(N <= 8192, "Supported point count bound: N <= 8192");
    TORCH_CHECK(M >= 0 && M <= 1024, "Supported sample count bound: 0 <= n_sample <= 1024");
    TORCH_CHECK(B == 0 || M <= N, "n_sample must be <= N");
    TORCH_CHECK(K > 0 && K <= 64, "max_nbr must be in [1, 64]");
    TORCH_CHECK(radius > 0.0, "radius must be positive");
    auto centroids = torch::empty({B, M}, xyz.options().dtype(torch::kInt32));
    auto ball_idx = torch::empty({B, M, K}, xyz.options().dtype(torch::kInt32));
    if (B == 0 || N == 0 || M == 0) return {centroids, ball_idx};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t fpsBlockDim = static_cast<uint32_t>(std::min<int32_t>(B, 40));
    uint32_t bqBlockDim = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(B) * M, 40));
    launch_pointnet_fps_ballquery(
        fpsBlockDim, bqBlockDim, stream,
        xyz.data_ptr(), centroids.data_ptr(), ball_idx.data_ptr(),
        B, N, M, static_cast<float>(radius * radius), K);
    return {centroids, ball_idx};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("pointnet_fps_ballquery", &pointnet_fps_ballquery_op, "PointNet++ FPS + BallQuery Ascend C");
}
