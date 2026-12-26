#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_amr_morton_prolong(
    uint32_t blockDim, void* stream,
    void* sorted_codes, void* coarse_u, void* query_coords, void* fine_u,
    int32_t N, int32_t Q, int32_t C);

torch::Tensor amr_morton_zorder_prolong_op(
    torch::Tensor sorted_codes, torch::Tensor coarse_u, torch::Tensor query_coords) {
    TORCH_CHECK(sorted_codes.dim() == 1 && sorted_codes.scalar_type() == torch::kInt64 && sorted_codes.is_contiguous());
    TORCH_CHECK(coarse_u.dim() == 2 && coarse_u.scalar_type() == torch::kFloat32 && coarse_u.is_contiguous());
    TORCH_CHECK(query_coords.dim() == 2 && query_coords.size(1) == 3 && query_coords.scalar_type() == torch::kInt32 && query_coords.is_contiguous());
    int32_t N = static_cast<int32_t>(sorted_codes.size(0));
    int32_t C = static_cast<int32_t>(coarse_u.size(1));
    int32_t Q = static_cast<int32_t>(query_coords.size(0));
    TORCH_CHECK(coarse_u.size(0) == N, "coarse_u.size(0) must match sorted_codes.size(0)");
    TORCH_CHECK(C >= 1 && C <= 64, "C must be in [1, 64]");

    auto fine_u = torch::empty({Q, C}, coarse_u.options());
    if (Q == 0) return fine_u;
    if (N == 0) {
        fine_u.zero_();
        return fine_u;
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t q_tile = std::min<int32_t>(256, 4096 / C);
    if (q_tile < 8) q_tile = 8;
    q_tile = (q_tile / 8) * 8;
    int64_t n_tiles = (Q + q_tile - 1) / q_tile;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(n_tiles, 40));
    launch_amr_morton_prolong(
        blockDim, stream,
        sorted_codes.data_ptr(), coarse_u.data_ptr(), query_coords.data_ptr(), fine_u.data_ptr(),
        N, Q, C);
    return fine_u;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("amr_morton_zorder_prolong", &amr_morton_zorder_prolong_op,
          "64-bit Morton Z-Order Neighbor Binary Search + MinMod Conservative Prolongation");
}
