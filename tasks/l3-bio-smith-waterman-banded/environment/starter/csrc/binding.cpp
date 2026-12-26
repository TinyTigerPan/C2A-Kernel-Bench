#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_smith_waterman_banded(
    uint32_t blockDim, void* stream,
    void* query, void* target, void* max_score, void* end_pos,
    int32_t B, int32_t L,
    int32_t match_score, int32_t mismatch_pen,
    int32_t gap_open, int32_t gap_ext, int32_t band_w);

std::pair<torch::Tensor, torch::Tensor> smith_waterman_banded_op(
    torch::Tensor query,
    torch::Tensor target,
    int64_t match_score,
    int64_t mismatch_pen,
    int64_t gap_open,
    int64_t gap_ext,
    int64_t band_w) {
    int32_t B = static_cast<int32_t>(query.size(0));
    int32_t L = static_cast<int32_t>(query.size(1));
    auto opts = query.options().dtype(torch::kInt32);
    auto max_score = torch::empty({B}, opts);
    auto end_pos = torch::empty({B, 2}, opts);
    if (B == 0) return {max_score, end_pos};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t tiles = (B + 63) / 64;
    uint32_t blockDim = static_cast<uint32_t>(tiles < 40 ? tiles : 40);
    if (blockDim == 0) blockDim = 1;
    launch_smith_waterman_banded(
        blockDim, stream,
        query.data_ptr(), target.data_ptr(),
        max_score.data_ptr(), end_pos.data_ptr(),
        B, L,
        static_cast<int32_t>(match_score), static_cast<int32_t>(mismatch_pen),
        static_cast<int32_t>(gap_open), static_cast<int32_t>(gap_ext),
        static_cast<int32_t>(band_w));
    return {max_score, end_pos};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("smith_waterman_banded", &smith_waterman_banded_op, "GASAL2 Banded Smith-Waterman Ascend C");
}
