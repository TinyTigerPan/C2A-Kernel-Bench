#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cmath>
#include <cstdint>

namespace py = pybind11;

void launch_raft_4d_cost_volume_corr(
    uint32_t blockDim, void* stream,
    void* fmap1, void* f2_0, void* f2_1, void* f2_2, void* f2_3,
    void* coords, void* corr,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t radius, float inv_sqrt_c);

torch::Tensor raft_4d_cost_volume_corr_op(
    torch::Tensor fmap1,
    torch::Tensor f2_0,
    torch::Tensor f2_1,
    torch::Tensor f2_2,
    torch::Tensor f2_3,
    torch::Tensor coords,
    int64_t radius) {
    int32_t B = static_cast<int32_t>(fmap1.size(0));
    int32_t H = static_cast<int32_t>(fmap1.size(1));
    int32_t W = static_cast<int32_t>(fmap1.size(2));
    int32_t C = static_cast<int32_t>(fmap1.size(3));
    int32_t r = static_cast<int32_t>(radius);
    int32_t K = 2 * r + 1;
    int32_t P = K * K;
    auto out = torch::empty({B, H, W, 4 * P}, fmap1.options().dtype(torch::kFloat32));
    int64_t total_pix = static_cast<int64_t>(B) * H * W;
    if (total_pix == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_pix, 40));
    float inv_sqrt_c = 1.0f / std::sqrt(static_cast<float>(C));
    launch_raft_4d_cost_volume_corr(
        blockDim, stream,
        fmap1.data_ptr(), f2_0.data_ptr(), f2_1.data_ptr(), f2_2.data_ptr(), f2_3.data_ptr(),
        coords.data_ptr(), out.data_ptr(),
        B, H, W, C, r, inv_sqrt_c);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("raft_4d_cost_volume_corr", &raft_4d_cost_volume_corr_op, "RAFT 4D Cost Volume Corr Ascend C");
}
