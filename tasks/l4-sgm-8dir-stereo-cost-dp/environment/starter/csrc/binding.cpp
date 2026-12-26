#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_sgm_8dir_stereo_cost_dp(
    uint32_t blockDim, void* stream,
    void* cost_vol, void* agg_cost,
    int32_t H, int32_t W, int32_t D, float p1, float p2);

torch::Tensor sgm_8dir_stereo_cost_dp_op(
    torch::Tensor cost_vol,
    double p1,
    double p2) {
    int32_t H = static_cast<int32_t>(cost_vol.size(0));
    int32_t W = static_cast<int32_t>(cost_vol.size(1));
    int32_t D = static_cast<int32_t>(cost_vol.size(2));
    auto agg_cost = torch::empty_like(cost_vol);
    if (H == 0 || W == 0 || D == 0) return agg_cost;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = 40;
    launch_sgm_8dir_stereo_cost_dp(
        blockDim, stream,
        cost_vol.data_ptr(), agg_cost.data_ptr(),
        H, W, D, static_cast<float>(p1), static_cast<float>(p2));
    return agg_cost;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("sgm_8dir_stereo_cost_dp", &sgm_8dir_stereo_cost_dp_op, "SGM 8-Dir Stereo Cost DP Ascend C");
}
