#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_qwen4_hc_down_silu(
    uint32_t blockDim, void* stream,
    void* lowrank, void* inj_out, void* xn, void* w_down,
    int64_t M, int64_t HD, int64_t R);

void qwen4_hc_down_silu_op(
    torch::Tensor lowrank,
    torch::Tensor inj_out,
    torch::Tensor xn,
    torch::Tensor w_down) {
    int64_t M = xn.size(0);
    if (M == 0) return;
    int64_t HD = xn.size(1);
    int64_t R = lowrank.size(1);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t m_tiles = (M + 3) / 4;
    int64_t n_tiles = (R + 4 + 7) / 8;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(m_tiles * n_tiles, 40));
    launch_qwen4_hc_down_silu(
        blockDim, stream,
        lowrank.data_ptr(), inj_out.data_ptr(), xn.data_ptr(), w_down.data_ptr(),
        M, HD, R);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("qwen4_hc_down_silu", &qwen4_hc_down_silu_op, "Qwen4 HC Down SiLU Ascend C");
}
