#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_fsm_bitmask_top_p(
    uint32_t blockDim, void* stream,
    void* logits, void* bitmask, void* probs,
    int32_t B, int32_t V, int32_t bm_stride,
    float top_p, float inv_temp);

torch::Tensor fsm_bitmask_top_p_probs_op(
    torch::Tensor logits,
    torch::Tensor bitmask,
    double top_p,
    double temperature) {
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    int32_t bm_stride = static_cast<int32_t>(bitmask.size(1));
    auto probs = torch::empty_like(logits);
    if (B == 0 || V == 0) return probs;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B, 40));
    launch_fsm_bitmask_top_p(
        blockDim, stream,
        logits.data_ptr(), bitmask.data_ptr(), probs.data_ptr(),
        B, V, bm_stride, static_cast<float>(top_p), static_cast<float>(1.0 / temperature));
    return probs;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fsm_bitmask_top_p_probs", &fsm_bitmask_top_p_probs_op, "FSM Bitmask + Softmax + Top-P Ascend C");
}
