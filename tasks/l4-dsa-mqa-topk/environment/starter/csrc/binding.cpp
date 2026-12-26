#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_dsa_mqa_topk(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* scales, void* weights,
    void* starts, void* ends, void* out_idx, void* scores_ws,
    int64_t rows, int64_t keys, int32_t topk);

torch::Tensor dsa_fused_mqa_topk_op(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor scales,
    torch::Tensor weights,
    torch::Tensor starts,
    torch::Tensor ends,
    int64_t topk) {
    int64_t rows = q.size(0);
    int64_t keys = k.size(0);
    auto out = torch::empty({rows, topk}, starts.options());
    if (rows == 0) return out;
    auto scores_ws = torch::empty({rows, keys}, scales.options());
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(rows, 40));
    launch_dsa_mqa_topk(
        blockDim, stream,
        q.data_ptr(), k.data_ptr(), scales.data_ptr(), weights.data_ptr(),
        starts.data_ptr(), ends.data_ptr(), out.data_ptr(), scores_ws.data_ptr(),
        rows, keys, static_cast<int32_t>(topk));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dsa_fused_mqa_topk", &dsa_fused_mqa_topk_op, "DSA Fused MQA Top-K Ascend C");
}
