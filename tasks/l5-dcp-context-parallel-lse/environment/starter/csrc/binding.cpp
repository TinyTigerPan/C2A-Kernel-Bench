#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

void launch_dcp_lse_merge(uint32_t blockDim, void* stream,
                          void* all_out, void* all_lse,
                          void* merged_out, void* merged_lse,
                          int64_t world, int64_t N_rows, int64_t D);

std::tuple<torch::Tensor, torch::Tensor> dcp_lse_merge_op(
    torch::Tensor all_out, torch::Tensor all_lse) {
    auto out_sizes = all_out.sizes().slice(1);
    auto lse_sizes = all_lse.sizes().slice(1);
    return {torch::empty(out_sizes, all_out.options()),
            torch::empty(lse_sizes, all_lse.options())};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dcp_lse_merge", &dcp_lse_merge_op, "Ascend C DCP Online-LSE Merge");
}
