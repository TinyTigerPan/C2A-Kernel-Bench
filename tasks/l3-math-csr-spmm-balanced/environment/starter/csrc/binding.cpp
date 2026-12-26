#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_csr_spmm_balanced(
    uint32_t blockDim, void* stream,
    void* row_ptr, void* col_idx, void* values, void* B_mat, void* C_out,
    int32_t M, int32_t K, int32_t N, int32_t NNZ);

torch::Tensor csr_spmm_balanced_op(
    torch::Tensor row_ptr,
    torch::Tensor col_idx,
    torch::Tensor values,
    torch::Tensor B_mat) {
    int32_t M = static_cast<int32_t>(row_ptr.size(0)) - 1;
    int32_t K = static_cast<int32_t>(B_mat.size(0));
    int32_t N = static_cast<int32_t>(B_mat.size(1));
    int32_t NNZ = static_cast<int32_t>(values.numel());
    auto C_out = torch::empty({M, N}, B_mat.options());
    if (M == 0 || N == 0) return C_out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(M, 40));
    launch_csr_spmm_balanced(
        blockDim, stream,
        row_ptr.data_ptr(), col_idx.data_ptr(), values.data_ptr(),
        B_mat.data_ptr(), C_out.data_ptr(), M, K, N, NNZ);
    return C_out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("csr_spmm_balanced", &csr_spmm_balanced_op, "Load-Balanced CSR SpMM Ascend C");
}
