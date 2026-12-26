#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void csr_spmm_balanced_kernel(
    GM_ADDR row_ptr, GM_ADDR col_idx, GM_ADDR values, GM_ADDR B_mat, GM_ADDR C_out,
    int32_t M, int32_t K, int32_t N, int32_t NNZ) {
    // Starter stub: implement Ascend C load-balanced CSR SpMM kernel here.
}

void launch_csr_spmm_balanced(
    uint32_t blockDim, void* stream,
    void* row_ptr, void* col_idx, void* values, void* B_mat, void* C_out,
    int32_t M, int32_t K, int32_t N, int32_t NNZ) {
    csr_spmm_balanced_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(row_ptr), reinterpret_cast<uint8_t*>(col_idx),
        reinterpret_cast<uint8_t*>(values), reinterpret_cast<uint8_t*>(B_mat),
        reinterpret_cast<uint8_t*>(C_out), M, K, N, NNZ);
}
