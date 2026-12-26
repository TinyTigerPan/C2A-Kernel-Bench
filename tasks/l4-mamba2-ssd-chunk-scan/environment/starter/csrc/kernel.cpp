#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void mamba2_ssd_chunk_scan_kernel(
    GM_ADDR x, GM_ADDR dt, GM_ADDR A, GM_ADDR B_mat, GM_ADDR C_mat, GM_ADDR D_skip,
    GM_ADDR y, GM_ADDR final_state,
    int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st, int32_t chunk_size) {
    // Starter stub: implement Ascend C Mamba-2 SSD Chunk Scan here.
}

void launch_mamba2_ssd_chunk_scan(
    uint32_t blockDim, void* stream,
    void* x, void* dt, void* A, void* B_mat, void* C_mat, void* D_skip,
    void* y, void* final_state,
    int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st, int32_t chunk_size) {
    mamba2_ssd_chunk_scan_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(dt),
        reinterpret_cast<uint8_t*>(A), reinterpret_cast<uint8_t*>(B_mat),
        reinterpret_cast<uint8_t*>(C_mat), reinterpret_cast<uint8_t*>(D_skip),
        reinterpret_cast<uint8_t*>(y), reinterpret_cast<uint8_t*>(final_state),
        B, S, H, G, P, N_st, chunk_size);
}
