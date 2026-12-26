#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void mamba2_state_prefix_kernel(
    GM_ADDR all_states, GM_ADDR all_decays, GM_ADDR h_init, GM_ADDR final_state,
    int64_t W, int64_t BH, int64_t PN, int64_t rank) {
    // Starter stub
}

extern "C" __global__ __aicore__ void mamba2_boundary_correct_kernel(
    GM_ADDR y_local, GM_ADDR C_local, GM_ADDR dA_cumsum, GM_ADDR h_init, GM_ADDR y_global,
    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
    // Starter stub
}

void launch_mamba2_state_prefix(uint32_t blockDim, void* stream,
                                void* all_states, void* all_decays, void* h_init, void* final_state,
                                int64_t W, int64_t BH, int64_t PN, int64_t rank) {
    mamba2_state_prefix_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(all_states), reinterpret_cast<uint8_t*>(all_decays),
        reinterpret_cast<uint8_t*>(h_init), reinterpret_cast<uint8_t*>(final_state),
        W, BH, PN, rank);
}

void launch_mamba2_boundary_correct(uint32_t blockDim, void* stream,
                                    void* y_local, void* C_local, void* dA_cumsum, void* h_init, void* y_global,
                                    int64_t B, int64_t S, int64_t H, int64_t P, int64_t N_st) {
    mamba2_boundary_correct_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(y_local), reinterpret_cast<uint8_t*>(C_local),
        reinterpret_cast<uint8_t*>(dA_cumsum), reinterpret_cast<uint8_t*>(h_init),
        reinterpret_cast<uint8_t*>(y_global), B, S, H, P, N_st);
}
