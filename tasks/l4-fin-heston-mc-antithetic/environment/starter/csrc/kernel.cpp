#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void transpose_shocks_kernel(
    GM_ADDR z1, GM_ADDR z2, GM_ADDR z1_t, GM_ADDR z2_t, int32_t P_paths, int32_t N_steps) {}

extern "C" __global__ __aicore__ void heston_mc_antithetic_kernel(
    GM_ADDR spot, GM_ADDR strike, GM_ADDR barrier, GM_ADDR v0,
    GM_ADDR kappa, GM_ADDR theta, GM_ADDR xi, GM_ADDR rho, GM_ADDR r, GM_ADDR T,
    GM_ADDR z1_t, GM_ADDR z2_t, GM_ADDR partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks) {}

extern "C" __global__ __aicore__ void heston_reduce_kernel(
    GM_ADDR partial_pad, GM_ADDR r, GM_ADDR T, GM_ADDR option_price,
    int32_t B, int32_t P_paths, int32_t nChunks) {}

void launch_transpose_shocks(uint32_t blockDim, void* stream, void* z1, void* z2, void* z1_t, void* z2_t, int32_t P_paths, int32_t N_steps) {
    transpose_shocks_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(z1), reinterpret_cast<uint8_t*>(z2),
        reinterpret_cast<uint8_t*>(z1_t), reinterpret_cast<uint8_t*>(z2_t), P_paths, N_steps);
}

void launch_heston_mc_antithetic(
    uint32_t blockDim, void* stream,
    void* spot, void* strike, void* barrier, void* v0,
    void* kappa, void* theta, void* xi, void* rho, void* r, void* T,
    void* z1_t, void* z2_t, void* partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks) {
    heston_mc_antithetic_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(spot), reinterpret_cast<uint8_t*>(strike),
        reinterpret_cast<uint8_t*>(barrier), reinterpret_cast<uint8_t*>(v0),
        reinterpret_cast<uint8_t*>(kappa), reinterpret_cast<uint8_t*>(theta),
        reinterpret_cast<uint8_t*>(xi), reinterpret_cast<uint8_t*>(rho),
        reinterpret_cast<uint8_t*>(r), reinterpret_cast<uint8_t*>(T),
        reinterpret_cast<uint8_t*>(z1_t), reinterpret_cast<uint8_t*>(z2_t),
        reinterpret_cast<uint8_t*>(partial_pad), B, P_paths, N_steps, nChunks);
}

void launch_heston_reduce(uint32_t blockDim, void* stream, void* partial_pad, void* r, void* T, void* option_price, int32_t B, int32_t P_paths, int32_t nChunks) {
    heston_reduce_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_pad), reinterpret_cast<uint8_t*>(r),
        reinterpret_cast<uint8_t*>(T), reinterpret_cast<uint8_t*>(option_price), B, P_paths, nChunks);
}
