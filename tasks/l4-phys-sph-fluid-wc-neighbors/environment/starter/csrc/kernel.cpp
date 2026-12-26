#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void sph_pass1_kernel(
    GM_ADDR pos, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho_out, GM_ADDR pr2_out,
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos) {
    // Starter stub - implement Pass 1 Wendland-C2 density + Tait EOS
}

extern "C" __global__ __aicore__ void sph_pass2_kernel(
    GM_ADDR pos, GM_ADDR vel, GM_ADDR mass, GM_ADDR nbr_idx, GM_ADDR rho, GM_ADDR pr2, GM_ADDR accel_out,
    int64_t N, int32_t K, float h, float c0, float alpha_visc) {
    // Starter stub - implement Pass 2 pressure gradient + artificial viscosity
}

void launch_sph_fluid_wendland_c2(
    uint32_t blockDim, void* stream,
    void* pos, void* vel, void* mass, void* nbr_idx,
    void* rho_out, void* pr2_buf, void* accel_out,
    int64_t N, int32_t K, float h, float rho0, float c0, float gamma_eos, float alpha_visc) {
    sph_pass1_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(mass),
        reinterpret_cast<uint8_t*>(nbr_idx), reinterpret_cast<uint8_t*>(rho_out),
        reinterpret_cast<uint8_t*>(pr2_buf), N, K, h, rho0, c0, gamma_eos);
    sph_pass2_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pos), reinterpret_cast<uint8_t*>(vel),
        reinterpret_cast<uint8_t*>(mass), reinterpret_cast<uint8_t*>(nbr_idx),
        reinterpret_cast<uint8_t*>(rho_out), reinterpret_cast<uint8_t*>(pr2_buf),
        reinterpret_cast<uint8_t*>(accel_out), N, K, h, c0, alpha_visc);
}
