#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void lbm_d3q19_kernel(
    GM_ADDR f_in, GM_ADDR solid, GM_ADDR f_out, GM_ADDR rho_out, GM_ADDR vel_out,
    int32_t NZ, int32_t NY, int32_t NX, float omega) {
    // Starter stub: implement Ascend C LBM D3Q19 collide-stream kernel here.
}

void launch_lbm_d3q19(
    uint32_t blockDim, void* stream,
    void* f_in, void* solid, void* f_out, void* rho_out, void* vel_out,
    int32_t NZ, int32_t NY, int32_t NX, float omega) {
    lbm_d3q19_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(f_in), reinterpret_cast<uint8_t*>(solid),
        reinterpret_cast<uint8_t*>(f_out), reinterpret_cast<uint8_t*>(rho_out),
        reinterpret_cast<uint8_t*>(vel_out), NZ, NY, NX, omega);
}
