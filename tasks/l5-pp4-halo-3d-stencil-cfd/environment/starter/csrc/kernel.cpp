#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void stencil3d_27pt_kernel(
    GM_ADDR u_local, GM_ADDR halo_lo, GM_ADDR halo_hi, GM_ADDR weights, GM_ADDR u_next,
    int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
    // Starter stub
}

void launch_stencil3d_27pt(uint32_t blockDim, void* stream,
                           void* u_local, void* halo_lo, void* halo_hi, void* weights, void* u_next,
                           int64_t NZ, int64_t NY, int64_t NX, int64_t z_start, int64_t z_end) {
    stencil3d_27pt_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(u_local), reinterpret_cast<uint8_t*>(halo_lo),
        reinterpret_cast<uint8_t*>(halo_hi), reinterpret_cast<uint8_t*>(weights),
        reinterpret_cast<uint8_t*>(u_next), NZ, NY, NX, z_start, z_end);
}
