#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void amr_morton_prolong_kernel(
    GM_ADDR sorted_codes, GM_ADDR coarse_u, GM_ADDR query_coords, GM_ADDR fine_u,
    int32_t N, int32_t Q, int32_t C) {
    // TODO: Implement 64-bit Morton bit-interleaving, 7-point neighbor binary search,
    // and MinMod slope-limited prolongation.
}

void launch_amr_morton_prolong(
    uint32_t blockDim, void* stream,
    void* sorted_codes, void* coarse_u, void* query_coords, void* fine_u,
    int32_t N, int32_t Q, int32_t C) {
    amr_morton_prolong_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(sorted_codes),
        reinterpret_cast<uint8_t*>(coarse_u),
        reinterpret_cast<uint8_t*>(query_coords),
        reinterpret_cast<uint8_t*>(fine_u),
        N, Q, C);
}
