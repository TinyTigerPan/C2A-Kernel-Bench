#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void nerfacc_octree_raymarch_kernel(
    GM_ADDR rays_o, GM_ADDR rays_d, GM_ADDR t_min, GM_ADDR t_max,
    GM_ADDR occ_bitfield, GM_ADDR aabb,
    GM_ADDR t_starts, GM_ADDR t_ends, GM_ADDR n_samples,
    int32_t R, int32_t G, float step_size, int32_t max_steps) {
    // Starter stub: implement Ascend C 3D Occupancy-Grid DDA Ray Marching here.
}

void launch_nerfacc_octree_raymarch(
    uint32_t blockDim, void* stream,
    void* rays_o, void* rays_d, void* t_min, void* t_max,
    void* occ_bitfield, void* aabb,
    void* t_starts, void* t_ends, void* n_samples,
    int32_t R, int32_t G, float step_size, int32_t max_steps) {
    nerfacc_octree_raymarch_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(rays_o), reinterpret_cast<uint8_t*>(rays_d),
        reinterpret_cast<uint8_t*>(t_min), reinterpret_cast<uint8_t*>(t_max),
        reinterpret_cast<uint8_t*>(occ_bitfield), reinterpret_cast<uint8_t*>(aabb),
        reinterpret_cast<uint8_t*>(t_starts), reinterpret_cast<uint8_t*>(t_ends),
        reinterpret_cast<uint8_t*>(n_samples),
        R, G, step_size, max_steps);
}
