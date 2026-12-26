#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void dreamplace_wa_wirelength_kernel(
    GM_ADDR pin_x, GM_ADDR pin_y, GM_ADDR net_ptr, GM_ADDR net_weight,
    GM_ADDR grad_x, GM_ADDR grad_y, int32_t N_nets, int32_t P, float inv_gamma) {}

extern "C" __global__ __aicore__ void dreamplace_density_map_kernel(
    GM_ADDR cell_x, GM_ADDR cell_y, GM_ADDR cell_w, GM_ADDR cell_h,
    GM_ADDR density_map, int32_t N_cells, float bin_w, float bin_h,
    int32_t num_bins_x, int32_t num_bins_y) {}

void launch_dreamplace_wa_wirelength(
    uint32_t blockDim, void* stream,
    void* pin_x, void* pin_y, void* net_ptr, void* net_weight,
    void* grad_x, void* grad_y, int32_t N_nets, int32_t P, float inv_gamma) {
    dreamplace_wa_wirelength_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(pin_x), reinterpret_cast<uint8_t*>(pin_y),
        reinterpret_cast<uint8_t*>(net_ptr), reinterpret_cast<uint8_t*>(net_weight),
        reinterpret_cast<uint8_t*>(grad_x), reinterpret_cast<uint8_t*>(grad_y),
        N_nets, P, inv_gamma);
}

void launch_dreamplace_density_map(
    uint32_t blockDim, void* stream,
    void* cell_x, void* cell_y, void* cell_w, void* cell_h,
    void* density_map, int32_t N_cells, float bin_w, float bin_h,
    int32_t num_bins_x, int32_t num_bins_y) {
    dreamplace_density_map_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(cell_x), reinterpret_cast<uint8_t*>(cell_y),
        reinterpret_cast<uint8_t*>(cell_w), reinterpret_cast<uint8_t*>(cell_h),
        reinterpret_cast<uint8_t*>(density_map), N_cells, bin_w, bin_h, num_bins_x, num_bins_y);
}
