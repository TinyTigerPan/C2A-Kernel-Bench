#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void binning_count_hist_kernel(
    GM_ADDR means2d, GM_ADDR radii, GM_ADDR tiles_per_gauss, GM_ADDR core_hist,
    int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size) {}

extern "C" __global__ __aicore__ void binning_prefix_sum_kernel(
    GM_ADDR core_hist, GM_ADDR core_write_off, GM_ADDR isect_offsets,
    int32_t num_cores, int32_t num_tiles) {}

extern "C" __global__ __aicore__ void binning_scatter_kernel(
    GM_ADDR means2d, GM_ADDR radii, GM_ADDR depths, GM_ADDR core_write_off,
    GM_ADDR isect_gauss_ids, GM_ADDR isect_depth_bits,
    int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size) {}

extern "C" __global__ __aicore__ void binning_radix_sort_kernel(
    GM_ADDR isect_offsets, GM_ADDR isect_depth_bits, GM_ADDR isect_gauss_ids,
    int32_t num_tiles, int32_t M) {}

void launch_binning_count_hist(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* tiles_per_gauss, void* core_hist,
    int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    binning_count_hist_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(tiles_per_gauss), reinterpret_cast<uint8_t*>(core_hist),
        N, tile_w, tile_h, tile_size);
}

void launch_binning_prefix_sum(
    uint32_t blockDim, void* stream,
    void* core_hist, void* core_write_off, void* isect_offsets,
    int32_t num_cores, int32_t num_tiles) {
    binning_prefix_sum_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(core_hist), reinterpret_cast<uint8_t*>(core_write_off),
        reinterpret_cast<uint8_t*>(isect_offsets), num_cores, num_tiles);
}

void launch_binning_scatter(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* depths, void* core_write_off,
    void* isect_gauss_ids, void* isect_depth_bits,
    int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size) {
    binning_scatter_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(means2d), reinterpret_cast<uint8_t*>(radii),
        reinterpret_cast<uint8_t*>(depths), reinterpret_cast<uint8_t*>(core_write_off),
        reinterpret_cast<uint8_t*>(isect_gauss_ids), reinterpret_cast<uint8_t*>(isect_depth_bits),
        N, M, tile_w, tile_h, tile_size);
}

void launch_binning_radix_sort(
    uint32_t blockDim, void* stream,
    void* isect_offsets, void* isect_depth_bits, void* isect_gauss_ids,
    int32_t num_tiles, int32_t M) {
    binning_radix_sort_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(isect_offsets), reinterpret_cast<uint8_t*>(isect_depth_bits),
        reinterpret_cast<uint8_t*>(isect_gauss_ids), num_tiles, M);
}
