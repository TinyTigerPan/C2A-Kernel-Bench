#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_binning_count_hist(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* tiles_per_gauss, void* core_hist,
    int32_t N, int32_t tile_w, int32_t tile_h, int32_t tile_size);

void launch_binning_prefix_sum(
    uint32_t blockDim, void* stream,
    void* core_hist, void* core_write_off, void* isect_offsets,
    int32_t num_cores, int32_t num_tiles);

void launch_binning_scatter(
    uint32_t blockDim, void* stream,
    void* means2d, void* radii, void* depths, void* core_write_off,
    void* isect_gauss_ids, void* isect_depth_bits,
    int32_t N, int32_t M, int32_t tile_w, int32_t tile_h, int32_t tile_size);

void launch_binning_radix_sort(
    uint32_t blockDim, void* stream,
    void* isect_offsets, void* isect_depth_bits, void* isect_gauss_ids,
    int32_t num_tiles, int32_t M);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> gsplat_tile_binning_op(
    torch::Tensor means2d, torch::Tensor radii, torch::Tensor depths,
    int64_t tile_width, int64_t tile_height, int64_t tile_size) {
    int32_t N = static_cast<int32_t>(means2d.size(0));
    int32_t tw = static_cast<int32_t>(tile_width);
    int32_t th = static_cast<int32_t>(tile_height);
    int32_t ts = static_cast<int32_t>(tile_size);
    int32_t num_tiles = tw * th;

    auto opts_i32 = radii.options().dtype(torch::kInt32);
    auto tiles_per_gauss = torch::zeros({N}, opts_i32);
    auto isect_offsets = torch::zeros({num_tiles + 1}, opts_i32);
    if (N == 0 || num_tiles == 0) {
        return std::make_tuple(tiles_per_gauss, isect_offsets, torch::empty({0}, opts_i32));
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t num_cores = static_cast<uint32_t>(std::min<int32_t>(N, 40));
    auto core_hist = torch::zeros({static_cast<int64_t>(num_cores), num_tiles}, opts_i32);
    auto core_write_off = torch::zeros({static_cast<int64_t>(num_cores), num_tiles}, opts_i32);

    launch_binning_count_hist(
        num_cores, stream,
        means2d.data_ptr(), radii.data_ptr(),
        tiles_per_gauss.data_ptr(), core_hist.data_ptr(),
        N, tw, th, ts);

    launch_binning_prefix_sum(
        1, stream,
        core_hist.data_ptr(), core_write_off.data_ptr(), isect_offsets.data_ptr(),
        static_cast<int32_t>(num_cores), num_tiles);

    int32_t M = isect_offsets[num_tiles].item<int32_t>();
    if (M == 0) {
        return std::make_tuple(tiles_per_gauss, isect_offsets, torch::empty({0}, opts_i32));
    }

    auto isect_gauss_ids = torch::empty({M}, opts_i32);
    auto isect_depth_bits = torch::empty({M}, opts_i32);

    launch_binning_scatter(
        num_cores, stream,
        means2d.data_ptr(), radii.data_ptr(), depths.data_ptr(),
        core_write_off.data_ptr(),
        isect_gauss_ids.data_ptr(), isect_depth_bits.data_ptr(),
        N, M, tw, th, ts);

    uint32_t sort_cores = static_cast<uint32_t>(std::min<int32_t>(num_tiles, 40));
    launch_binning_radix_sort(
        sort_cores, stream,
        isect_offsets.data_ptr(), isect_depth_bits.data_ptr(), isect_gauss_ids.data_ptr(),
        num_tiles, M);

    return std::make_tuple(tiles_per_gauss, isect_offsets, isect_gauss_ids);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gsplat_tile_binning", &gsplat_tile_binning_op, "3DGS Tile Binning & Radix Sort Ascend C");
}
