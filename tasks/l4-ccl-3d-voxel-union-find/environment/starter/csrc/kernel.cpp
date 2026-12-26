#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

extern "C" __global__ __aicore__ void ccl3d_slice2d_kernel(
    GM_ADDR mask, GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {}

extern "C" __global__ __aicore__ void ccl3d_merge_kernel(
    GM_ADDR slice_cid, GM_ADDR comp_min, GM_ADDR slice_counts,
    GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR gm_parent,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {}

extern "C" __global__ __aicore__ void ccl3d_relabel_kernel(
    GM_ADDR slice_cid, GM_ADDR slice_counts, GM_ADDR slice_offsets, GM_ADDR comp_final, GM_ADDR labels,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {}

void launch_ccl3d_slice2d(
    uint32_t blockDim, void* stream,
    void* mask, void* slice_cid, void* comp_min, void* slice_counts,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_slice2d_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mask), reinterpret_cast<uint8_t*>(slice_cid),
        reinterpret_cast<uint8_t*>(comp_min), reinterpret_cast<uint8_t*>(slice_counts),
        B, D, H, W, max_slice_comps);
}

void launch_ccl3d_merge(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* comp_min, void* slice_counts,
    void* slice_offsets, void* comp_final, void* gm_parent,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_merge_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(slice_cid), reinterpret_cast<uint8_t*>(comp_min),
        reinterpret_cast<uint8_t*>(slice_counts), reinterpret_cast<uint8_t*>(slice_offsets),
        reinterpret_cast<uint8_t*>(comp_final), reinterpret_cast<uint8_t*>(gm_parent),
        B, D, H, W, max_slice_comps);
}

void launch_ccl3d_relabel(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* slice_counts, void* slice_offsets, void* comp_final, void* labels,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps) {
    ccl3d_relabel_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(slice_cid), reinterpret_cast<uint8_t*>(slice_counts),
        reinterpret_cast<uint8_t*>(slice_offsets), reinterpret_cast<uint8_t*>(comp_final),
        reinterpret_cast<uint8_t*>(labels), B, D, H, W, max_slice_comps);
}
