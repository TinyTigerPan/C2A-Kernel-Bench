#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_ccl3d_slice2d(
    uint32_t blockDim, void* stream,
    void* mask, void* slice_cid, void* comp_min, void* slice_counts,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps);

void launch_ccl3d_merge(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* comp_min, void* slice_counts,
    void* slice_offsets, void* comp_final, void* gm_parent,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps);

void launch_ccl3d_relabel(
    uint32_t blockDim, void* stream,
    void* slice_cid, void* slice_counts, void* slice_offsets, void* comp_final, void* labels,
    int32_t B, int32_t D, int32_t H, int32_t W, int32_t max_slice_comps);

torch::Tensor ccl_3d_voxel_union_find_op(torch::Tensor mask) {
    TORCH_CHECK(mask.dim() == 4, "mask must be 4D [B, D, H, W]");
    TORCH_CHECK(mask.scalar_type() == torch::kUInt8, "mask must be uint8");
    TORCH_CHECK(mask.is_contiguous(), "mask must be contiguous");
    int32_t B = static_cast<int32_t>(mask.size(0));
    int32_t D = static_cast<int32_t>(mask.size(1));
    int32_t H = static_cast<int32_t>(mask.size(2));
    int32_t W = static_cast<int32_t>(mask.size(3));
    TORCH_CHECK(H * W <= 16384, "H * W must be <= 16384");

    auto i32_opts = mask.options().dtype(torch::kInt32);
    auto labels = torch::empty({B, D, H, W}, i32_opts);
    if (B == 0 || D == 0 || H == 0 || W == 0) return labels;

    int32_t max_slice_comps = ((H + 1) / 2) * ((W + 1) / 2);
    max_slice_comps = ((max_slice_comps + 7) / 8) * 8; // 32B aligned
    if (max_slice_comps < 8) max_slice_comps = 8;

    auto slice_cid = torch::empty({B, D, H, W}, i32_opts);
    auto comp_min = torch::empty({B, D, max_slice_comps}, i32_opts);
    auto slice_counts = torch::empty({B * D * 8}, i32_opts);
    auto slice_offsets = torch::empty({B * D * 8}, i32_opts);
    auto comp_final = torch::empty({B, D * max_slice_comps}, i32_opts);
    auto gm_parent = torch::empty({B, D * max_slice_comps}, i32_opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t sliceBlocks = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(B) * D, 40));
    uint32_t mergeBlocks = static_cast<uint32_t>(std::min<int64_t>(B, 40));

    launch_ccl3d_slice2d(
        sliceBlocks, stream,
        mask.data_ptr(), slice_cid.data_ptr(), comp_min.data_ptr(), slice_counts.data_ptr(),
        B, D, H, W, max_slice_comps);
    launch_ccl3d_merge(
        mergeBlocks, stream,
        slice_cid.data_ptr(), comp_min.data_ptr(), slice_counts.data_ptr(),
        slice_offsets.data_ptr(), comp_final.data_ptr(), gm_parent.data_ptr(),
        B, D, H, W, max_slice_comps);
    launch_ccl3d_relabel(
        sliceBlocks, stream,
        slice_cid.data_ptr(), slice_counts.data_ptr(), slice_offsets.data_ptr(),
        comp_final.data_ptr(), labels.data_ptr(),
        B, D, H, W, max_slice_comps);
    return labels;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("ccl_3d_voxel_union_find", &ccl_3d_voxel_union_find_op,
          "3D 26-Connected Component Labeling with canonical minimum-voxel-index root");
}
