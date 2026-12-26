#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_nvdiffrast_antialias_silhouette(
    uint32_t blockDim, void* stream,
    void* color, void* rast_tri_id, void* pos_clip, void* tri_idx, void* out,
    int32_t B, int32_t H, int32_t W, int32_t C, int32_t V, int32_t T);

torch::Tensor nvdiffrast_antialias_silhouette_op(
    torch::Tensor color,
    torch::Tensor rast_tri_id,
    torch::Tensor pos_clip,
    torch::Tensor tri_idx) {
    int32_t B = static_cast<int32_t>(color.size(0));
    int32_t H = static_cast<int32_t>(color.size(1));
    int32_t W = static_cast<int32_t>(color.size(2));
    int32_t C = static_cast<int32_t>(color.size(3));
    int32_t V = static_cast<int32_t>(pos_clip.size(0));
    int32_t T = static_cast<int32_t>(tri_idx.size(0));
    auto out = torch::empty_like(color);
    if (B == 0 || H == 0 || W == 0 || C == 0) return out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B * H, 40));
    launch_nvdiffrast_antialias_silhouette(
        blockDim, stream,
        color.data_ptr(), rast_tri_id.data_ptr(), pos_clip.data_ptr(), tri_idx.data_ptr(), out.data_ptr(),
        B, H, W, C, V, T);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("nvdiffrast_antialias_silhouette", &nvdiffrast_antialias_silhouette_op, "nvdiffrast Silhouette Antialias Ascend C");
}
