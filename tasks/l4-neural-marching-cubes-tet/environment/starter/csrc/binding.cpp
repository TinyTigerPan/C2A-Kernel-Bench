#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

namespace py = pybind11;

void launch_marching_tetrahedra(
    uint32_t blockDim, void* stream,
    void* verts, void* sdf, void* tets,
    void* tri_verts, void* tri_counts,
    int64_t V, int64_t T);

std::pair<torch::Tensor, torch::Tensor> marching_tetrahedra_op(
    torch::Tensor verts,
    torch::Tensor sdf,
    torch::Tensor tets) {
    int64_t V = verts.size(0);
    int64_t T = tets.size(0);
    auto tri_verts = torch::empty({T, 2, 3, 3}, verts.options().dtype(torch::kFloat32));
    auto tri_counts = torch::empty({T}, tets.options().dtype(torch::kInt32));
    if (T == 0) return {tri_verts, tri_counts};
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>((T + 255) / 256, 40));
    if (blockDim == 0) blockDim = 1;
    launch_marching_tetrahedra(
        blockDim, stream,
        verts.data_ptr(), sdf.data_ptr(), tets.data_ptr(),
        tri_verts.data_ptr(), tri_counts.data_ptr(), V, T);
    return {tri_verts, tri_counts};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("marching_tetrahedra_extract", &marching_tetrahedra_op, "Kaolin Marching Tetrahedra Ascend C");
}
