#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_eikonal_redblack_half(
    uint32_t blockDim, void* stream,
    void* T_in, void* T_out, void* slowness,
    int32_t NZ, int32_t NY, int32_t NX, int32_t color);

torch::Tensor eikonal_redblack_3d_op(
    torch::Tensor T_init,
    torch::Tensor slowness,
    int64_t n_iters) {
    int32_t NZ = static_cast<int32_t>(T_init.size(0));
    int32_t NY = static_cast<int32_t>(T_init.size(1));
    int32_t NX = static_cast<int32_t>(T_init.size(2));
    auto T_a = T_init.clone();
    if (NZ == 0 || NY == 0 || NX == 0 || n_iters <= 0) return T_a;
    auto T_b = torch::empty_like(T_a);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(NZ * NY, 40));
    for (int64_t it = 0; it < n_iters; ++it) {
        launch_eikonal_redblack_half(
            blockDim, stream,
            T_a.data_ptr(), T_b.data_ptr(), slowness.data_ptr(),
            NZ, NY, NX, 0);
        launch_eikonal_redblack_half(
            blockDim, stream,
            T_b.data_ptr(), T_a.data_ptr(), slowness.data_ptr(),
            NZ, NY, NX, 1);
    }
    return T_a;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("eikonal_redblack_3d", &eikonal_redblack_3d_op, "3D Eikonal Red-Black Godunov Upwind Ascend C");
}
