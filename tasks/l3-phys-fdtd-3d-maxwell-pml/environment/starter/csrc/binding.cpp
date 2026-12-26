#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_fdtd_3d_maxwell_pml(
    uint32_t blockDim, void* stream,
    void* Ex, void* Ey, void* Ez, void* Hx, void* Hy, void* Hz,
    void* ca_e, void* cb_e, void* da_h, void* db_h,
    void* Ex_new, void* Ey_new, void* Ez_new,
    void* Hx_new, void* Hy_new, void* Hz_new,
    int32_t NZ, int32_t NY, int32_t NX);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fdtd_3d_maxwell_pml_op(
    torch::Tensor Ex, torch::Tensor Ey, torch::Tensor Ez,
    torch::Tensor Hx, torch::Tensor Hy, torch::Tensor Hz,
    torch::Tensor ca_e, torch::Tensor cb_e,
    torch::Tensor da_h, torch::Tensor db_h) {
    int32_t NZ = static_cast<int32_t>(Ex.size(0));
    int32_t NY = static_cast<int32_t>(Ex.size(1));
    int32_t NX = static_cast<int32_t>(Ex.size(2));
    auto Ex_new = torch::empty_like(Ex);
    auto Ey_new = torch::empty_like(Ey);
    auto Ez_new = torch::empty_like(Ez);
    auto Hx_new = torch::empty_like(Hx);
    auto Hy_new = torch::empty_like(Hy);
    auto Hz_new = torch::empty_like(Hz);
    if (NZ == 0 || NY == 0 || NX == 0) {
        return {Ex_new, Ey_new, Ez_new, Hx_new, Hy_new, Hz_new};
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t totalRows = NZ * NY;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(totalRows, 40));
    launch_fdtd_3d_maxwell_pml(
        blockDim, stream,
        Ex.data_ptr(), Ey.data_ptr(), Ez.data_ptr(),
        Hx.data_ptr(), Hy.data_ptr(), Hz.data_ptr(),
        ca_e.data_ptr(), cb_e.data_ptr(), da_h.data_ptr(), db_h.data_ptr(),
        Ex_new.data_ptr(), Ey_new.data_ptr(), Ez_new.data_ptr(),
        Hx_new.data_ptr(), Hy_new.data_ptr(), Hz_new.data_ptr(),
        NZ, NY, NX);
    return {Ex_new, Ey_new, Ez_new, Hx_new, Hy_new, Hz_new};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("fdtd_3d_maxwell_pml", &fdtd_3d_maxwell_pml_op, "3D Yee FDTD Maxwell PML Ascend C");
}
