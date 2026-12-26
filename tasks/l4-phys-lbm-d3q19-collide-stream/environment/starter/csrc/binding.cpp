#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_lbm_d3q19(
    uint32_t blockDim, void* stream,
    void* f_in, void* solid, void* f_out, void* rho_out, void* vel_out,
    int32_t NZ, int32_t NY, int32_t NX, float omega);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> lbm_d3q19_op(
    torch::Tensor f_in,
    torch::Tensor solid,
    double omega) {
    int32_t NZ = static_cast<int32_t>(f_in.size(0));
    int32_t NY = static_cast<int32_t>(f_in.size(1));
    int32_t NX = static_cast<int32_t>(f_in.size(2));
    auto opts = f_in.options().dtype(torch::kFloat32);
    auto f_out = torch::empty({NZ, NY, NX, 19}, opts);
    auto rho_out = torch::empty({NZ, NY, NX}, opts);
    auto vel_out = torch::empty({NZ, NY, NX, 3}, opts);
    if (NZ == 0 || NY == 0 || NX == 0) return {f_out, rho_out, vel_out};
    auto solid_u8 = (solid.scalar_type() == torch::kUInt8)
        ? solid.contiguous()
        : solid.to(torch::kUInt8).contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t rows = static_cast<int64_t>(NZ) * NY;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(rows, 40));
    launch_lbm_d3q19(
        blockDim, stream,
        f_in.data_ptr(), solid_u8.data_ptr(),
        f_out.data_ptr(), rho_out.data_ptr(), vel_out.data_ptr(),
        NZ, NY, NX, static_cast<float>(omega));
    return {f_out, rho_out, vel_out};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("lbm_d3q19_collide_stream", &lbm_d3q19_op, "3D LBM D3Q19 Fused Pull-Stream + BGK Collision Ascend C");
}
