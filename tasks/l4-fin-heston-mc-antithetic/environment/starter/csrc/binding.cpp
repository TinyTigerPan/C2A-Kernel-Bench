#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_transpose_shocks(
    uint32_t blockDim, void* stream,
    void* z1, void* z2, void* z1_t, void* z2_t,
    int32_t P_paths, int32_t N_steps);

void launch_heston_mc_antithetic(
    uint32_t blockDim, void* stream,
    void* spot, void* strike, void* barrier, void* v0,
    void* kappa, void* theta, void* xi, void* rho, void* r, void* T,
    void* z1_t, void* z2_t, void* partial_pad,
    int32_t B, int32_t P_paths, int32_t N_steps, int32_t nChunks);

void launch_heston_reduce(
    uint32_t blockDim, void* stream,
    void* partial_pad, void* r, void* T, void* option_price,
    int32_t B, int32_t P_paths, int32_t nChunks);

torch::Tensor heston_mc_antithetic_op(
    torch::Tensor spot, torch::Tensor strike, torch::Tensor barrier,
    torch::Tensor v0, torch::Tensor kappa, torch::Tensor theta,
    torch::Tensor xi, torch::Tensor rho, torch::Tensor r, torch::Tensor T,
    torch::Tensor z1, torch::Tensor z2) {
    int32_t B = static_cast<int32_t>(spot.numel());
    int32_t P_paths = static_cast<int32_t>(z1.size(0));
    int32_t N_steps = static_cast<int32_t>(z1.size(1));
    auto opts = spot.options().dtype(torch::kFloat32);
    auto out = torch::empty({B}, opts);
    if (B == 0 || P_paths == 0 || N_steps == 0) return out;

    auto s_c = spot.contiguous(), k_c = strike.contiguous(), br_c = barrier.contiguous();
    auto v0_c = v0.contiguous(), ka_c = kappa.contiguous(), th_c = theta.contiguous();
    auto xi_c = xi.contiguous(), rh_c = rho.contiguous(), r_c = r.contiguous(), t_c = T.contiguous();
    auto z1_c = z1.contiguous(), z2_c = z2.contiguous();

    auto z1_t = torch::empty({N_steps, P_paths}, opts);
    auto z2_t = torch::empty({N_steps, P_paths}, opts);
    int32_t nChunks = (P_paths + 255) / 256;
    auto partial_pad = torch::empty({B * nChunks, 8}, opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t trBlocks = ((P_paths + 63) / 64) * ((N_steps + 63) / 64);
    uint32_t bdTr = static_cast<uint32_t>(std::min<int32_t>(trBlocks, 40));
    if (bdTr < 1u) bdTr = 1u;
    launch_transpose_shocks(bdTr, stream, z1_c.data_ptr(), z2_c.data_ptr(), z1_t.data_ptr(), z2_t.data_ptr(), P_paths, N_steps);

    uint32_t bdMc = static_cast<uint32_t>(std::min<int32_t>(B * nChunks, 40));
    if (bdMc < 1u) bdMc = 1u;
    launch_heston_mc_antithetic(
        bdMc, stream,
        s_c.data_ptr(), k_c.data_ptr(), br_c.data_ptr(), v0_c.data_ptr(),
        ka_c.data_ptr(), th_c.data_ptr(), xi_c.data_ptr(), rh_c.data_ptr(), r_c.data_ptr(), t_c.data_ptr(),
        z1_t.data_ptr(), z2_t.data_ptr(), partial_pad.data_ptr(),
        B, P_paths, N_steps, nChunks);

    launch_heston_reduce(1u, stream, partial_pad.data_ptr(), r_c.data_ptr(), t_c.data_ptr(), out.data_ptr(), B, P_paths, nChunks);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("heston_mc_antithetic", &heston_mc_antithetic_op, "Heston MC Antithetic Barrier Option Pricing Ascend C");
}
