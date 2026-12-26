#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_dreamplace_wa_wirelength(
    uint32_t blockDim, void* stream,
    void* pin_x, void* pin_y, void* net_ptr, void* net_weight,
    void* grad_x, void* grad_y,
    int32_t N_nets, int32_t P, float inv_gamma);

void launch_dreamplace_density_map(
    uint32_t blockDim, void* stream,
    void* cell_x, void* cell_y, void* cell_w, void* cell_h,
    void* density_map,
    int32_t N_cells, float bin_w, float bin_h, int32_t num_bins_x, int32_t num_bins_y);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> dreamplace_electric_field_op(
    torch::Tensor pin_x, torch::Tensor pin_y,
    torch::Tensor net_ptr, torch::Tensor net_weight, double gamma,
    torch::Tensor cell_x, torch::Tensor cell_y,
    torch::Tensor cell_w, torch::Tensor cell_h,
    double bin_w, double bin_h, int64_t num_bins_x, int64_t num_bins_y) {
    int32_t P = static_cast<int32_t>(pin_x.numel());
    int32_t N_nets = static_cast<int32_t>(net_weight.numel());
    int32_t N_cells = static_cast<int32_t>(cell_x.numel());
    int32_t nbx = static_cast<int32_t>(num_bins_x);
    int32_t nby = static_cast<int32_t>(num_bins_y);
    TORCH_CHECK(gamma > 0.0, "gamma must be > 0");
    TORCH_CHECK(bin_w > 0.0 && bin_h > 0.0, "bin_w and bin_h must be > 0");
    TORCH_CHECK(nbx >= 0 && nby >= 0 && nbx <= 2048 && nby <= 2048,
        "grid size (num_bins_x, num_bins_y) must be within [0, 2048], got (", nbx, ", ", nby, ")");
    auto opts = pin_x.options().dtype(torch::kFloat32);
    auto grad_x = torch::empty({P}, opts);
    auto grad_y = torch::empty({P}, opts);
    auto density_map = torch::empty({nby, nbx}, opts);

    auto px_c = pin_x.contiguous();
    auto py_c = pin_y.contiguous();
    auto np_c = net_ptr.to(torch::kInt32).contiguous();
    auto nw_c = net_weight.contiguous();
    auto cx_c = cell_x.contiguous();
    auto cy_c = cell_y.contiguous();
    auto cw_c = cell_w.contiguous();
    auto ch_c = cell_h.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();

    if (N_nets > 0) {
        TORCH_CHECK(np_c.numel() == N_nets + 1, "net_ptr must have N_nets + 1 elements");
        auto degs = np_c.narrow(0, 1, N_nets) - np_c.narrow(0, 0, N_nets);
        int64_t max_deg = degs.max().item<int64_t>();
        int64_t min_deg = degs.min().item<int64_t>();
        TORCH_CHECK(min_deg >= 0 && max_deg <= 1024,
            "net degree must be in [0, 1024], got min=", min_deg, " max=", max_deg);
    }
    if (N_nets > 0 && P > 0) {
        uint32_t bdWa = static_cast<uint32_t>(std::min<int32_t>(N_nets, 40));
        launch_dreamplace_wa_wirelength(
            bdWa, stream,
            px_c.data_ptr(), py_c.data_ptr(), np_c.data_ptr(), nw_c.data_ptr(),
            grad_x.data_ptr(), grad_y.data_ptr(),
            N_nets, P, static_cast<float>(1.0 / gamma));
    }
    if (nbx > 0 && nby > 0) {
        uint32_t bdDm = static_cast<uint32_t>(std::min<int32_t>(nby, 40));
        launch_dreamplace_density_map(
            bdDm, stream,
            cx_c.data_ptr(), cy_c.data_ptr(), cw_c.data_ptr(), ch_c.data_ptr(),
            density_map.data_ptr(),
            N_cells, static_cast<float>(bin_w), static_cast<float>(bin_h), nbx, nby);
    }
    return {grad_x, grad_y, density_map};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("dreamplace_electric_field", &dreamplace_electric_field_op, "DREAMPlace WA Wirelength Gradient + Density Map Ascend C");
}
