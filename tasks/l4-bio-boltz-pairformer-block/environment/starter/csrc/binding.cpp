#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_boltz_pairformer_block(
    uint32_t blockDim, void* stream,
    void* z,
    void* out_ap, void* out_ag, void* out_bp, void* out_bg, void* out_g,
    void* in_ap,  void* in_ag,  void* in_bp,  void* in_bg,  void* in_g,
    void* ln_out_w, void* ln_out_b,
    void* ln_in_w,  void* ln_in_b,
    void* ln_tr_w,  void* ln_tr_b,
    void* w_gate, void* w_up, void* w_down,
    void* z_out,
    int64_t B, int64_t N, int64_t C, int64_t H, float eps);

torch::Tensor boltz_pairformer_block_op(
    torch::Tensor z,
    torch::Tensor out_a_proj, torch::Tensor out_a_gate,
    torch::Tensor out_b_proj, torch::Tensor out_b_gate, torch::Tensor out_gate,
    torch::Tensor in_a_proj,  torch::Tensor in_a_gate,
    torch::Tensor in_b_proj,  torch::Tensor in_b_gate,  torch::Tensor in_gate,
    torch::Tensor ln_out_w, torch::Tensor ln_out_b,
    torch::Tensor ln_in_w,  torch::Tensor ln_in_b,
    torch::Tensor ln_tr_w,  torch::Tensor ln_tr_b,
    torch::Tensor w_gate, torch::Tensor w_up, torch::Tensor w_down,
    double eps) {
    int64_t B = z.size(0);
    int64_t N = z.size(1);
    int64_t C = z.size(3);
    int64_t H = w_gate.size(1);
    auto z_out = torch::empty_like(z);
    if (B == 0 || N == 0) return z_out;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int64_t total_rows = B * N;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_boltz_pairformer_block(
        blockDim, stream,
        z.data_ptr(),
        out_a_proj.data_ptr(), out_a_gate.data_ptr(),
        out_b_proj.data_ptr(), out_b_gate.data_ptr(), out_gate.data_ptr(),
        in_a_proj.data_ptr(),  in_a_gate.data_ptr(),
        in_b_proj.data_ptr(),  in_b_gate.data_ptr(),  in_gate.data_ptr(),
        ln_out_w.data_ptr(), ln_out_b.data_ptr(),
        ln_in_w.data_ptr(),  ln_in_b.data_ptr(),
        ln_tr_w.data_ptr(),  ln_tr_b.data_ptr(),
        w_gate.data_ptr(), w_up.data_ptr(), w_down.data_ptr(),
        z_out.data_ptr(),
        B, N, C, H, static_cast<float>(eps));
    return z_out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("boltz_pairformer_block", &boltz_pairformer_block_op, "Boltz Pairformer Super-Fused Pair Block Ascend C");
}
