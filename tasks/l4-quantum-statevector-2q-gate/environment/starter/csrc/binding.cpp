#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_quantum_statevector_2q_gate(
    uint32_t blockDim, void* stream,
    void* sv_re, void* sv_im, void* gate_re, void* gate_im,
    void* out_re, void* out_im,
    int64_t N, int32_t target0, int32_t target1, int64_t ctrl_mask);

std::tuple<torch::Tensor, torch::Tensor> quantum_statevector_2q_gate_op(
    torch::Tensor sv_re,
    torch::Tensor sv_im,
    torch::Tensor gate_re,
    torch::Tensor gate_im,
    int64_t target0,
    int64_t target1,
    int64_t ctrl_mask) {
    int64_t N = sv_re.numel();
    auto opts = sv_re.options().dtype(torch::kFloat32);
    auto out_re = torch::empty_like(sv_re, opts);
    auto out_im = torch::empty_like(sv_im, opts);
    if (N < 4) return {out_re, out_im};
    auto sr_c = sv_re.contiguous();
    auto si_c = sv_im.contiguous();
    auto gr_c = gate_re.contiguous();
    auto gi_c = gate_im.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = (N < 32) ? 1u : static_cast<uint32_t>(std::min<int64_t>(N >> 5, 40));
    if (blockDim < 1u) blockDim = 1u;
    launch_quantum_statevector_2q_gate(
        blockDim, stream,
        sr_c.data_ptr(), si_c.data_ptr(), gr_c.data_ptr(), gi_c.data_ptr(),
        out_re.data_ptr(), out_im.data_ptr(),
        N, static_cast<int32_t>(target0), static_cast<int32_t>(target1), ctrl_mask);
    return {out_re, out_im};
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("quantum_statevector_2q_gate", &quantum_statevector_2q_gate_op, "Multi-Control 2-Qubit Unitary Statevector Gate Ascend C");
}
