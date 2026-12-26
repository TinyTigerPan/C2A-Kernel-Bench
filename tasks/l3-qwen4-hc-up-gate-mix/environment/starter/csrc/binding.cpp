#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"

void qwen4_exp_hc_up_gate_mix(at::Tensor out, at::Tensor lowrank,
                              at::Tensor xn, at::Tensor w_up) {
    TORCH_CHECK(false, "Not implemented yet");
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("qwen4_exp_hc_up_gate_mix", &qwen4_exp_hc_up_gate_mix, "Ascend C Qwen4 HC Up Gate Mix");
}
