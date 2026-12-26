#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"

void gdn_decode_16bit(
    at::Tensor mixed_qkv, at::Tensor a, at::Tensor b,
    at::Tensor a_log, at::Tensor dt_bias,
    at::Tensor state_indices, at::Tensor cu_seqlens,
    at::Tensor num_accepted_tokens, at::Tensor state,
    at::Tensor output_gate, at::Tensor norm_weight, at::Tensor out,
    int64_t H, int64_t HV, double scale, double norm_eps, bool use_sigmoid_gate) {
    TORCH_CHECK(false, "Not implemented yet");
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("gdn_decode_16bit", &gdn_decode_16bit, "Ascend C GDN MTP 16-bit Decode");
}
