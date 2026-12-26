#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"

void muse_spark_routing(at::Tensor topk_weights, at::Tensor topk_ids,
                        at::Tensor logits, at::Tensor bias,
                        double multiplier, double route_scale, double division_eps,
                        c10::optional<at::Tensor> is_padding) {
    TORCH_CHECK(false, "Not implemented yet");
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("muse_spark_routing", &muse_spark_routing, "Ascend C Muse Spark MoE Routing");
}
