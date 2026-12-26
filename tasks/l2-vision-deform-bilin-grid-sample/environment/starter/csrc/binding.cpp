#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"

at::Tensor deform_bilinear_grid_sample(
    at::Tensor feat, at::Tensor grid, at::Tensor attn_weights) {
    TORCH_CHECK(false, "Not implemented yet");
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("deform_bilinear_grid_sample", &deform_bilinear_grid_sample,
          "Ascend C Channels-Last Deformable Bilinear Grid Sample");
}
