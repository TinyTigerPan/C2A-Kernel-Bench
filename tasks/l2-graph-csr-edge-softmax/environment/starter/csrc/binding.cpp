#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_csr_edge_softmax(
    uint32_t blockDim,
    void* stream,
    uint8_t* row_ptr_gm,
    uint8_t* logits_gm,
    uint8_t* probs_gm,
    int32_t N,
    int32_t E,
    int32_t H);

torch::Tensor csr_edge_softmax_npu(const torch::Tensor& row_ptr, const torch::Tensor& logits) {
    TORCH_CHECK(row_ptr.dim() == 1 && row_ptr.numel() >= 1,
                "row_ptr must be a 1D tensor with numel >= 1");
    TORCH_CHECK(row_ptr.scalar_type() == torch::kInt32,
                "row_ptr must have dtype torch.int32");
    TORCH_CHECK(logits.dim() == 2,
                "logits must be a 2D tensor of shape [E, H]");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32,
                "logits must have dtype torch.float32");
    TORCH_CHECK(row_ptr.device() == logits.device(),
                "row_ptr and logits must be on the same NPU device");
    TORCH_CHECK(logits.device().type() == c10::DeviceType::PrivateUse1,
                "row_ptr and logits must reside on an Ascend NPU device");

    const int64_t N = row_ptr.numel() - 1;
    const int64_t E = logits.size(0);
    const int64_t H = logits.size(1);
    TORCH_CHECK(H >= 1 && H <= 64, "H must satisfy 1 <= H <= 64, got ", H);

    auto out = torch::empty({E, H}, logits.options());
    if (N == 0 || E == 0) {
        return out;
    }

    auto rp = row_ptr.contiguous();
    auto lg = logits.contiguous();
    auto stream = c10_npu::getCurrentNPUStream().stream();

    uint32_t blockDim = 40;
    if (N < static_cast<int64_t>(blockDim)) {
        blockDim = static_cast<uint32_t>(N);
    }

    launch_csr_edge_softmax(
        blockDim,
        stream,
        reinterpret_cast<uint8_t*>(rp.data_ptr<int32_t>()),
        reinterpret_cast<uint8_t*>(lg.data_ptr<float>()),
        reinterpret_cast<uint8_t*>(out.data_ptr<float>()),
        static_cast<int32_t>(N),
        static_cast<int32_t>(E),
        static_cast<int32_t>(H));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("csr_edge_softmax", &csr_edge_softmax_npu,
          "Ascend C multi-head CSR edge softmax");
}
