#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

void launch_audio_log_mel_pcen(
    uint32_t blockDim, void* stream,
    void* energy, void* smooth_m, void* alpha, void* delta, void* root_r, void* out,
    int64_t B, int64_t T, int64_t F, float eps);

torch::Tensor audio_log_mel_pcen_op(
    torch::Tensor energy,
    torch::Tensor smooth_m,
    torch::Tensor alpha,
    torch::Tensor delta,
    torch::Tensor root_r,
    double eps) {
    int64_t B = energy.size(0);
    int64_t T = energy.size(1);
    int64_t F = energy.size(2);
    auto out = torch::empty_like(energy);
    int64_t total_rows = B * T;
    if (total_rows == 0 || F == 0) {
        return out;
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(total_rows, 40));
    launch_audio_log_mel_pcen(
        blockDim, stream,
        energy.data_ptr(), smooth_m.data_ptr(),
        alpha.data_ptr(), delta.data_ptr(), root_r.data_ptr(),
        out.data_ptr(), B, T, F, static_cast<float>(eps));
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("audio_log_mel_pcen", &audio_log_mel_pcen_op, "Fused Audio Log-Mel PCEN Ascend C");
}
