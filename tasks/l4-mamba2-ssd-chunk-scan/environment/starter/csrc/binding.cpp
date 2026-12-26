#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

void launch_mamba2_ssd_chunk_scan(
    uint32_t blockDim, void* stream,
    void* x, void* dt, void* A, void* B_mat, void* C_mat, void* D_skip,
    void* y, void* final_state,
    int32_t B, int32_t S, int32_t H, int32_t G, int32_t P, int32_t N_st, int32_t chunk_size);

std::tuple<torch::Tensor, torch::Tensor> mamba2_ssd_chunk_scan_op(
    torch::Tensor x, torch::Tensor dt, torch::Tensor A,
    torch::Tensor B_mat, torch::Tensor C_mat, torch::Tensor D_skip,
    int64_t chunk_size) {
    int32_t B = static_cast<int32_t>(x.size(0));
    int32_t S = static_cast<int32_t>(x.size(1));
    int32_t H = static_cast<int32_t>(x.size(2));
    int32_t P = static_cast<int32_t>(x.size(3));
    int32_t G = static_cast<int32_t>(B_mat.size(2));
    int32_t N_st = static_cast<int32_t>(B_mat.size(3));

    auto y = torch::empty_like(x);
    auto final_state = torch::zeros({B, H, P, N_st}, dt.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0 || H == 0) {
        return std::make_tuple(y, final_state);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blockDim = static_cast<uint32_t>(std::min<int32_t>(B * H, 40));
    launch_mamba2_ssd_chunk_scan(
        blockDim, stream,
        x.data_ptr(), dt.data_ptr(), A.data_ptr(),
        B_mat.data_ptr(), C_mat.data_ptr(), D_skip.data_ptr(),
        y.data_ptr(), final_state.data_ptr(),
        B, S, H, G, P, N_st, static_cast<int32_t>(chunk_size));
    return std::make_tuple(y, final_state);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("mamba2_ssd_chunk_scan", &mamba2_ssd_chunk_scan_op, "Mamba-2 SSD Chunk Scan Ascend C");
}
