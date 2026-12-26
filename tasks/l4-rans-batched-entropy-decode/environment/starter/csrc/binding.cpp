#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_rans_decode(
    uint32_t blockDim, void* stream,
    void* stream_bytes, void* init_state, void* stream_pos, void* cdf, void* symbols,
    int32_t B, int32_t max_bytes, int32_t n_syms);

torch::Tensor rans_batched_entropy_decode_op(
    torch::Tensor stream_bytes, torch::Tensor init_state,
    torch::Tensor stream_pos, torch::Tensor cdf, int64_t n_syms) {
    TORCH_CHECK(stream_bytes.dim() == 2 && stream_bytes.scalar_type() == torch::kUInt8 && stream_bytes.is_contiguous());
    TORCH_CHECK(init_state.dim() == 1 && init_state.scalar_type() == torch::kInt64 && init_state.is_contiguous());
    TORCH_CHECK(stream_pos.dim() == 1 && stream_pos.scalar_type() == torch::kInt32 && stream_pos.is_contiguous());
    TORCH_CHECK(cdf.dim() == 1 && cdf.size(0) == 257 && cdf.scalar_type() == torch::kInt32 && cdf.is_contiguous());
    int32_t B = static_cast<int32_t>(stream_bytes.size(0));
    int32_t max_bytes = static_cast<int32_t>(stream_bytes.size(1));
    TORCH_CHECK(init_state.size(0) == B && stream_pos.size(0) == B);
    TORCH_CHECK(n_syms >= 0 && n_syms <= 2048);

    auto symbols = torch::empty({B, n_syms}, stream_bytes.options().dtype(torch::kUInt8));
    if (B == 0 || n_syms == 0) return symbols;

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t lane_tile = 32;
    int64_t n_tiles = (B + lane_tile - 1) / lane_tile;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(n_tiles, 40));
    launch_rans_decode(
        blockDim, stream,
        stream_bytes.data_ptr(), init_state.data_ptr(), stream_pos.data_ptr(),
        cdf.data_ptr(), symbols.data_ptr(),
        B, max_bytes, static_cast<int32_t>(n_syms));
    return symbols;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("rans_batched_entropy_decode", &rans_batched_entropy_decode_op,
          "Interleaved Batched rANS Range Asymmetric Numeral Systems Entropy Decoder");
}
