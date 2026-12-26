#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>
#include <tuple>

namespace py = pybind11;

void launch_kmer_minimizer(
    uint32_t blockDim, void* stream,
    void* seqs_packed, void* min_hashes, void* min_pos,
    int32_t B, int32_t L_bytes, int32_t k, int32_t w);

std::tuple<torch::Tensor, torch::Tensor> kmer_minimizer_minhash_op(
    torch::Tensor seqs_packed, int64_t k, int64_t w) {
    TORCH_CHECK(seqs_packed.dim() == 2, "seqs_packed must be 2D [B, L_bytes]");
    TORCH_CHECK(seqs_packed.scalar_type() == torch::kUInt8, "seqs_packed must be uint8");
    TORCH_CHECK(seqs_packed.is_contiguous(), "seqs_packed must be contiguous");
    TORCH_CHECK(k >= 1 && k <= 31, "k must be in [1, 31]");
    int32_t B = static_cast<int32_t>(seqs_packed.size(0));
    int32_t L_bytes = static_cast<int32_t>(seqs_packed.size(1));
    int32_t L = L_bytes * 4;
    int32_t n_win = L - static_cast<int32_t>(k) - static_cast<int32_t>(w) + 2;
    TORCH_CHECK(w >= 1 && n_win >= 1, "Invalid k, w for read length L");

    auto min_hashes = torch::empty({B, n_win}, seqs_packed.options().dtype(torch::kInt64));
    auto min_pos = torch::empty({B, n_win}, seqs_packed.options().dtype(torch::kInt32));
    if (B == 0) return std::make_tuple(min_hashes, min_pos);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t win_tile = 1024;
    int64_t tiles_per_read = ((n_win % 8) == 0) ? ((n_win + win_tile - 1) / win_tile) : 1;
    uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(static_cast<int64_t>(B) * tiles_per_read, 40));
    launch_kmer_minimizer(
        blockDim, stream,
        seqs_packed.data_ptr(), min_hashes.data_ptr(), min_pos.data_ptr(),
        B, L_bytes, static_cast<int32_t>(k), static_cast<int32_t>(w));
    return std::make_tuple(min_hashes, min_pos);
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("kmer_minimizer_minhash", &kmer_minimizer_minhash_op,
          "DNA Canonical k-mer Rolling Hash + Sliding-Window Minimizer Extraction",
          py::arg("seqs_packed"), py::arg("k") = 31, py::arg("w") = 19);
}
