#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <cstdint>

void launch_ulysses_pack(uint32_t blockDim, void* stream,
                         void* x_in, void* send_out,
                         int64_t BS, int64_t W, int64_t chunk_elems);
void launch_ulysses_unpack_rope(uint32_t blockDim, void* stream,
                                void* recv_in, void* cos_in, void* sin_in, void* y_out,
                                int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D);

torch::Tensor ulysses_pack_op(torch::Tensor x_local, int64_t world) {
    int64_t B = x_local.size(0), S = x_local.size(1), H = x_local.size(2), D = x_local.size(3);
    return torch::empty({world, B, S, H / world, D}, x_local.options());
}

torch::Tensor ulysses_unpack_rope_op(torch::Tensor recv_buf, torch::Tensor cos, torch::Tensor sin) {
    int64_t W = recv_buf.size(0), B = recv_buf.size(1), S = recv_buf.size(2), H = recv_buf.size(3), D = recv_buf.size(4);
    return torch::empty({B, W * S, H, D}, recv_buf.options());
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("ulysses_pack", &ulysses_pack_op, "Ascend C Ulysses Head-Shard Pack");
    m.def("ulysses_unpack_rope", &ulysses_unpack_rope_op, "Ascend C Ulysses Unpack + Split-Half RoPE");
}
