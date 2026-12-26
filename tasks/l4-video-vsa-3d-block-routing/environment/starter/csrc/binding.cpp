#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <algorithm>
#include <cstdint>

namespace py = pybind11;

void launch_vsa_pack_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX);

void launch_vsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool, void* out,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX, int64_t K_eff);

torch::Tensor vsa_3d_block_routing_forward_op(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t topk_cuboids) {
    TORCH_CHECK(q.dim() == 6, "Expected 6D tensor [B, H, T, Y, X, D]");
    int64_t B = q.size(0), H = q.size(1), T = q.size(2), Y = q.size(3), X = q.size(4), D = q.size(5);
    TORCH_CHECK(D == 128 && T % 2 == 0 && Y % 4 == 0 && X % 4 == 0,
                "Expected D==128 and (T,Y,X) divisible by (2,4,4)");
    auto out = torch::empty_like(q);
    int64_t BH = B * H;
    int64_t NT = T / 2, NY = Y / 4, NX = X / 4;
    int64_t M = NT * NY * NX;
    if (BH == 0 || M == 0) return out;
    int64_t K_eff = std::min<int64_t>(topk_cuboids, M);

    auto bf16_opts = q.options();
    auto f32_opts = q.options().dtype(torch::kFloat32);
    auto q_cub = torch::empty({BH, M, 32, D}, bf16_opts);
    auto k_cub = torch::empty({BH, M, 32, D}, bf16_opts);
    auto v_cub = torch::empty({BH, M, 32, D}, bf16_opts);
    auto q_pool = torch::empty({BH, M, D}, f32_opts);
    auto k_pool = torch::empty({BH, M, D}, f32_opts);

    auto stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(BH * M, 40));
    launch_vsa_pack_pool(
        blocks, stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q_cub.data_ptr(), k_cub.data_ptr(), v_cub.data_ptr(),
        q_pool.data_ptr(), k_pool.data_ptr(),
        BH, T, Y, X, NT, NY, NX);
    launch_vsa_route_attn(
        blocks, stream,
        q_cub.data_ptr(), k_cub.data_ptr(), v_cub.data_ptr(),
        q_pool.data_ptr(), k_pool.data_ptr(), out.data_ptr(),
        BH, T, Y, X, NT, NY, NX, K_eff);
    return out;
}

PYBIND11_MODULE(c2a_ext, m) {
    m.def("vsa_3d_block_routing_forward", &vsa_3d_block_routing_forward_op,
          "FastVideo VSA 3D Cuboid-Pooled Video Sparse Attention");
}
