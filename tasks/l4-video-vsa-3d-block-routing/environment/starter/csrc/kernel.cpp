#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void vsa_pack_pool_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
    GM_ADDR q_pool, GM_ADDR k_pool,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX) {}

extern "C" __global__ __aicore__ void vsa_route_attn_kernel(
    GM_ADDR q_cub, GM_ADDR k_cub, GM_ADDR v_cub,
    GM_ADDR q_pool, GM_ADDR k_pool, GM_ADDR out,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX, int64_t K_eff) {}

void launch_vsa_pack_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX) {
    vsa_pack_pool_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q_cub), reinterpret_cast<uint8_t*>(k_cub), reinterpret_cast<uint8_t*>(v_cub),
        reinterpret_cast<uint8_t*>(q_pool), reinterpret_cast<uint8_t*>(k_pool),
        BH, T, Y, X, NT, NY, NX);
}

void launch_vsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q_cub, void* k_cub, void* v_cub,
    void* q_pool, void* k_pool, void* out,
    int64_t BH, int64_t T, int64_t Y, int64_t X,
    int64_t NT, int64_t NY, int64_t NX, int64_t K_eff) {
    vsa_route_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_cub), reinterpret_cast<uint8_t*>(k_cub), reinterpret_cast<uint8_t*>(v_cub),
        reinterpret_cast<uint8_t*>(q_pool), reinterpret_cast<uint8_t*>(k_pool), reinterpret_cast<uint8_t*>(out),
        BH, T, Y, X, NT, NY, NX, K_eff);
}
