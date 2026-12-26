#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void llsa_pool_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
    GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    // Starter stub
}

extern "C" __global__ __aicore__ void llsa_route_attn_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR q1, GM_ADDR k1, GM_ADDR v1,
    GM_ADDR q2, GM_ADDR k2, GM_ADDR v2,
    GM_ADDR out,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    // Starter stub
}

void launch_llsa_pool(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    llsa_pool_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q1), reinterpret_cast<uint8_t*>(k1), reinterpret_cast<uint8_t*>(v1),
        reinterpret_cast<uint8_t*>(q2), reinterpret_cast<uint8_t*>(k2), reinterpret_cast<uint8_t*>(v2),
        BH, N, M1, M2);
}

void launch_llsa_route_attn(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* v,
    void* q1, void* k1, void* v1,
    void* q2, void* k2, void* v2,
    void* out,
    int64_t BH, int64_t N, int64_t M1, int64_t M2) {
    llsa_route_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(q1), reinterpret_cast<uint8_t*>(k1), reinterpret_cast<uint8_t*>(v1),
        reinterpret_cast<uint8_t*>(q2), reinterpret_cast<uint8_t*>(k2), reinterpret_cast<uint8_t*>(v2),
        reinterpret_cast<uint8_t*>(out), BH, N, M1, M2);
}
