#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void poincare_precompute_kv_kernel(
    GM_ADDR k, GM_ADDR v, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR kt_buf,
    int64_t BH, int64_t N, int64_t D, float c) {}

extern "C" __global__ __aicore__ void poincare_attn_kernel(
    GM_ADDR q, GM_ADDR kt_buf, GM_ADDR nk_buf, GM_ADDR gamma_buf, GM_ADDR vkg_buf, GM_ADDR out,
    int64_t BH, int64_t N, int64_t D, float beta, float c) {}

void launch_poincare_precompute_kv(
    uint32_t blockDim, void* stream,
    void* k, void* v,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* kt_buf,
    int64_t BH, int64_t N, int64_t D, float c) {
    poincare_precompute_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(k), reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(nk_buf), reinterpret_cast<uint8_t*>(gamma_buf),
        reinterpret_cast<uint8_t*>(vkg_buf), reinterpret_cast<uint8_t*>(kt_buf),
        BH, N, D, c);
}

void launch_poincare_attn(
    uint32_t blockDim, void* stream,
    void* q, void* kt_buf,
    void* nk_buf, void* gamma_buf, void* vkg_buf, void* out,
    int64_t BH, int64_t N, int64_t D, float beta, float c) {
    poincare_attn_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(kt_buf),
        reinterpret_cast<uint8_t*>(nk_buf), reinterpret_cast<uint8_t*>(gamma_buf),
        reinterpret_cast<uint8_t*>(vkg_buf), reinterpret_cast<uint8_t*>(out),
        BH, N, D, beta, c);
}
