#include "kernel_operator.h"
#include <cstdint>

extern "C" __global__ __aicore__ void minimax_m3_qknorm_rope_kv_kernel(
    GM_ADDR qkv, GM_ADDR q_nw, GM_ADDR k_nw, GM_ADDR iq_nw, GM_ADDR ik_nw,
    GM_ADDR cos_sin, GM_ADDR positions, GM_ADDR slot_map,
    GM_ADDR q_out, GM_ADDR index_q_out, GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR index_k_cache,
    int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
    int64_t rotary_dim, int64_t block_size, float eps) {
    // Starter stub: implement Ascend C MiniMax-M3 QKNorm + Partial RoPE + Paged KV kernel here.
}

void launch_minimax_m3_qknorm_rope_kv(
    uint32_t blockDim, void* stream,
    void* qkv, void* q_nw, void* k_nw, void* iq_nw, void* ik_nw,
    void* cos_sin, void* positions, void* slot_map,
    void* q_out, void* index_q_out, void* k_cache, void* v_cache, void* index_k_cache,
    int64_t M, int64_t n_q, int64_t n_kv, int64_t n_iq,
    int64_t rotary_dim, int64_t block_size, float eps) {
    minimax_m3_qknorm_rope_kv_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(qkv), reinterpret_cast<uint8_t*>(q_nw),
        reinterpret_cast<uint8_t*>(k_nw), reinterpret_cast<uint8_t*>(iq_nw),
        reinterpret_cast<uint8_t*>(ik_nw), reinterpret_cast<uint8_t*>(cos_sin),
        reinterpret_cast<uint8_t*>(positions), reinterpret_cast<uint8_t*>(slot_map),
        reinterpret_cast<uint8_t*>(q_out), reinterpret_cast<uint8_t*>(index_q_out),
        reinterpret_cast<uint8_t*>(k_cache), reinterpret_cast<uint8_t*>(v_cache),
        reinterpret_cast<uint8_t*>(index_k_cache),
        M, n_q, n_kv, n_iq, rotary_dim, block_size, eps);
}
