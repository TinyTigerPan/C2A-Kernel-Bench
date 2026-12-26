#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Native SM90 CUDA Reference: Paged KV-Cache Dynamic Per-Head INT8 Quantization & Scatter Write
// Derived from vLLM (csrc/cache_kernels.cu: reshape_and_cache_flash)

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__global__ void paged_kv_cache_int8_write_kernel(
    const __nv_bfloat16* __restrict__ key,       // [T, Hk, D]
    const __nv_bfloat16* __restrict__ value,     // [T, Hk, D]
    int8_t* __restrict__ k_cache,                // [NumBlocks, BlockSize, Hk, D]
    int8_t* __restrict__ v_cache,                // [NumBlocks, BlockSize, Hk, D]
    float* __restrict__ k_scale,                 // [NumBlocks, BlockSize, Hk]
    float* __restrict__ v_scale,                 // [NumBlocks, BlockSize, Hk]
    const int64_t* __restrict__ slot_mapping,    // [T]
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize)
{
    // 1 block per token, 1 warp per head (up to 32 heads)
    int64_t t = blockIdx.x;
    if (t >= T) return;

    int64_t slot = slot_mapping[t];
    if (slot < 0) return;

    int64_t blk = slot / BlockSize;
    int64_t off = slot % BlockSize;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    for (int64_t h = warp_id; h < Hk; h += num_warps) {
        int64_t src_base = (t * Hk + h) * D;
        int64_t dst_base = (((blk * BlockSize + off) * Hk) + h) * D;
        int64_t sc_idx   = (blk * BlockSize + off) * Hk + h;

        // Key pass 1: per-head amax
        float kmax = 0.0f;
        for (int64_t d = lane; d < D; d += 32) {
            float v = __bfloat162float(key[src_base + d]);
            kmax = fmaxf(kmax, fabsf(v));
        }
        kmax = warp_reduce_max(kmax);
        float ksc = fmaxf(kmax, 1e-6f) / 127.0f;
        float kinv = 1.0f / ksc;
        if (lane == 0) k_scale[sc_idx] = ksc;

        // Key pass 2: quantize & scatter
        for (int64_t d = lane; d < D; d += 32) {
            float v = __bfloat162float(key[src_base + d]) * kinv;
            float q = fminf(fmaxf(rintf(v), -127.0f), 127.0f);
            k_cache[dst_base + d] = static_cast<int8_t>(static_cast<int>(q));
        }

        // Value pass 1: per-head amax
        float vmax = 0.0f;
        for (int64_t d = lane; d < D; d += 32) {
            float v = __bfloat162float(value[src_base + d]);
            vmax = fmaxf(vmax, fabsf(v));
        }
        vmax = warp_reduce_max(vmax);
        float vsc = fmaxf(vmax, 1e-6f) / 127.0f;
        float vinv = 1.0f / vsc;
        if (lane == 0) v_scale[sc_idx] = vsc;

        // Value pass 2: quantize & scatter
        for (int64_t d = lane; d < D; d += 32) {
            float v = __bfloat162float(value[src_base + d]) * vinv;
            float q = fminf(fmaxf(rintf(v), -127.0f), 127.0f);
            v_cache[dst_base + d] = static_cast<int8_t>(static_cast<int>(q));
        }
    }
}

extern "C" void launch_paged_kv_cache_int8_write(
    const void* key, const void* value,
    void* k_cache, void* v_cache,
    float* k_scale, float* v_scale,
    const int64_t* slot_mapping,
    int64_t T, int64_t Hk, int64_t D, int64_t BlockSize,
    cudaStream_t stream)
{
    if (T <= 0 || Hk <= 0 || D <= 0) return;
    int warps = (Hk < 8) ? static_cast<int>(Hk) : 8;
    int threads = warps * 32;
    paged_kv_cache_int8_write_kernel<<<static_cast<unsigned int>(T), threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(key),
        reinterpret_cast<const __nv_bfloat16*>(value),
        reinterpret_cast<int8_t*>(k_cache),
        reinterpret_cast<int8_t*>(v_cache),
        k_scale, v_scale, slot_mapping, T, Hk, D, BlockSize);
}
