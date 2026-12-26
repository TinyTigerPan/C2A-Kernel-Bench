// Reference CUDA kernels modeled after flashinfer-ai/flashinfer
// include/flashinfer/comm/ulysses_all_to_all.cuh
// DeepSpeed-Ulysses SP=4 Fused Pack -> AllToAll -> Unpack + Split-Half RoPE
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace flashinfer {
namespace comm {

__global__ void ulysses_pack_kernel(
    const __nv_bfloat16* __restrict__ x_local,   // [B, S_loc, W, H_loc, D]
    __nv_bfloat16* __restrict__ send_buf,        // [W, B, S_loc, H_loc, D]
    int64_t BS, int64_t W, int64_t chunk_elems) {
  int64_t idx = blockIdx.x;
  if (idx >= BS * W) return;
  int64_t bs = idx / W;
  int64_t w = idx % W;
  const __nv_bfloat16* src = x_local + (bs * W + w) * chunk_elems;
  __nv_bfloat16* dst = send_buf + (w * BS + bs) * chunk_elems;
  for (int64_t i = threadIdx.x; i < chunk_elems; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void ulysses_unpack_rope_kernel(
    const __nv_bfloat16* __restrict__ recv_buf,  // [W, B, S_loc, H_loc, D]
    const float* __restrict__ cos_tab,           // [W * S_loc, D/2]
    const float* __restrict__ sin_tab,           // [W * S_loc, D/2]
    __nv_bfloat16* __restrict__ y_local,         // [B, W * S_loc, H_loc, D]
    int64_t W, int64_t B, int64_t S_loc, int64_t H_loc, int64_t D) {
  int64_t tok = blockIdx.x;
  int64_t total_toks = B * W * S_loc;
  if (tok >= total_toks) return;
  int64_t b = tok / (W * S_loc);
  int64_t rem = tok % (W * S_loc);
  int64_t src_r = rem / S_loc;
  int64_t s_loc = rem % S_loc;
  int64_t s_full = src_r * S_loc + s_loc;
  int64_t half_d = D / 2;

  const __nv_bfloat16* in_base = recv_buf + (((src_r * B + b) * S_loc + s_loc) * H_loc) * D;
  __nv_bfloat16* out_base = y_local + ((b * (W * S_loc) + s_full) * H_loc) * D;
  const float* c_ptr = cos_tab + s_full * half_d;
  const float* s_ptr = sin_tab + s_full * half_d;

  for (int64_t idx = threadIdx.x; idx < H_loc * half_d; idx += blockDim.x) {
    int64_t h = idx / half_d;
    int64_t d = idx % half_d;
    float x0 = __bfloat162float(in_base[h * D + d]);
    float x1 = __bfloat162float(in_base[h * D + half_d + d]);
    float c = c_ptr[d];
    float s = s_ptr[d];
    out_base[h * D + d] = __float2bfloat16(x0 * c - x1 * s);
    out_base[h * D + half_d + d] = __float2bfloat16(x0 * s + x1 * c);
  }
}

}  // namespace comm
}  // namespace flashinfer
