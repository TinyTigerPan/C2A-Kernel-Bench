// Reference SM90 CUDA kernel for Fused Audio Per-Channel Energy Normalization (PCEN)
// Inspired by NVIDIA NeMo / torchaudio pcen_kernel.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

__global__ void audio_log_mel_pcen_kernel(
    const float* __restrict__ energy,
    const float* __restrict__ smooth_m,
    const float* __restrict__ alpha,
    const float* __restrict__ delta,
    const float* __restrict__ root_r,
    float* __restrict__ out,
    int64_t total, int64_t F, float eps) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t f = idx % F;
    float a = __ldg(&alpha[f]);
    float d = __ldg(&delta[f]);
    float r = __ldg(&root_r[f]);
    float e = energy[idx];
    float m = smooth_m[idx];

    float gain = expf(-a * logf(eps + m));
    float base = e * gain + d;
    out[idx] = expf(r * logf(base)) - expf(r * logf(d));
}

extern "C" void launch_audio_log_mel_pcen(
    const float* energy, const float* smooth_m,
    const float* alpha, const float* delta, const float* root_r,
    float* out, int64_t B, int64_t T, int64_t F, float eps, void* stream) {
    int64_t total = B * T * F;
    if (total <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    audio_log_mel_pcen_kernel<<<blocks, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        energy, smooth_m, alpha, delta, root_r, out, total, F, eps);
}
