#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Native SM90 CUDA Reference: Black-Scholes European Call Price + Analytical Greeks
// Derived from NVIDIA CUDA Samples (Samples/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh)

static constexpr float INV_SQRT2 = 0.70710678118654752440f;
static constexpr float INV_SQRT2PI = 0.39894228040143267794f;

__device__ __forceinline__ float cnd_as7126(float d) {
    // Abramowitz & Stegun 7.1.26 rational polynomial (max error < 1.5e-7)
    constexpr float p  = 0.3275911f;
    constexpr float a1 = 0.254829592f;
    constexpr float a2 = -0.284496736f;
    constexpr float a3 = 1.421413741f;
    constexpr float a4 = -1.453152027f;
    constexpr float a5 = 1.061405429f;

    float z = fabsf(d) * INV_SQRT2;
    float t = 1.0f / (1.0f + p * z);
    float poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    float tail = 0.5f * poly * expf(-z * z);
    return (d >= 0.0f) ? (1.0f - tail) : tail;
}

__global__ void black_scholes_greeks_kernel(
    const float* __restrict__ S,
    const float* __restrict__ K,
    const float* __restrict__ T,
    const float* __restrict__ r,
    const float* __restrict__ sigma,
    float* __restrict__ call_out,
    float* __restrict__ delta_out,
    float* __restrict__ gamma_out,
    float* __restrict__ vega_out,
    int64_t N)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < N; i += stride) {
        float s = S[i];
        float k = K[i];
        float t = T[i];
        float rate = r[i];
        float vol = sigma[i];

        float sqrtT = sqrtf(t);
        float vol_sqrtT = vol * sqrtT;
        float d1 = (logf(s / k) + (rate + 0.5f * vol * vol) * t) / vol_sqrtT;
        float d2 = d1 - vol_sqrtT;

        float Nd1 = cnd_as7126(d1);
        float Nd2 = cnd_as7126(d2);
        float pdf_d1 = expf(-0.5f * d1 * d1) * INV_SQRT2PI;

        call_out[i]  = s * Nd1 - k * expf(-rate * t) * Nd2;
        delta_out[i] = Nd1;
        gamma_out[i] = pdf_d1 / (s * vol_sqrtT);
        vega_out[i]  = s * pdf_d1 * sqrtT;
    }
}

extern "C" void launch_black_scholes_greeks(
    const float* S, const float* K, const float* T, const float* r, const float* sigma,
    float* call_out, float* delta_out, float* gamma_out, float* vega_out,
    int64_t N, cudaStream_t stream)
{
    if (N <= 0) return;
    int threads = 256;
    int blocks = static_cast<int>((N + threads - 1) / threads);
    if (blocks > 65535) blocks = 65535;
    black_scholes_greeks_kernel<<<blocks, threads, 0, stream>>>(
        S, K, T, r, sigma, call_out, delta_out, gamma_out, vega_out, N);
}
