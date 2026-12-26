#ifndef KERNELS_CUH
#define KERNELS_CUH

#include "common.h"

// fast sine and cosine using hardware intrinsics
__device__ inline void fast_sincos(float x, float* s, float* c) {
    #ifdef OPT_FAST_MATH
        __sincosf(x, s, c);
    #else
        sincosf(x, s, c);
    #endif
}

// fast square root using hardware intrinsics
__device__ inline float fast_sqrt(float x) {
    #ifdef OPT_FAST_MATH
        return __fsqrt_rn(x);
    #else
        return sqrtf(x);
    #endif
}

__global__ void backprojectionKernel(
    const Complex* __restrict__ global_raw_data, 
    cudaTextureObject_t tex_raw_data,            
    const PlatformPos* __restrict__ trajectory,
    float* __restrict__ image,
    RadarConfig radar, 
    ImageConfig img_cfg
) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;

    // only calculate tid if we are actually going to use shared memory caching
    #ifdef OPT_PRECOMPUTE_TRAJECTORY
        #ifdef OPT_SHARED_MEM_CACHE
            int tid = threadIdx.y * blockDim.x + threadIdx.x; 
        #endif
    #endif

    // stay within bounds
    if (px >= img_cfg.size_x || py >= img_cfg.size_y) return;

    // pixel coordinates in meters
    float pixel_x = img_cfg.center_x + (px - img_cfg.size_x / 2.0f) * img_cfg.dx;
    float pixel_y = img_cfg.center_y + (py - img_cfg.size_y / 2.0f) * img_cfg.dy;

    float sum_i = 0.0f;
    float sum_q = 0.0f;
    float k_phase = 4.0f * PI * radar.fc / C_SPEED;
    float fs = radar.fs;
    float start_time = radar.start_time;

    // only declare shared memory if we are precomputing and caching
    #ifdef OPT_PRECOMPUTE_TRAJECTORY
        #ifdef OPT_SHARED_MEM_CACHE
            __shared__ PlatformPos s_pos;
        #endif
    #endif

    // process all pulses
    for (int p = 0; p < radar.num_pulses; ++p) {
        
        float p_x, p_y, p_z;

        // trajectory retrieval
        #ifdef OPT_PRECOMPUTE_TRAJECTORY
            // precomputed path
            #ifdef OPT_SHARED_MEM_CACHE
                // cooperative load
                if (tid == 0) s_pos = trajectory[p];
                __syncthreads();
                p_x = s_pos.x; p_y = s_pos.y; p_z = s_pos.z;
            #else
                // direct load
                PlatformPos pos = trajectory[p];
                p_x = pos.x; p_y = pos.y; p_z = pos.z;
            #endif
        #else
            // on-the-fly computation of path
            float t_slow = p / radar.prf;
            p_y = radar.platform_velocity * (t_slow - (radar.num_pulses / radar.prf) / 2.0f);
            p_x = radar.platform_x;
            p_z = radar.platform_h;
        #endif

        float dx = pixel_x - p_x;
        float dy = pixel_y - p_y;
        float dz = 0.0f - p_z;
        float R = fast_sqrt(dx*dx + dy*dy + dz*dz); 

        // sample data
        float sample_idx = (2.0f * R / C_SPEED - start_time) * fs;
        float val_r = 0.0f;
        float val_i = 0.0f;

        // check bounds
        if (sample_idx >= 0 && sample_idx < radar.num_samples - 1) {
            
            #ifdef OPT_TEXTURE_HARDWARE
                // hardware texture fetch with linear interpolation
                float2 v = tex2D<float2>(tex_raw_data, sample_idx + 0.5f, p + 0.5f);
                
                val_r = v.x;
                val_i = v.y;
            #else
                // standard global memory read with manual software interpolation
                int idx_floor = (int)sample_idx;
                float w = sample_idx - idx_floor;

                int offset = p * radar.num_samples + idx_floor;
                Complex c1 = global_raw_data[offset];
                Complex c2 = global_raw_data[offset+1];

                val_r = (1.0f - w) * c1.x + w * c2.x;
                val_i = (1.0f - w) * c1.y + w * c2.y;
            #endif

            // phase correction
            float phase_corr = k_phase * R;
            float sin_ph, cos_ph;
            fast_sincos(phase_corr, &sin_ph, &cos_ph);

            // accumulate
            sum_i += (val_r * cos_ph - val_i * sin_ph);
            sum_q += (val_r * sin_ph + val_i * cos_ph);
        }
    }

    // save magnitude
    int out_idx = py * img_cfg.size_x + px;
    image[out_idx] = fast_sqrt(sum_i * sum_i + sum_q * sum_q);
}

#endif