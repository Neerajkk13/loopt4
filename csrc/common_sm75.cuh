#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

namespace loopt4 {

__device__ __forceinline__ float e4m3fn_to_float(uint8_t x) {
    uint32_t s = (x >> 7) & 1u;
    uint32_t e = (x >> 3) & 0xFu;
    uint32_t m = x & 0x7u;
    if (e == 0u) {
        float v = float(m) * (1.0f / 512.0f);
        return s ? -v : v;
    }
    uint32_t f32 = (s << 31) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(f32);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t u) {
    if (u == 0u) return 5.877471754111438e-39f;
    if (u == 255u) return 0.0f;
    return __uint_as_float(uint32_t(u) << 23);
}

__device__ __forceinline__ float softcap_f32(float x, float cap) {
    return cap * tanhf(x / cap);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Exact Inkling2SoftcappedSwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0)
__device__ __forceinline__ float softcapped_swiglu_f32(
    float gate, float up, float gate_cap, float up_cap
) {
    return softcap_f32(gate, gate_cap) * sigmoid_f32(gate) * softcap_f32(up, up_cap);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    __syncthreads();  // a previous call's readers of smem[0] must finish before warp 0 overwrites it
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < NUM_WARPS) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

} // namespace loopt4
