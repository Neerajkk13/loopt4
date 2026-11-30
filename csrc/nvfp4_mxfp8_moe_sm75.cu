#include "common_sm75.cuh"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace loopt4 {
// build marker: step 6b (the runner checks this file; the change is in hybrid_attn_sm75.cu)

// Native Turing sm_75 Tensor Core MMA: D[16x8, f32] += A[16x8, f16 row] * B[8x8, f16 col]
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0)
    );
}

__device__ __forceinline__ float subwarp4_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 4);
    return v;
}

__device__ __forceinline__ float subwarp16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16);
    return v;
}

__device__ __forceinline__ uint32_t h2_bits(half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ half2 unpack_e2m1x2(uint32_t byte) {
    uint32_t r   = (byte & 0x0Fu) | ((byte & 0xF0u) << 12);
    uint32_t raw = ((r & 0x00080008u) << 12) | ((r & 0x00070007u) << 9);
    half2 h = *reinterpret_cast<const half2*>(&raw);
    return __hmul2(h, __float2half2_rn(16384.0f));
}

__device__ __forceinline__ half2 unpack_e4m3x2_div16(uint32_t two_bytes) {
    uint32_t r   = (two_bytes & 0x00FFu) | ((two_bytes & 0xFF00u) << 8);
    uint32_t raw = ((r & 0x00800080u) << 8) | ((r & 0x007F007Fu) << 7);
    half2 h = *reinterpret_cast<const half2*>(&raw);
    return __hmul2(h, __float2half2_rn(16.0f));
}

__device__ __forceinline__ void unpack_i8x4_div128(int32_t w4, half2& w01, half2& w23) {
    uint32_t u  = uint32_t(w4) ^ 0x80808080u;
    uint32_t lo = ((u & 0x000000FFu) | ((u & 0x0000FF00u) << 8)) | 0x64006400u;
    uint32_t hi = (((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u)) | 0x64006400u;
    const half2 kScale = __float2half2_rn(0.0078125f);
    const half2 kBias  = __float2half2_rn(-9.0f);
    w01 = __hfma2(*reinterpret_cast<const half2*>(&lo), kScale, kBias);
    w23 = __hfma2(*reinterpret_cast<const half2*>(&hi), kScale, kBias);
}

__device__ __forceinline__ float dot16_nvfp4_fast(uint2 w_u2, uint4 x0, uint4 x1) {
    half2 acc = __float2half2_rn(0.0f);
    const uint32_t a0[4] = {x0.x, x0.y, x0.z, x0.w};
    const uint32_t a1[4] = {x1.x, x1.y, x1.z, x1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        acc = __hfma2(unpack_e2m1x2((w_u2.x >> (i * 8)) & 0xFFu), *reinterpret_cast<const half2*>(&a0[i]), acc);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        acc = __hfma2(unpack_e2m1x2((w_u2.y >> (i * 8)) & 0xFFu), *reinterpret_cast<const half2*>(&a1[i]), acc);
    return __low2float(acc) + __high2float(acc);
}

__device__ __forceinline__ void dot16_nvfp4_gu_x2(
    uint2 wg, uint2 wu, float sg, float su,
    const half* __restrict__ xp0, const half* __restrict__ xp1, int off,
    float& ag0, float& ag1, float& au0, float& au1
) {
    half2 hg0 = __float2half2_rn(0.0f), hg1 = __float2half2_rn(0.0f);
    half2 hu0 = __float2half2_rn(0.0f), hu1 = __float2half2_rn(0.0f);

    uint4 l0 = *reinterpret_cast<const uint4*>(xp0 + off);
    uint4 l1 = *reinterpret_cast<const uint4*>(xp1 + off);
    const uint32_t a0[4] = {l0.x, l0.y, l0.z, l0.w};
    const uint32_t a1[4] = {l1.x, l1.y, l1.z, l1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 g = unpack_e2m1x2((wg.x >> (i * 8)) & 0xFFu);
        half2 u = unpack_e2m1x2((wu.x >> (i * 8)) & 0xFFu);
        half2 v0 = *reinterpret_cast<const half2*>(&a0[i]);
        half2 v1 = *reinterpret_cast<const half2*>(&a1[i]);
        hg0 = __hfma2(g, v0, hg0); hg1 = __hfma2(g, v1, hg1);
        hu0 = __hfma2(u, v0, hu0); hu1 = __hfma2(u, v1, hu1);
    }

    uint4 h0 = *reinterpret_cast<const uint4*>(xp0 + off + 8);
    uint4 h1 = *reinterpret_cast<const uint4*>(xp1 + off + 8);
    const uint32_t b0[4] = {h0.x, h0.y, h0.z, h0.w};
    const uint32_t b1[4] = {h1.x, h1.y, h1.z, h1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 g = unpack_e2m1x2((wg.y >> (i * 8)) & 0xFFu);
        half2 u = unpack_e2m1x2((wu.y >> (i * 8)) & 0xFFu);
        half2 v0 = *reinterpret_cast<const half2*>(&b0[i]);
        half2 v1 = *reinterpret_cast<const half2*>(&b1[i]);
        hg0 = __hfma2(g, v0, hg0); hg1 = __hfma2(g, v1, hg1);
        hu0 = __hfma2(u, v0, hu0); hu1 = __hfma2(u, v1, hu1);
    }

    ag0 = fmaf(__low2float(hg0) + __high2float(hg0), sg, ag0);
    ag1 = fmaf(__low2float(hg1) + __high2float(hg1), sg, ag1);
    au0 = fmaf(__low2float(hu0) + __high2float(hu0), su, au0);
    au1 = fmaf(__low2float(hu1) + __high2float(hu1), su, au1);
}

__device__ __forceinline__ void dot16_nvfp4_dn_x2(
    uint2 wd, float sc,
    const half* __restrict__ xp0, const half* __restrict__ xp1, int off,
    float& a0_acc, float& a1_acc
) {
    half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
    uint4 l0 = *reinterpret_cast<const uint4*>(xp0 + off);
    uint4 l1 = *reinterpret_cast<const uint4*>(xp1 + off);
    const uint32_t a0[4] = {l0.x, l0.y, l0.z, l0.w};
    const uint32_t a1[4] = {l1.x, l1.y, l1.z, l1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 w = unpack_e2m1x2((wd.x >> (i * 8)) & 0xFFu);
        h0 = __hfma2(w, *reinterpret_cast<const half2*>(&a0[i]), h0);
        h1 = __hfma2(w, *reinterpret_cast<const half2*>(&a1[i]), h1);
    }
    uint4 u0 = *reinterpret_cast<const uint4*>(xp0 + off + 8);
    uint4 u1 = *reinterpret_cast<const uint4*>(xp1 + off + 8);
    const uint32_t b0[4] = {u0.x, u0.y, u0.z, u0.w};
    const uint32_t b1[4] = {u1.x, u1.y, u1.z, u1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 w = unpack_e2m1x2((wd.y >> (i * 8)) & 0xFFu);
        h0 = __hfma2(w, *reinterpret_cast<const half2*>(&b0[i]), h0);
        h1 = __hfma2(w, *reinterpret_cast<const half2*>(&b1[i]), h1);
    }
    a0_acc = fmaf(__low2float(h0) + __high2float(h0), sc, a0_acc);
    a1_acc = fmaf(__low2float(h1) + __high2float(h1), sc, a1_acc);
}

__device__ __forceinline__ float dot16_mxfp8_div16(uint4 w_u4, uint4 x0, uint4 x1) {
    half2 acc = __float2half2_rn(0.0f);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.x & 0xFFFFu), *reinterpret_cast<const half2*>(&x0.x), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.x >> 16),     *reinterpret_cast<const half2*>(&x0.y), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.y & 0xFFFFu), *reinterpret_cast<const half2*>(&x0.z), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.y >> 16),     *reinterpret_cast<const half2*>(&x0.w), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.z & 0xFFFFu), *reinterpret_cast<const half2*>(&x1.x), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.z >> 16),     *reinterpret_cast<const half2*>(&x1.y), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.w & 0xFFFFu), *reinterpret_cast<const half2*>(&x1.z), acc);
    acc = __hfma2(unpack_e4m3x2_div16(w_u4.w >> 16),     *reinterpret_cast<const half2*>(&x1.w), acc);
    return __low2float(acc) + __high2float(acc);
}

__device__ __forceinline__ void dot16_mxfp8_x2(
    uint4 w_u4, float sc,
    const half* __restrict__ xp0, const half* __restrict__ xp1, int off,
    float& acc0, float& acc1
) {
    half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
    uint4 l0 = *reinterpret_cast<const uint4*>(xp0 + off);
    uint4 l1 = *reinterpret_cast<const uint4*>(xp1 + off);
    half2 w0 = unpack_e4m3x2_div16(w_u4.x & 0xFFFFu), w1 = unpack_e4m3x2_div16(w_u4.x >> 16);
    half2 w2 = unpack_e4m3x2_div16(w_u4.y & 0xFFFFu), w3 = unpack_e4m3x2_div16(w_u4.y >> 16);
    h0 = __hfma2(w0, *reinterpret_cast<const half2*>(&l0.x), h0); h1 = __hfma2(w0, *reinterpret_cast<const half2*>(&l1.x), h1);
    h0 = __hfma2(w1, *reinterpret_cast<const half2*>(&l0.y), h0); h1 = __hfma2(w1, *reinterpret_cast<const half2*>(&l1.y), h1);
    h0 = __hfma2(w2, *reinterpret_cast<const half2*>(&l0.z), h0); h1 = __hfma2(w2, *reinterpret_cast<const half2*>(&l1.z), h1);
    h0 = __hfma2(w3, *reinterpret_cast<const half2*>(&l0.w), h0); h1 = __hfma2(w3, *reinterpret_cast<const half2*>(&l1.w), h1);

    uint4 u0 = *reinterpret_cast<const uint4*>(xp0 + off + 8);
    uint4 u1 = *reinterpret_cast<const uint4*>(xp1 + off + 8);
    half2 w4 = unpack_e4m3x2_div16(w_u4.z & 0xFFFFu), w5 = unpack_e4m3x2_div16(w_u4.z >> 16);
    half2 w6 = unpack_e4m3x2_div16(w_u4.w & 0xFFFFu), w7 = unpack_e4m3x2_div16(w_u4.w >> 16);
    h0 = __hfma2(w4, *reinterpret_cast<const half2*>(&u0.x), h0); h1 = __hfma2(w4, *reinterpret_cast<const half2*>(&u1.x), h1);
    h0 = __hfma2(w5, *reinterpret_cast<const half2*>(&u0.y), h0); h1 = __hfma2(w5, *reinterpret_cast<const half2*>(&u1.y), h1);
    h0 = __hfma2(w6, *reinterpret_cast<const half2*>(&u0.z), h0); h1 = __hfma2(w6, *reinterpret_cast<const half2*>(&u1.z), h1);
    h0 = __hfma2(w7, *reinterpret_cast<const half2*>(&u0.w), h0); h1 = __hfma2(w7, *reinterpret_cast<const half2*>(&u1.w), h1);

    acc0 = fmaf(__low2float(h0) + __high2float(h0), sc, acc0);
    acc1 = fmaf(__low2float(h1) + __high2float(h1), sc, acc1);
}

__device__ __forceinline__ float dot16_i8_hfma2_div128(int4 w16, uint4 x0, uint4 x1) {
    half2 acc = __float2half2_rn(0.0f);
    half2 w0, w1;
    unpack_i8x4_div128(w16.x, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x0.x), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x0.y), acc);
    unpack_i8x4_div128(w16.y, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x0.z), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x0.w), acc);
    unpack_i8x4_div128(w16.z, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x1.x), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x1.y), acc);
    unpack_i8x4_div128(w16.w, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x1.z), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x1.w), acc);
    return __low2float(acc) + __high2float(acc);
}

__device__ __forceinline__ float dot8_i8_hfma2_div128(int2 w8, uint4 x8) {
    half2 acc = __float2half2_rn(0.0f);
    half2 w0, w1;
    unpack_i8x4_div128(w8.x, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x8.x), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x8.y), acc);
    unpack_i8x4_div128(w8.y, w0, w1);
    acc = __hfma2(w0, *reinterpret_cast<const half2*>(&x8.z), acc);
    acc = __hfma2(w1, *reinterpret_cast<const half2*>(&x8.w), acc);
    return __low2float(acc) + __high2float(acc);
}

// ============================================================================
// 1. Templated Zero-Spill FP16-Input FP32-Accum Router + Top-8 Sigmoid
// ============================================================================
template <int M_VAL>
__global__ void moe_router_gemv_fp16_kernel(
    const half* __restrict__ x, const half* __restrict__ w,
    float* __restrict__ logits_out, int D
) {
    const int e = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (e >= 128) return;
    const int lane = threadIdx.x & 31;
    const half* wp = w + size_t(e) * D;
    const int num_c8 = D >> 3;

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int c = lane; c < num_c8; c += 32) {
        uint4 w8 = *reinterpret_cast<const uint4*>(wp + c * 8);
        const half2* wh = reinterpret_cast<const half2*>(&w8);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 x8 = *reinterpret_cast<const uint4*>(x + size_t(m) * D + c * 8);
            const half2* xh = reinterpret_cast<const half2*>(&x8);
            float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
            float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
            acc[m] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, acc[m]));
            acc[m] = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, acc[m]));
            acc[m] = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc[m]));
            acc[m] = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float tot = warp_reduce_sum(acc[m]);
        if (lane == 0) logits_out[m * 128 + e] = tot;
    }
}

__global__ void moe_router_top8_sigmoid_kernel(
    const float* __restrict__ logits, const float* __restrict__ gate_bias,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    float route_scale, int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float s_score[128];
    __shared__ float s_prob[128];

    float p = sigmoid_f32(logits[tok * 128 + tid]);
    float b = gate_bias ? gate_bias[tid] : 0.0f;
    s_prob[tid]  = p;
    s_score[tid] = p + b;
    __syncthreads();

    // Warp 0 runs the 8 selection rounds with shuffles (was 1 thread scanning 8x128 = ~20us).
    // Order (score desc, index asc) reproduces the serial "first strict max" pick exactly.
    if (tid < 32) {
        float sc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = s_score[tid + 32 * j];
        int best_idx[8];
        float best_prob[8];
        float sum_p = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = -1e30f;
            int bi = 0x7fffffff;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (sc[j] > bv) { bv = sc[j]; bi = tid + 32 * j; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi == 0x7fffffff) bi = 0;  // all remaining <= -1e30: serial scan returned 0
            if ((bi & 31) == tid) sc[bi >> 5] = -1e30f;
            best_idx[k] = bi;
            best_prob[k] = s_prob[bi];
            sum_p += best_prob[k];
        }
        if (tid == 0) {
            float inv_sum = (sum_p > 1e-20f) ? (route_scale / sum_p) : 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                topk_ids[tok * 8 + k]     = best_idx[k];
                topk_weights[tok * 8 + k] = best_prob[k] * inv_sum;
            }
        }
    }
}

// ============================================================================
// 2. NVFP4 MoE M=1 Fast Path
//    - Gate+Up: 16-lane sub-warp (144/16=9 exact iters, 128B/row, 8 rows/blk)
//    - Down:    4-lane sub-warp, 1 warp/blk (288 blks, 36/4=9 exact iters, direct L1 scales)
// ============================================================================
__global__ void nvfp4_moe_gate_up_m1_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const float* __restrict__ outer_s,
    const int32_t* __restrict__ topk_ids, half* __restrict__ out_inter,
    int D, int I, float gate_softcap, float up_softcap
) {
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 4, s_lane = lane & 15;
    const int row = blockIdx.x * 8 + warp_id * 2 + sub_row;
    const int sr  = min(row, I - 1);

    const int k_slot = blockIdx.y, expert = topk_ids[k_slot];
    const size_t ew_stride = size_t(2 * I) * size_t(D >> 1);
    const size_t es_stride = size_t(2 * I) * size_t(D >> 4);
    const uint8_t* wg_p = w_gate_up + expert * ew_stride + size_t(sr) * (D >> 1);
    const uint8_t* wu_p = w_gate_up + expert * ew_stride + size_t(I + sr) * (D >> 1);
    const uint8_t* sg_p = s_gate_up + expert * es_stride + size_t(sr) * (D >> 4);
    const uint8_t* su_p = s_gate_up + expert * es_stride + size_t(I + sr) * (D >> 4);

    const int num_b16 = D >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int b = s_lane; b < num_b16; b += 16) {
        uint2 wg = *reinterpret_cast<const uint2*>(wg_p + b * 8);
        uint2 wu = *reinterpret_cast<const uint2*>(wu_p + b * 8);
        uint4 x0 = *reinterpret_cast<const uint4*>(x + b * 16);
        uint4 x1 = *reinterpret_cast<const uint4*>(x + b * 16 + 8);
        acc_g = fmaf(dot16_nvfp4_fast(wg, x0, x1), e4m3fn_to_float(sg_p[b]), acc_g);
        acc_u = fmaf(dot16_nvfp4_fast(wu, x0, x1), e4m3fn_to_float(su_p[b]), acc_u);
    }

    float os = outer_s[expert];
    acc_g = subwarp16_reduce_sum(acc_g) * os;
    acc_u = subwarp16_reduce_sum(acc_u) * os;
    if (row < I && s_lane == 0)
        out_inter[k_slot * I + row] = __float2half(softcapped_swiglu_f32(acc_g, acc_u, gate_softcap, up_softcap));
}

__global__ void nvfp4_moe_down_m1_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ outer_s,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    half* __restrict__ out, int D, int I
) {
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 2, s_lane = lane & 3;
    const int row = blockIdx.x * 8 + sub_row;
    const int sr  = min(row, D - 1);

    const size_t ew_stride = size_t(D) * size_t(I >> 1);
    const size_t es_stride = size_t(D) * size_t(I >> 4);
    const int num_b16 = I >> 4;
    float total = 0.0f;

    for (int k = 0; k < 8; ++k) {
        const int expert = topk_ids[k];
        const half* xp = inter + k * I;
        const uint8_t* wp = w_down + expert * ew_stride + size_t(sr) * (I >> 1);
        const uint8_t* sp = s_down + expert * es_stride + size_t(sr) * (I >> 4);
        float e_acc = 0.0f;
        for (int b = s_lane; b < num_b16; b += 4) {
            uint2 wd = *reinterpret_cast<const uint2*>(wp + b * 8);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + b * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + b * 16 + 8);
            e_acc = fmaf(dot16_nvfp4_fast(wd, x0, x1), e4m3fn_to_float(sp[b]), e_acc);
        }
        total = fmaf(subwarp4_reduce_sum(e_acc), topk_weights[k] * outer_s[expert], total);
    }
    if (row < D && s_lane == 0) out[row] = __float2half(total);
}

// ============================================================================
// 3. On-Device Two-Bucket Expert Grouping (small: cnt<=2, large: cnt>=3)
// ============================================================================
__global__ void build_expert_groups_bucketed_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ unique_experts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ pair_indices,
    int32_t* __restrict__ small_u, int32_t* __restrict__ large_u,
    int32_t* __restrict__ counts_out, int total_pairs
) {
    const int tid = threadIdx.x;
    __shared__ int16_t s_topk[8192];
    __shared__ int32_t s_counts[128];
    __shared__ int32_t s_offsets[128];

    for (int i = tid; i < total_pairs; i += 128) s_topk[i] = topk_ids[i];
    __syncthreads();

    int cnt = 0;
    for (int i = 0; i < total_pairs; ++i) if (s_topk[i] == tid) cnt++;
    s_counts[tid] = cnt;
    __syncthreads();

    if (tid == 0) {
        int u = 0, off = 0, ns = 0, nl = 0;
        for (int e = 0; e < 128; ++e) {
            int c = s_counts[e];
            if (c > 0) {
                unique_experts[u] = e;
                expert_offsets[u] = off;
                s_offsets[e] = off;
                large_u[nl++] = u;  // every expert on the tensor-core path: per-pair math must not depend on the expert's load (DSpark == M=1)
                off += c;
                u++;
            }
        }
        expert_offsets[u] = off;
        counts_out[0] = ns;
        counts_out[1] = nl;
    }
    __syncthreads();

    if (cnt > 0) {
        int wp = s_offsets[tid];
        for (int i = 0; i < total_pairs; ++i) if (s_topk[i] == tid) pair_indices[wp++] = i;
    }
}

// ============================================================================
// 4A. NVFP4 Small-Bucket (cnt<=2)
//     - Gate+Up: 16-lane sub-warp (144/16=9 exact iters, 128B/row, 0% idle tail!)
//     - Down:    4-lane sub-warp (36/4=9 exact iters, direct L1 scales -> 7.0ms winner!)
// ============================================================================
__global__ void nvfp4_moe_gate_up_small_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const float* __restrict__ outer_s,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ small_u,
    const int32_t* __restrict__ counts_out, half* __restrict__ out_inter,
    int D, int I, float gate_softcap, float up_softcap
) {
    if (blockIdx.y >= counts_out[0]) return;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 4, s_lane = lane & 15;
    const int row = blockIdx.x * 8 + warp_id * 2 + sub_row;
    const int sr  = min(row, I - 1);

    const int u_idx   = small_u[blockIdx.y];
    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx];
    const int cnt     = expert_offsets[u_idx + 1] - p_start;
    const float os    = outer_s[expert]; (void)os;

    const size_t ew_stride = size_t(2 * I) * size_t(D >> 1);
    const size_t es_stride = size_t(2 * I) * size_t(D >> 4);
    const uint8_t* wg_p = w_gate_up + expert * ew_stride + size_t(sr) * (D >> 1);
    const uint8_t* wu_p = w_gate_up + expert * ew_stride + size_t(I + sr) * (D >> 1);
    const uint8_t* sg_p = s_gate_up + expert * es_stride + size_t(sr) * (D >> 4);
    const uint8_t* su_p = s_gate_up + expert * es_stride + size_t(I + sr) * (D >> 4);
    const int num_b16 = D >> 4;

    if (cnt == 1) {
        const int pair = pair_indices[p_start];
        const half* xp = x + size_t(pair >> 3) * D;
        float ag = 0.0f, au = 0.0f;
        for (int b = s_lane; b < num_b16; b += 16) {
            uint2 wg = *reinterpret_cast<const uint2*>(wg_p + b * 8);
            uint2 wu = *reinterpret_cast<const uint2*>(wu_p + b * 8);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + b * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + b * 16 + 8);
            ag = fmaf(dot16_nvfp4_fast(wg, x0, x1), e4m3fn_to_float(sg_p[b]), ag);
            au = fmaf(dot16_nvfp4_fast(wu, x0, x1), e4m3fn_to_float(su_p[b]), au);
        }
        ag = subwarp16_reduce_sum(ag) * os;
        au = subwarp16_reduce_sum(au) * os;
        if (row < I && s_lane == 0)
            out_inter[size_t(pair) * I + row] = __float2half(softcapped_swiglu_f32(ag, au, gate_softcap, up_softcap));
    } else {
        const int p0 = pair_indices[p_start], p1 = pair_indices[p_start + 1];
        const half* xp0 = x + size_t(p0 >> 3) * D;
        const half* xp1 = x + size_t(p1 >> 3) * D;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int b = s_lane; b < num_b16; b += 16) {
            uint2 wg = *reinterpret_cast<const uint2*>(wg_p + b * 8);
            uint2 wu = *reinterpret_cast<const uint2*>(wu_p + b * 8);
            dot16_nvfp4_gu_x2(wg, wu, e4m3fn_to_float(sg_p[b]), e4m3fn_to_float(su_p[b]),
                              xp0, xp1, b * 16, ag0, ag1, au0, au1);
        }
        ag0 = subwarp16_reduce_sum(ag0) * os; au0 = subwarp16_reduce_sum(au0) * os;
        ag1 = subwarp16_reduce_sum(ag1) * os; au1 = subwarp16_reduce_sum(au1) * os;
        if (row < I && s_lane == 0) {
            out_inter[size_t(p0) * I + row] = __float2half(softcapped_swiglu_f32(ag0, au0, gate_softcap, up_softcap));
            out_inter[size_t(p1) * I + row] = __float2half(softcapped_swiglu_f32(ag1, au1, gate_softcap, up_softcap));
        }
    }
}

__global__ void nvfp4_moe_down_small_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ outer_s,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ small_u, const int32_t* __restrict__ counts_out,
    float* __restrict__ out_fp32, int D, int I
) {
    if (blockIdx.y >= counts_out[0]) return;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 2, s_lane = lane & 3;
    const int row = blockIdx.x * 32 + warp_id * 8 + sub_row;
    const int sr  = min(row, D - 1);

    const int u_idx   = small_u[blockIdx.y];
    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx];
    const int cnt     = expert_offsets[u_idx + 1] - p_start;
    const float os    = outer_s[expert]; (void)os;

    const size_t ew_stride = size_t(D) * size_t(I >> 1);
    const size_t es_stride = size_t(D) * size_t(I >> 4);
    const uint8_t* wp = w_down + expert * ew_stride + size_t(sr) * (I >> 1);
    const uint8_t* sp = s_down + expert * es_stride + size_t(sr) * (I >> 4);
    const int num_b16 = I >> 4;

    if (cnt == 1) {
        const int pair = pair_indices[p_start];
        const half* xp = inter + size_t(pair) * I;
        float acc = 0.0f;
        for (int b = s_lane; b < num_b16; b += 4) {
            uint2 wd = *reinterpret_cast<const uint2*>(wp + b * 8);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + b * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + b * 16 + 8);
            acc = fmaf(dot16_nvfp4_fast(wd, x0, x1), e4m3fn_to_float(sp[b]), acc);
        }
        float sum = subwarp4_reduce_sum(acc);
        if (row < D && s_lane == 0) out_fp32[size_t(pair) * D + row] = sum;
    } else {
        const int p0 = pair_indices[p_start], p1 = pair_indices[p_start + 1];
        const half* xp0 = inter + size_t(p0) * I;
        const half* xp1 = inter + size_t(p1) * I;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = s_lane; b < num_b16; b += 4) {
            uint2 wd = *reinterpret_cast<const uint2*>(wp + b * 8);
            dot16_nvfp4_dn_x2(wd, e4m3fn_to_float(sp[b]), xp0, xp1, b * 16, a0, a1);
        }
        float s0 = subwarp4_reduce_sum(a0);
        float s1 = subwarp4_reduce_sum(a1);
        if (row < D && s_lane == 0) {
            out_fp32[size_t(p0) * D + row] = s0;
            out_fp32[size_t(p1) * D + row] = s1;
        }
    }
}

// ============================================================================
// 4B. NVFP4 Large-Bucket (cnt>=3): 2-Warp (32 rows/blk) Coalesced-TC (v11 winner)
// ============================================================================
// step 5c: NB batches of 8 pairs share one weight load + dequant (prefill NB 4). Each pair's mma sequence and
// operands are unchanged, so its result is bitwise the same for every NB and batch position (DSpark == M=1 holds).
template <int NB>
__device__ __forceinline__ void nvfp4_k64_mma_step(
    uint32_t wl0, uint32_t wl1, uint32_t wl2, uint32_t wl3,
    uint32_t s_r0_4b, uint32_t s_r1_4b,
    const uint4 (&x8_0)[NB], const uint4 (&x8_1)[NB], int nb, int gid, int tid, float (&d)[NB][4]
) {
    const int src_base = (gid & 3) * 8 + tid;
    const int sb_off   = tid >> 1;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t w0_a = __shfl_sync(0xFFFFFFFFu, wl0, src_base + 4 * h);
        uint32_t w0_b = __shfl_sync(0xFFFFFFFFu, wl1, src_base + 4 * h);
        uint32_t w0   = (gid < 4) ? w0_a : w0_b;
        uint32_t w1_a = __shfl_sync(0xFFFFFFFFu, wl2, src_base + 4 * h);
        uint32_t w1_b = __shfl_sync(0xFFFFFFFFu, wl3, src_base + 4 * h);
        uint32_t w1   = (gid < 4) ? w1_a : w1_b;

        half2 sc0 = __float2half2_rn(e4m3fn_to_float((s_r0_4b >> ((2 * h + sb_off) * 8)) & 0xFFu));
        half2 sc1 = __float2half2_rn(e4m3fn_to_float((s_r1_4b >> ((2 * h + sb_off) * 8)) & 0xFFu));
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a0 = h2_bits(__hmul2(unpack_e2m1x2((w0 >> (q * 8)) & 0xFFu), sc0));
            const uint32_t a1 = h2_bits(__hmul2(unpack_e2m1x2((w1 >> (q * 8)) & 0xFFu), sc1));
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB > 1 && b >= nb) break;  // NB 1: always one batch, no branch (decode)
                const uint4 xv = h ? x8_1[b] : x8_0[b];
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0, a1,
                                    q == 0 ? xv.x : q == 1 ? xv.y : q == 2 ? xv.z : xv.w);
            }
        }
    }
}

template <int NB>
__global__ void nvfp4_moe_gate_up_large_tc_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const float* __restrict__ outer_s,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out, half* __restrict__ out_inter,
    int D, int I, float gate_softcap, float up_softcap
) {
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];

    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, r_grp = lane >> 3, k_w = lane & 7;
    const int warp_row = blockIdx.x * 32 + warp_id * 16;
    const int row0 = warp_row + gid, row1 = row0 + 8;

    const int lr0 = min(warp_row + 0  + r_grp, I - 1);
    const int dr1 = min(warp_row + 4  + r_grp, I - 1) - lr0;
    const int dr2 = min(warp_row + 8  + r_grp, I - 1) - lr0;
    const int dr3 = min(warp_row + 12 + r_grp, I - 1) - lr0;

    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx], p_end = expert_offsets[u_idx + 1];
    const float os    = outer_s[expert]; (void)os;

    const int w_row_s = D >> 1, s_row_s = D >> 4;
    const int w_up_off = I * w_row_s, s_up_off = I * s_row_s;
    const uint8_t* wg_b = w_gate_up + size_t(expert) * size_t(2 * I) * size_t(w_row_s) + size_t(lr0) * w_row_s;
    const uint8_t* sg_b = s_gate_up + size_t(expert) * size_t(2 * I) * size_t(s_row_s) + size_t(lr0) * s_row_s;
    const int wr1 = dr1 * w_row_s, wr2 = dr2 * w_row_s, wr3 = dr3 * w_row_s;
    const int sr1 = dr1 * s_row_s, sr2 = dr2 * s_row_s, sr3 = dr3 * s_row_s;

    for (int base = p_start; base < p_end; base += 8 * NB) {
        const int nb = min(NB, (p_end - base + 7) >> 3);
        const half* x_gid[NB];
        float dg[NB][4], du[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            x_gid[b] = (gid < cnt) ? (x + size_t(pair_indices[base + 8 * b + gid] >> 3) * D) : nullptr;
            dg[b][0] = dg[b][1] = dg[b][2] = dg[b][3] = 0.0f;
            du[b][0] = du[b][1] = du[b][2] = du[b][3] = 0.0f;
        }
        for (int blk512 = 0; blk512 < D; blk512 += 512) {
            const int k_rem = min(512, D - blk512);
            const int n_k64 = k_rem >> 6;
            const int s_off = (blk512 >> 4) + k_w * 4;
            const bool valid_s = (k_w * 4 < (k_rem >> 4));
            #pragma unroll
            for (int gu = 0; gu < 2; ++gu) {  // gate rows, then up rows
                const uint8_t* w_b = wg_b + gu * w_up_off;
                const uint8_t* s_b = sg_b + gu * s_up_off;
                uint32_t sc0 = valid_s ? *reinterpret_cast<const uint32_t*>(s_b + s_off)       : 0u;
                uint32_t sc1 = valid_s ? *reinterpret_cast<const uint32_t*>(s_b + sr1 + s_off) : 0u;
                uint32_t sc2 = valid_s ? *reinterpret_cast<const uint32_t*>(s_b + sr2 + s_off) : 0u;
                uint32_t sc3 = valid_s ? *reinterpret_cast<const uint32_t*>(s_b + sr3 + s_off) : 0u;
                for (int j = 0; j < n_k64; ++j) {
                    const int k0 = blk512 + (j << 6);
                    uint4 x8_0[NB], x8_1[NB];
                    #pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        x8_0[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0 + tid * 8)      : make_uint4(0u, 0u, 0u, 0u);
                        x8_1[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0 + 32 + tid * 8) : make_uint4(0u, 0u, 0u, 0u);
                    }
                    const int w_off  = (k0 >> 1) + k_w * 4;
                    const int src_sc = (gid & 3) * 8 + j;
                    uint32_t wl0 = *reinterpret_cast<const uint32_t*>(w_b + w_off);
                    uint32_t wl1 = *reinterpret_cast<const uint32_t*>(w_b + wr1 + w_off);
                    uint32_t wl2 = *reinterpret_cast<const uint32_t*>(w_b + wr2 + w_off);
                    uint32_t wl3 = *reinterpret_cast<const uint32_t*>(w_b + wr3 + w_off);
                    uint32_t s0a = __shfl_sync(0xFFFFFFFFu, sc0, src_sc);
                    uint32_t s0b = __shfl_sync(0xFFFFFFFFu, sc1, src_sc);
                    uint32_t s1a = __shfl_sync(0xFFFFFFFFu, sc2, src_sc);
                    uint32_t s1b = __shfl_sync(0xFFFFFFFFu, sc3, src_sc);
                    if (gu) nvfp4_k64_mma_step<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, x8_0, x8_1, nb, gid, tid, du);
                    else    nvfp4_k64_mma_step<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, x8_0, x8_1, nb, gid, tid, dg);
                }
            }
        }

        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < I) out_inter[size_t(p0) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][0] * os, du[b][0] * os, gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p0) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][2] * os, du[b][2] * os, gate_softcap, up_softcap));
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < I) out_inter[size_t(p1) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][1] * os, du[b][1] * os, gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p1) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][3] * os, du[b][3] * os, gate_softcap, up_softcap));
            }
        }
    }
}

// v16.3b: Zero-shuffle LDG.64 NVFP4 Down (k64 = 16 FP4 weights/lane = 1 exact scale block, 0 shuffles)
template <int NB>
__device__ __forceinline__ void nvfp4_k64_mma_noshfl(
    uint2 w0, uint2 w1, half2 sc0, half2 sc1,
    const half* const (&x_gid)[NB], int k0, int nb, float (&d)[NB][4]
) {
    {
        uint4 xh[NB];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB > 1 && b >= nb) xh[b] = make_uint4(0u, 0u, 0u, 0u);
            else xh[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a0 = h2_bits(__hmul2(unpack_e2m1x2((w0.x >> (q * 8)) & 0xFFu), sc0));
            const uint32_t a1 = h2_bits(__hmul2(unpack_e2m1x2((w1.x >> (q * 8)) & 0xFFu), sc1));
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB > 1 && b >= nb) break;
                const uint4 xv = xh[b];
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0, a1,
                                    q == 0 ? xv.x : q == 1 ? xv.y : q == 2 ? xv.z : xv.w);
            }
        }
    }
    {
        uint4 xh[NB];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (NB > 1 && b >= nb) xh[b] = make_uint4(0u, 0u, 0u, 0u);
            else xh[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0 + 8) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a0 = h2_bits(__hmul2(unpack_e2m1x2((w0.y >> (q * 8)) & 0xFFu), sc0));
            const uint32_t a1 = h2_bits(__hmul2(unpack_e2m1x2((w1.y >> (q * 8)) & 0xFFu), sc1));
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (NB > 1 && b >= nb) break;
                const uint4 xv = xh[b];
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0, a1,
                                    q == 0 ? xv.x : q == 1 ? xv.y : q == 2 ? xv.z : xv.w);
            }
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(64) nvfp4_moe_down_large_tc_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ outer_s,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ large_u, const int32_t* __restrict__ counts_out,
    float* __restrict__ out_fp32, int D, int I
) {
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];

    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int warp_row = blockIdx.x * 32 + warp_id * 16;
    const int row0 = warp_row + gid, row1 = row0 + 8;
    const int sr0 = min(row0, D - 1), sr1 = min(row1, D - 1);

    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx], p_end = expert_offsets[u_idx + 1];

    const int w_row_s = I >> 1, s_row_s = I >> 4;
    const uint8_t* wd0 = w_down + size_t(expert) * size_t(D) * size_t(w_row_s) + size_t(sr0) * w_row_s + tid * 8;
    const uint8_t* wd1 = w_down + size_t(expert) * size_t(D) * size_t(w_row_s) + size_t(sr1) * w_row_s + tid * 8;
    const uint8_t* sd0 = s_down + size_t(expert) * size_t(D) * size_t(s_row_s) + size_t(sr0) * s_row_s + tid;
    const uint8_t* sd1 = s_down + size_t(expert) * size_t(D) * size_t(s_row_s) + size_t(sr1) * s_row_s + tid;

    for (int base = p_start; base < p_end; base += 8 * NB) {
        const int nb = min(NB, (p_end - base + 7) >> 3);
        const half* x_gid[NB];
        float d[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            x_gid[b] = (gid < cnt) ? (inter + size_t(pair_indices[base + 8 * b + gid]) * I + tid * 16) : nullptr;
            d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
        }
        for (int k0 = 0; k0 < I; k0 += 64) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wd0 + (k0 >> 1));
            const uint2 w1 = *reinterpret_cast<const uint2*>(wd1 + (k0 >> 1));
            const half2 sc0 = __float2half2_rn(e4m3fn_to_float(sd0[k0 >> 4]));
            const half2 sc1 = __float2half2_rn(e4m3fn_to_float(sd1[k0 >> 4]));
            nvfp4_k64_mma_noshfl<NB>(w0, w1, sc0, sc1, x_gid, k0, nb, d);
        }

        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < D) out_fp32[size_t(p0) * D + row0] = d[b][0];
                if (row1 < D) out_fp32[size_t(p0) * D + row1] = d[b][2];
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < D) out_fp32[size_t(p1) * D + row0] = d[b][1];
                if (row1 < D) out_fp32[size_t(p1) * D + row1] = d[b][3];
            }
        }
    }
}

// v16.7: 4-warp (64 rows/blk) XOR-swizzled sX NVFP4 Gate+Up & Down for M > 8 prefill (0 spills, bit-identical to NB=1)
template <int NB>
__device__ __forceinline__ void nvfp4_k64_mma_sx_uncond(
    uint32_t wl0, uint32_t wl1, uint32_t wl2, uint32_t wl3,
    uint32_t s_r0_4b, uint32_t s_r1_4b,
    const uint4 (&sX)[8 * NB][8], int nb, int gid, int tid, float (&d)[NB][4]
) {
    const int src_base = (gid & 3) * 8 + tid, sb_off = tid >> 1;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t w0a = __shfl_sync(0xFFFFFFFFu, wl0, src_base + 4 * h);
        const uint32_t w0b = __shfl_sync(0xFFFFFFFFu, wl1, src_base + 4 * h);
        const uint32_t w1a = __shfl_sync(0xFFFFFFFFu, wl2, src_base + 4 * h);
        const uint32_t w1b = __shfl_sync(0xFFFFFFFFu, wl3, src_base + 4 * h);
        const uint32_t w0 = (gid < 4) ? w0a : w0b;
        const uint32_t w1 = (gid < 4) ? w1a : w1b;
        const half2 sc0 = __float2half2_rn(e4m3fn_to_float((s_r0_4b >> ((2 * h + sb_off) * 8)) & 0xFFu));
        const half2 sc1 = __float2half2_rn(e4m3fn_to_float((s_r1_4b >> ((2 * h + sb_off) * 8)) & 0xFFu));
        uint32_t a0[4], a1[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            a0[q] = h2_bits(__hmul2(unpack_e2m1x2((w0 >> (q * 8)) & 0xFFu), sc0));
            a1[q] = h2_bits(__hmul2(unpack_e2m1x2((w1 >> (q * 8)) & 0xFFu), sc1));
        }
        const int c_swiz = (h * 4 + tid) ^ ((gid & 1) << 2);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nb) break;
            const uint4 xv = sX[8 * b + gid][c_swiz];
            mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[0], a1[0], xv.x);
            mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[1], a1[1], xv.y);
            mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[2], a1[2], xv.z);
            mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[3], a1[3], xv.w);
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(128) nvfp4_moe_gate_up_sx_4warp_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const float* __restrict__ outer_s,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out, half* __restrict__ out_inter,
    int D, int I, float gate_softcap, float up_softcap
) {
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, r_grp = lane >> 3, k_w = lane & 7;
    const int wrow = blockIdx.x * 64 + wid * 16, row0 = wrow + gid, row1 = row0 + 8;
    const int lr0 = min(wrow + r_grp, I - 1);
    const int dr1 = min(wrow + 4 + r_grp, I - 1) - lr0;
    const int dr2 = min(wrow + 8 + r_grp, I - 1) - lr0;
    const int dr3 = min(wrow + 12 + r_grp, I - 1) - lr0;

    const int ex = unique_experts[u_idx], ps = expert_offsets[u_idx], pe = expert_offsets[u_idx + 1];
    const float os = outer_s[ex];
    const int wrs = D >> 1, srs = D >> 4, wuo = I * wrs, suo = I * srs;
    const uint8_t* wgb = w_gate_up + size_t(ex) * size_t(2 * I) * wrs + size_t(lr0) * wrs;
    const uint8_t* sgb = s_gate_up + size_t(ex) * size_t(2 * I) * srs + size_t(lr0) * srs;
    const int wr1 = dr1 * wrs, wr2 = dr2 * wrs, wr3 = dr3 * wrs;
    const int sr1 = dr1 * srs, sr2 = dr2 * srs, sr3 = dr3 * srs;

    __shared__ __align__(16) uint4 sX[8 * NB][8];
    __shared__ int32_t s_tok[8 * NB];

    for (int base = ps; base < pe; base += 8 * NB) {
        const int pairs_in = min(8 * NB, pe - base);
        const int nb = (pairs_in + 7) >> 3;
        const int x_lim = nb << 6;
        __syncthreads();
        if (threadIdx.x < 8 * NB) {
            s_tok[threadIdx.x] = (threadIdx.x < pairs_in) ? (pair_indices[base + threadIdx.x] >> 3) : -1;
        }
        float dg[NB][4], du[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            dg[b][0] = dg[b][1] = dg[b][2] = dg[b][3] = 0.0f;
            du[b][0] = du[b][1] = du[b][2] = du[b][3] = 0.0f;
        }
        __syncthreads();

        for (int blk512 = 0; blk512 < D; blk512 += 512) {
            const int krem = min(512, D - blk512), nk64 = krem >> 6, soff = (blk512 >> 4) + k_w * 4;
            const bool vs = (k_w * 4 < (krem >> 4));
            const uint32_t scg0 = vs ? *reinterpret_cast<const uint32_t*>(sgb + soff) : 0u;
            const uint32_t scg1 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr1 + soff) : 0u;
            const uint32_t scg2 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr2 + soff) : 0u;
            const uint32_t scg3 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr3 + soff) : 0u;
            const uint32_t scu0 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + soff) : 0u;
            const uint32_t scu1 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr1 + soff) : 0u;
            const uint32_t scu2 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr2 + soff) : 0u;
            const uint32_t scu3 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr3 + soff) : 0u;

            for (int j = 0; j < nk64; ++j) {
                const int k0 = blk512 + (j << 6);
                __syncthreads();
                for (int idx = threadIdx.x; idx < x_lim; idx += 128) {
                    const int r = idx >> 3, c = idx & 7;
                    const int tk = s_tok[r];
                    sX[r][c ^ ((r & 1) << 2)] = (tk >= 0)
                        ? *reinterpret_cast<const uint4*>(x + size_t(tk) * D + k0 + c * 8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();

                const int woff = (k0 >> 1) + k_w * 4, src_sc = (gid & 3) * 8 + j;
                {
                    const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(wgb + woff);
                    const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(wgb + wr1 + woff);
                    const uint32_t wl2 = *reinterpret_cast<const uint32_t*>(wgb + wr2 + woff);
                    const uint32_t wl3 = *reinterpret_cast<const uint32_t*>(wgb + wr3 + woff);
                    const uint32_t s0a = __shfl_sync(0xFFFFFFFFu, scg0, src_sc), s0b = __shfl_sync(0xFFFFFFFFu, scg1, src_sc);
                    const uint32_t s1a = __shfl_sync(0xFFFFFFFFu, scg2, src_sc), s1b = __shfl_sync(0xFFFFFFFFu, scg3, src_sc);
                    nvfp4_k64_mma_sx_uncond<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, sX, nb, gid, tid, dg);
                }
                {
                    const uint8_t* wu = wgb + wuo;
                    const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(wu + woff);
                    const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(wu + wr1 + woff);
                    const uint32_t wl2 = *reinterpret_cast<const uint32_t*>(wu + wr2 + woff);
                    const uint32_t wl3 = *reinterpret_cast<const uint32_t*>(wu + wr3 + woff);
                    const uint32_t s0a = __shfl_sync(0xFFFFFFFFu, scu0, src_sc), s0b = __shfl_sync(0xFFFFFFFFu, scu1, src_sc);
                    const uint32_t s1a = __shfl_sync(0xFFFFFFFFu, scu2, src_sc), s1b = __shfl_sync(0xFFFFFFFFu, scu3, src_sc);
                    nvfp4_k64_mma_sx_uncond<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, sX, nb, gid, tid, du);
                }
            }
        }
        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, pe - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < I) out_inter[size_t(p0) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][0] * os, du[b][0] * os, gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p0) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][2] * os, du[b][2] * os, gate_softcap, up_softcap));
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < I) out_inter[size_t(p1) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][1] * os, du[b][1] * os, gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p1) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][3] * os, du[b][3] * os, gate_softcap, up_softcap));
            }
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(128) nvfp4_moe_down_sx_4warp_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ outer_s,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ large_u, const int32_t* __restrict__ counts_out,
    float* __restrict__ out_fp32, int D, int I
) {
    (void)outer_s; (void)topk_weights;
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    const int wrow = blockIdx.x * 64 + wid * 16, row0 = wrow + gid, row1 = row0 + 8;
    const int sr0 = min(row0, D - 1), sr1 = min(row1, D - 1);
    const int ex = unique_experts[u_idx], ps = expert_offsets[u_idx], pe = expert_offsets[u_idx + 1];
    const int wrs = I >> 1, srs = I >> 4;
    const uint8_t* wd0 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr0) * wrs + tid * 8;
    const uint8_t* wd1 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr1) * wrs + tid * 8;
    const uint8_t* sd0 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr0) * srs + tid;
    const uint8_t* sd1 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr1) * srs + tid;

    __shared__ __align__(16) uint4 sX[8 * NB][8];
    __shared__ int32_t s_pr[8 * NB];

    for (int base = ps; base < pe; base += 8 * NB) {
        const int pairs_in = min(8 * NB, pe - base);
        const int nb = (pairs_in + 7) >> 3;
        const int x_lim = nb << 6;
        __syncthreads();
        if (threadIdx.x < 8 * NB) s_pr[threadIdx.x] = (threadIdx.x < pairs_in) ? pair_indices[base + threadIdx.x] : -1;
        float d[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
        __syncthreads();

        const int c0s = (tid * 2) ^ (gid & 1), c1s = (tid * 2 + 1) ^ (gid & 1);
        for (int k0 = 0; k0 < I; k0 += 64) {
            __syncthreads();
            for (int idx = threadIdx.x; idx < x_lim; idx += 128) {
                const int r = idx >> 3, c = idx & 7, pr = s_pr[r];
                sX[r][c ^ (r & 1)] = (pr >= 0)
                    ? *reinterpret_cast<const uint4*>(inter + size_t(pr) * I + k0 + c * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint2 w0 = *reinterpret_cast<const uint2*>(wd0 + (k0 >> 1));
            const uint2 w1 = *reinterpret_cast<const uint2*>(wd1 + (k0 >> 1));
            const half2 sc0 = __float2half2_rn(e4m3fn_to_float(sd0[k0 >> 4]));
            const half2 sc1 = __float2half2_rn(e4m3fn_to_float(sd1[k0 >> 4]));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t ww0 = h ? w0.y : w0.x, ww1 = h ? w1.y : w1.x;
                uint32_t a0[4], a1[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    a0[q] = h2_bits(__hmul2(unpack_e2m1x2((ww0 >> (q * 8)) & 0xFFu), sc0));
                    a1[q] = h2_bits(__hmul2(unpack_e2m1x2((ww1 >> (q * 8)) & 0xFFu), sc1));
                }
                const int cs = h ? c1s : c0s;
                #pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b >= nb) break;
                    const uint4 xv = sX[8 * b + gid][cs];
                    mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[0], a1[0], xv.x);
                    mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[1], a1[1], xv.y);
                    mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[2], a1[2], xv.z);
                    mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[3], a1[3], xv.w);
                }
            }
        }
        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, pe - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < D) out_fp32[size_t(p0) * D + row0] = d[b][0];
                if (row1 < D) out_fp32[size_t(p0) * D + row1] = d[b][2];
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < D) out_fp32[size_t(p1) * D + row0] = d[b][1];
                if (row1 < D) out_fp32[size_t(p1) * D + row1] = d[b][3];
            }
        }
    }
}

// v16.9: Compact (expert, 64-pair tile) worklist + tiled 4-warp sX NVFP4 MoE (eliminates hot-expert stragglers, 0 spills, bit-exact)
struct MoeTileWorklist {
    int32_t* tile_u;
    int32_t* tile_base;
    int32_t* tile_cnt;
};

static inline MoeTileWorklist get_moe_tile_worklist(int max_tiles) {
    static int32_t* d_buf[8] = {};
    static int d_cap[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    if (max_tiles > d_cap[dev]) {
        const int new_cap = max_tiles < 2048 ? 2048 : ((max_tiles + 255) & ~255);
        if (d_buf[dev]) cudaFree(d_buf[dev]);
        cudaMalloc(&d_buf[dev], size_t(2 * new_cap + 1) * sizeof(int32_t));
        d_cap[dev] = new_cap;
    }
    return {d_buf[dev], d_buf[dev] + d_cap[dev], d_buf[dev] + 2 * d_cap[dev]};
}

__global__ void moe_build_tiles_kernel(
    const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ tile_u,
    int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_cnt,
    int tile_sz,
    int max_tiles
) {
    if (threadIdx.x == 0) tile_cnt[0] = 0;
    __syncthreads();
    const int n_large = counts_out[1];
    for (int idx = threadIdx.x; idx < n_large; idx += blockDim.x) {
        const int u = large_u[idx];
        const int ps = expert_offsets[u];
        const int pe = expert_offsets[u + 1];
        const int nt = (pe - ps + tile_sz - 1) / tile_sz;
        if (nt > 0) {
            const int off = atomicAdd(tile_cnt, nt);
            for (int t = 0; t < nt; ++t) {
                if (off + t < max_tiles) {
                    tile_u[off + t] = u;
                    tile_base[off + t] = ps + t * tile_sz;
                }
            }
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(128) nvfp4_moe_gate_up_sx_4warp_tiled_kernel(
    
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const float* __restrict__ outer_s,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out, half* __restrict__ out_inter,
    int D, int I, float gate_softcap, float up_softcap
,
    const int32_t* __restrict__ tile_u,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt
) {
    (void)large_u; (void)counts_out;
    if (blockIdx.y >= tile_cnt[0]) return;
    const int u_idx = tile_u[blockIdx.y];
    const int base  = tile_base[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, r_grp = lane >> 3, k_w = lane & 7;
    const int wrow = blockIdx.x * 64 + wid * 16, row0 = wrow + gid, row1 = row0 + 8;
    const int lr0 = min(wrow + r_grp, I - 1);
    const int dr1 = min(wrow + 4 + r_grp, I - 1) - lr0;
    const int dr2 = min(wrow + 8 + r_grp, I - 1) - lr0;
    const int dr3 = min(wrow + 12 + r_grp, I - 1) - lr0;

    const int ex = unique_experts[u_idx], pe = expert_offsets[u_idx + 1];
    const float os = outer_s[ex];
    const int wrs = D >> 1, srs = D >> 4, wuo = I * wrs, suo = I * srs;
    const uint8_t* wgb = w_gate_up + size_t(ex) * size_t(2 * I) * wrs + size_t(lr0) * wrs;
    const uint8_t* sgb = s_gate_up + size_t(ex) * size_t(2 * I) * srs + size_t(lr0) * srs;
    const int wr1 = dr1 * wrs, wr2 = dr2 * wrs, wr3 = dr3 * wrs;
    const int sr1 = dr1 * srs, sr2 = dr2 * srs, sr3 = dr3 * srs;

    __shared__ __align__(16) uint4 sX[8 * NB][8];
    __shared__ int32_t s_tok[8 * NB];

    const int pairs_in = min(8 * NB, pe - base);
    const int nb = (pairs_in + 7) >> 3;
    const int x_lim = nb << 6;
    if (threadIdx.x < 8 * NB) {
        s_tok[threadIdx.x] = (threadIdx.x < pairs_in) ? (pair_indices[base + threadIdx.x] >> 3) : -1;
    }
    float dg[NB][4], du[NB][4];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        dg[b][0] = dg[b][1] = dg[b][2] = dg[b][3] = 0.0f;
        du[b][0] = du[b][1] = du[b][2] = du[b][3] = 0.0f;
    }
    __syncthreads();

    for (int blk512 = 0; blk512 < D; blk512 += 512) {
        const int krem = min(512, D - blk512), nk64 = krem >> 6, soff = (blk512 >> 4) + k_w * 4;
        const bool vs = (k_w * 4 < (krem >> 4));
        const uint32_t scg0 = vs ? *reinterpret_cast<const uint32_t*>(sgb + soff) : 0u;
        const uint32_t scg1 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr1 + soff) : 0u;
        const uint32_t scg2 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr2 + soff) : 0u;
        const uint32_t scg3 = vs ? *reinterpret_cast<const uint32_t*>(sgb + sr3 + soff) : 0u;
        const uint32_t scu0 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + soff) : 0u;
        const uint32_t scu1 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr1 + soff) : 0u;
        const uint32_t scu2 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr2 + soff) : 0u;
        const uint32_t scu3 = vs ? *reinterpret_cast<const uint32_t*>(sgb + suo + sr3 + soff) : 0u;

        for (int j = 0; j < nk64; ++j) {
            const int k0 = blk512 + (j << 6);
            __syncthreads();
            for (int idx = threadIdx.x; idx < x_lim; idx += 128) {
                const int r = idx >> 3, c = idx & 7;
                const int tk = s_tok[r];
                sX[r][c ^ ((r & 1) << 2)] = (tk >= 0)
                    ? *reinterpret_cast<const uint4*>(x + size_t(tk) * D + k0 + c * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const int woff = (k0 >> 1) + k_w * 4, src_sc = (gid & 3) * 8 + j;
            {
                const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(wgb + woff);
                const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(wgb + wr1 + woff);
                const uint32_t wl2 = *reinterpret_cast<const uint32_t*>(wgb + wr2 + woff);
                const uint32_t wl3 = *reinterpret_cast<const uint32_t*>(wgb + wr3 + woff);
                const uint32_t s0a = __shfl_sync(0xFFFFFFFFu, scg0, src_sc), s0b = __shfl_sync(0xFFFFFFFFu, scg1, src_sc);
                const uint32_t s1a = __shfl_sync(0xFFFFFFFFu, scg2, src_sc), s1b = __shfl_sync(0xFFFFFFFFu, scg3, src_sc);
                nvfp4_k64_mma_sx_uncond<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, sX, nb, gid, tid, dg);
            }
            {
                const uint8_t* wu = wgb + wuo;
                const uint32_t wl0 = *reinterpret_cast<const uint32_t*>(wu + woff);
                const uint32_t wl1 = *reinterpret_cast<const uint32_t*>(wu + wr1 + woff);
                const uint32_t wl2 = *reinterpret_cast<const uint32_t*>(wu + wr2 + woff);
                const uint32_t wl3 = *reinterpret_cast<const uint32_t*>(wu + wr3 + woff);
                const uint32_t s0a = __shfl_sync(0xFFFFFFFFu, scu0, src_sc), s0b = __shfl_sync(0xFFFFFFFFu, scu1, src_sc);
                const uint32_t s1a = __shfl_sync(0xFFFFFFFFu, scu2, src_sc), s1b = __shfl_sync(0xFFFFFFFFu, scu3, src_sc);
                nvfp4_k64_mma_sx_uncond<NB>(wl0, wl1, wl2, wl3, (gid < 4) ? s0a : s0b, (gid < 4) ? s1a : s1b, sX, nb, gid, tid, du);
            }
        }
    }
    const int c0 = tid * 2, c1 = tid * 2 + 1;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int cnt = min(8, pe - base - 8 * b);
        if (c0 < cnt) {
            const int p0 = pair_indices[base + 8 * b + c0];
            if (row0 < I) out_inter[size_t(p0) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][0] * os, du[b][0] * os, gate_softcap, up_softcap));
            if (row1 < I) out_inter[size_t(p0) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][2] * os, du[b][2] * os, gate_softcap, up_softcap));
        }
        if (c1 < cnt) {
            const int p1 = pair_indices[base + 8 * b + c1];
            if (row0 < I) out_inter[size_t(p1) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][1] * os, du[b][1] * os, gate_softcap, up_softcap));
            if (row1 < I) out_inter[size_t(p1) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][3] * os, du[b][3] * os, gate_softcap, up_softcap));
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(128) nvfp4_moe_down_sx_4warp_tiled_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ outer_s,
    const float* __restrict__ topk_weights, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ large_u, const int32_t* __restrict__ counts_out,
    float* __restrict__ out_fp32, int D, int I,
    const int32_t* __restrict__ tile_u,
    const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt
) {
    (void)outer_s; (void)topk_weights; (void)large_u; (void)counts_out;
    if (blockIdx.y >= tile_cnt[0]) return;
    const int u_idx = tile_u[blockIdx.y];
    const int base  = tile_base[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    const int wrow = blockIdx.x * 64 + wid * 16, row0 = wrow + gid, row1 = row0 + 8;
    const int sr0 = min(row0, D - 1), sr1 = min(row1, D - 1);
    const int ex = unique_experts[u_idx], pe = expert_offsets[u_idx + 1];
    const int wrs = I >> 1, srs = I >> 4;
    const uint8_t* wd0 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr0) * wrs + tid * 8;
    const uint8_t* wd1 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr1) * wrs + tid * 8;
    const uint8_t* sd0 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr0) * srs + tid;
    const uint8_t* sd1 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr1) * srs + tid;

    __shared__ __align__(16) uint4 sX[8 * NB][8];
    __shared__ int32_t s_pr[8 * NB];

    const int pairs_in = min(8 * NB, pe - base);
    const int nb = (pairs_in + 7) >> 3;
    const int x_lim = nb << 6;
    if (threadIdx.x < 8 * NB) s_pr[threadIdx.x] = (threadIdx.x < pairs_in) ? pair_indices[base + threadIdx.x] : -1;
    float d[NB][4];
    #pragma unroll
    for (int b = 0; b < NB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
    __syncthreads();

    const int c0s = (tid * 2) ^ (gid & 1), c1s = (tid * 2 + 1) ^ (gid & 1);
    for (int k0 = 0; k0 < I; k0 += 64) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < x_lim; idx += 128) {
            const int r = idx >> 3, c = idx & 7, pr = s_pr[r];
            sX[r][c ^ (r & 1)] = (pr >= 0)
                ? *reinterpret_cast<const uint4*>(inter + size_t(pr) * I + k0 + c * 8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint2 w0 = *reinterpret_cast<const uint2*>(wd0 + (k0 >> 1));
        const uint2 w1 = *reinterpret_cast<const uint2*>(wd1 + (k0 >> 1));
        const half2 sc0 = __float2half2_rn(e4m3fn_to_float(sd0[k0 >> 4]));
        const half2 sc1 = __float2half2_rn(e4m3fn_to_float(sd1[k0 >> 4]));
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t ww0 = h ? w0.y : w0.x, ww1 = h ? w1.y : w1.x;
            uint32_t a0[4], a1[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                a0[q] = h2_bits(__hmul2(unpack_e2m1x2((ww0 >> (q * 8)) & 0xFFu), sc0));
                a1[q] = h2_bits(__hmul2(unpack_e2m1x2((ww1 >> (q * 8)) & 0xFFu), sc1));
            }
            const int cs = h ? c1s : c0s;
            #pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b >= nb) break;
                const uint4 xv = sX[8 * b + gid][cs];
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[0], a1[0], xv.x);
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[1], a1[1], xv.y);
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[2], a1[2], xv.z);
                mma_m16n8k8_f32_f16(d[b][0], d[b][1], d[b][2], d[b][3], a0[3], a1[3], xv.w);
            }
        }
    }
    const int c0 = tid * 2, c1 = tid * 2 + 1;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int cnt = min(8, pe - base - 8 * b);
        if (c0 < cnt) {
            const int p0 = pair_indices[base + 8 * b + c0];
            if (row0 < D) out_fp32[size_t(p0) * D + row0] = d[b][0];
            if (row1 < D) out_fp32[size_t(p0) * D + row1] = d[b][2];
        }
        if (c1 < cnt) {
            const int p1 = pair_indices[base + 8 * b + c1];
            if (row0 < D) out_fp32[size_t(p1) * D + row0] = d[b][1];
            if (row1 < D) out_fp32[size_t(p1) * D + row1] = d[b][3];
        }
    }
}

// ============================================================================
// 5. MXFP8 MoE: 16-Lane Gate+Up (M=1 & small) + 4-Lane Down + 2-Warp TC Large
// ============================================================================
__global__ void mxfp8_moe_gate_up_m1_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const int32_t* __restrict__ topk_ids,
    half* __restrict__ out_inter, int D, int I, float gate_softcap, float up_softcap
) {
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 4, s_lane = lane & 15;
    const int row = blockIdx.x * 8 + warp_id * 2 + sub_row;
    const int sr  = min(row, I - 1);

    const int k_slot = blockIdx.y, expert = topk_ids[k_slot];
    const size_t ew_stride = size_t(2 * I) * size_t(D), es_stride = size_t(2 * I) * size_t(D >> 5);
    const uint8_t* wg_p = w_gate_up + expert * ew_stride + size_t(sr) * D;
    const uint8_t* wu_p = w_gate_up + expert * ew_stride + size_t(I + sr) * D;
    const uint8_t* sg_p = s_gate_up + expert * es_stride + size_t(sr) * (D >> 5);
    const uint8_t* su_p = s_gate_up + expert * es_stride + size_t(I + sr) * (D >> 5);

    const int num_c16 = D >> 4;
    float ag = 0.0f, au = 0.0f;
    for (int c = s_lane; c < num_c16; c += 16) {
        uint4 wg = *reinterpret_cast<const uint4*>(wg_p + c * 16);
        uint4 wu = *reinterpret_cast<const uint4*>(wu_p + c * 16);
        uint4 x0 = *reinterpret_cast<const uint4*>(x + c * 16);
        uint4 x1 = *reinterpret_cast<const uint4*>(x + c * 16 + 8);
        ag = fmaf(dot16_mxfp8_div16(wg, x0, x1), ue8m0_to_float(sg_p[c >> 1]), ag);
        au = fmaf(dot16_mxfp8_div16(wu, x0, x1), ue8m0_to_float(su_p[c >> 1]), au);
    }
    ag = subwarp16_reduce_sum(ag) * 16.0f; au = subwarp16_reduce_sum(au) * 16.0f;
    if (row < I && s_lane == 0) out_inter[k_slot * I + row] = __float2half(softcapped_swiglu_f32(ag, au, gate_softcap, up_softcap));
}

__global__ void mxfp8_moe_down_m1_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, half* __restrict__ out, int D, int I
) {
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 2, s_lane = lane & 3;
    const int row = blockIdx.x * 8 + sub_row;
    const int sr  = min(row, D - 1);

    const size_t ew_stride = size_t(D) * size_t(I), es_stride = size_t(D) * size_t(I >> 5);
    const int num_c16 = I >> 4;
    float total = 0.0f;
    for (int k = 0; k < 8; ++k) {
        const int expert = topk_ids[k];
        const half* xp = inter + k * I;
        const uint8_t* wp = w_down + expert * ew_stride + size_t(sr) * I;
        const uint8_t* sp = s_down + expert * es_stride + size_t(sr) * (I >> 5);
        float e_acc = 0.0f;
        for (int c = s_lane; c < num_c16; c += 4) {
            uint4 wd = *reinterpret_cast<const uint4*>(wp + c * 16);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + c * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + c * 16 + 8);
            e_acc = fmaf(dot16_mxfp8_div16(wd, x0, x1), ue8m0_to_float(sp[c >> 1]), e_acc);
        }
        total = fmaf(subwarp4_reduce_sum(e_acc), topk_weights[k] * 16.0f, total);
    }
    if (row < D && s_lane == 0) out[row] = __float2half(total);
}

__global__ void mxfp8_moe_gate_up_small_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ small_u, const int32_t* __restrict__ counts_out,
    half* __restrict__ out_inter, int D, int I, float gate_softcap, float up_softcap
) {
    if (blockIdx.y >= counts_out[0]) return;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 4, s_lane = lane & 15;
    const int row = blockIdx.x * 8 + warp_id * 2 + sub_row;
    const int sr  = min(row, I - 1);

    const int u_idx   = small_u[blockIdx.y];
    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx];
    const int cnt     = expert_offsets[u_idx + 1] - p_start;
    const size_t ew_stride = size_t(2 * I) * size_t(D), es_stride = size_t(2 * I) * size_t(D >> 5);
    const uint8_t* wg_p = w_gate_up + expert * ew_stride + size_t(sr) * D;
    const uint8_t* wu_p = w_gate_up + expert * ew_stride + size_t(I + sr) * D;
    const uint8_t* sg_p = s_gate_up + expert * es_stride + size_t(sr) * (D >> 5);
    const uint8_t* su_p = s_gate_up + expert * es_stride + size_t(I + sr) * (D >> 5);
    const int num_c16 = D >> 4;

    if (cnt == 1) {
        const int pair = pair_indices[p_start];
        const half* xp = x + size_t(pair >> 3) * D;
        float ag = 0.0f, au = 0.0f;
        for (int c = s_lane; c < num_c16; c += 16) {
            uint4 wg = *reinterpret_cast<const uint4*>(wg_p + c * 16);
            uint4 wu = *reinterpret_cast<const uint4*>(wu_p + c * 16);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + c * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + c * 16 + 8);
            ag = fmaf(dot16_mxfp8_div16(wg, x0, x1), ue8m0_to_float(sg_p[c >> 1]), ag);
            au = fmaf(dot16_mxfp8_div16(wu, x0, x1), ue8m0_to_float(su_p[c >> 1]), au);
        }
        ag = subwarp16_reduce_sum(ag) * 16.0f; au = subwarp16_reduce_sum(au) * 16.0f;
        if (row < I && s_lane == 0) out_inter[size_t(pair) * I + row] = __float2half(softcapped_swiglu_f32(ag, au, gate_softcap, up_softcap));
    } else {
        const int p0 = pair_indices[p_start], p1 = pair_indices[p_start + 1];
        const half* xp0 = x + size_t(p0 >> 3) * D;
        const half* xp1 = x + size_t(p1 >> 3) * D;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int c = s_lane; c < num_c16; c += 16) {
            uint4 wg = *reinterpret_cast<const uint4*>(wg_p + c * 16);
            dot16_mxfp8_x2(wg, ue8m0_to_float(sg_p[c >> 1]), xp0, xp1, c * 16, ag0, ag1);
        }
        for (int c = s_lane; c < num_c16; c += 16) {
            uint4 wu = *reinterpret_cast<const uint4*>(wu_p + c * 16);
            dot16_mxfp8_x2(wu, ue8m0_to_float(su_p[c >> 1]), xp0, xp1, c * 16, au0, au1);
        }
        ag0 = subwarp16_reduce_sum(ag0) * 16.0f; au0 = subwarp16_reduce_sum(au0) * 16.0f;
        ag1 = subwarp16_reduce_sum(ag1) * 16.0f; au1 = subwarp16_reduce_sum(au1) * 16.0f;
        if (row < I && s_lane == 0) {
            out_inter[size_t(p0) * I + row] = __float2half(softcapped_swiglu_f32(ag0, au0, gate_softcap, up_softcap));
            out_inter[size_t(p1) * I + row] = __float2half(softcapped_swiglu_f32(ag1, au1, gate_softcap, up_softcap));
        }
    }
}

__global__ void mxfp8_moe_down_small_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ small_u,
    const int32_t* __restrict__ counts_out, float* __restrict__ out_fp32, int D, int I
) {
    if (blockIdx.y >= counts_out[0]) return;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sub_row = lane >> 2, s_lane = lane & 3;
    const int row = blockIdx.x * 32 + warp_id * 8 + sub_row;
    const int sr  = min(row, D - 1);

    const int u_idx   = small_u[blockIdx.y];
    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx];
    const int cnt     = expert_offsets[u_idx + 1] - p_start;
    const size_t ew_stride = size_t(D) * size_t(I), es_stride = size_t(D) * size_t(I >> 5);
    const uint8_t* wp = w_down + expert * ew_stride + size_t(sr) * I;
    const uint8_t* sp = s_down + expert * es_stride + size_t(sr) * (I >> 5);
    const int num_c16 = I >> 4;

    if (cnt == 1) {
        const int pair = pair_indices[p_start];
        const half* xp = inter + size_t(pair) * I;
        float acc = 0.0f;
        for (int c = s_lane; c < num_c16; c += 4) {
            uint4 wd = *reinterpret_cast<const uint4*>(wp + c * 16);
            uint4 x0 = *reinterpret_cast<const uint4*>(xp + c * 16);
            uint4 x1 = *reinterpret_cast<const uint4*>(xp + c * 16 + 8);
            acc = fmaf(dot16_mxfp8_div16(wd, x0, x1), ue8m0_to_float(sp[c >> 1]), acc);
        }
        float sum = subwarp4_reduce_sum(acc);
        if (row < D && s_lane == 0) out_fp32[size_t(pair) * D + row] = sum;
    } else {
        const int p0 = pair_indices[p_start], p1 = pair_indices[p_start + 1];
        const half* xp0 = inter + size_t(p0) * I;
        const half* xp1 = inter + size_t(p1) * I;
        float a0 = 0.0f, a1 = 0.0f;
        for (int c = s_lane; c < num_c16; c += 4) {
            uint4 wd = *reinterpret_cast<const uint4*>(wp + c * 16);
            dot16_mxfp8_x2(wd, ue8m0_to_float(sp[c >> 1]), xp0, xp1, c * 16, a0, a1);
        }
        float s0 = subwarp4_reduce_sum(a0);
        float s1 = subwarp4_reduce_sum(a1);
        if (row < D && s_lane == 0) {
            out_fp32[size_t(p0) * D + row] = s0;
            out_fp32[size_t(p1) * D + row] = s1;
        }
    }
}

__device__ __forceinline__ uint32_t load_s4_safe(const uint8_t* p, int off, int limit) {
    if (off >= limit) return 0u;
    uint32_t lo = uint32_t(*reinterpret_cast<const uint16_t*>(p + off));
    uint32_t hi = (off + 2 < limit) ? uint32_t(*reinterpret_cast<const uint16_t*>(p + off + 2)) : 0u;
    return lo | (hi << 16);
}

template <int NB>  // NB batches of 8 pairs share one weight load + dequant; each pair's op sequence is unchanged
__device__ __forceinline__ void mxfp8_k32_mma_step(
    uint32_t wl0, uint32_t wl1, uint32_t wl2, uint32_t wl3,
    float sc0, float sc1, const uint4 (&x8)[NB], int nb, int gid, int tid, float (&d)[NB][4]
) {
    const int src_lo = (gid & 3) * 8 + tid * 2;
    const int src_hi = src_lo + 1;

    uint32_t w0_a  = __shfl_sync(0xFFFFFFFFu, wl0, src_lo);
    uint32_t w0_b  = __shfl_sync(0xFFFFFFFFu, wl1, src_lo);
    uint32_t w0_lo = (gid < 4) ? w0_a : w0_b;

    uint32_t w0_c  = __shfl_sync(0xFFFFFFFFu, wl0, src_hi);
    uint32_t w0_d  = __shfl_sync(0xFFFFFFFFu, wl1, src_hi);
    uint32_t w0_hi = (gid < 4) ? w0_c : w0_d;

    uint32_t w1_a  = __shfl_sync(0xFFFFFFFFu, wl2, src_lo);
    uint32_t w1_b  = __shfl_sync(0xFFFFFFFFu, wl3, src_lo);
    uint32_t w1_lo = (gid < 4) ? w1_a : w1_b;

    uint32_t w1_c  = __shfl_sync(0xFFFFFFFFu, wl2, src_hi);
    uint32_t w1_d  = __shfl_sync(0xFFFFFFFFu, wl3, src_hi);
    uint32_t w1_hi = (gid < 4) ? w1_c : w1_d;

    const uint32_t a00 = h2_bits(unpack_e4m3x2_div16(w0_lo & 0xFFFFu)), a10 = h2_bits(unpack_e4m3x2_div16(w1_lo & 0xFFFFu));
    const uint32_t a01 = h2_bits(unpack_e4m3x2_div16(w0_lo >> 16)),     a11 = h2_bits(unpack_e4m3x2_div16(w1_lo >> 16));
    const uint32_t a02 = h2_bits(unpack_e4m3x2_div16(w0_hi & 0xFFFFu)), a12 = h2_bits(unpack_e4m3x2_div16(w1_hi & 0xFFFFu));
    const uint32_t a03 = h2_bits(unpack_e4m3x2_div16(w0_hi >> 16)),     a13 = h2_bits(unpack_e4m3x2_div16(w1_hi >> 16));
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (NB > 1 && b >= nb) break;  // NB 1: always one batch, no branch (decode)
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a00, a10, x8[b].x);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a01, a11, x8[b].y);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a02, a12, x8[b].z);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a03, a13, x8[b].w);
        d[b][0] = fmaf(t0, sc0, d[b][0]); d[b][1] = fmaf(t1, sc0, d[b][1]);
        d[b][2] = fmaf(t2, sc1, d[b][2]); d[b][3] = fmaf(t3, sc1, d[b][3]);
    }
}

template <int NB>
__global__ void mxfp8_moe_gate_up_large_tc_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ large_u, const int32_t* __restrict__ counts_out,
    half* __restrict__ out_inter, int D, int I, float gate_softcap, float up_softcap
) {
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];

    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, r_grp = lane >> 3, k_w = lane & 7;
    const int warp_row = blockIdx.x * 32 + warp_id * 16;
    const int row0 = warp_row + gid, row1 = row0 + 8;

    const int lr0 = min(warp_row + 0  + r_grp, I - 1);
    const int dr1 = min(warp_row + 4  + r_grp, I - 1) - lr0;
    const int dr2 = min(warp_row + 8  + r_grp, I - 1) - lr0;
    const int dr3 = min(warp_row + 12 + r_grp, I - 1) - lr0;

    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx], p_end = expert_offsets[u_idx + 1];
    const int w_row_s = D, s_row_s = D >> 5;
    const int w_up_off = I * w_row_s, s_up_off = I * s_row_s;
    const uint8_t* wg_b = w_gate_up + size_t(expert) * size_t(2 * I) * size_t(w_row_s) + size_t(lr0) * w_row_s;
    const uint8_t* sg_b = s_gate_up + size_t(expert) * size_t(2 * I) * size_t(s_row_s) + size_t(lr0) * s_row_s;
    const int wr1 = dr1 * w_row_s, wr2 = dr2 * w_row_s, wr3 = dr3 * w_row_s;
    const int sr1 = dr1 * s_row_s, sr2 = dr2 * s_row_s, sr3 = dr3 * s_row_s;

    for (int base = p_start; base < p_end; base += 8 * NB) {
        const int nb = min(NB, (p_end - base + 7) >> 3);
        const half* x_gid[NB];
        float dg[NB][4], du[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            x_gid[b] = (gid < cnt) ? (x + size_t(pair_indices[base + 8 * b + gid] >> 3) * D) : nullptr;
            dg[b][0] = dg[b][1] = dg[b][2] = dg[b][3] = 0.0f;
            du[b][0] = du[b][1] = du[b][2] = du[b][3] = 0.0f;
        }
        for (int blk1024 = 0; blk1024 < D; blk1024 += 1024) {
            const int k_rem = min(1024, D - blk1024);
            const int n_k32 = k_rem >> 5;
            const int s_off = (blk1024 >> 5) + k_w * 4;
            const int s_lim = (blk1024 >> 5) + n_k32;
            #pragma unroll
            for (int gu = 0; gu < 2; ++gu) {  // gate rows, then up rows
                const uint8_t* w_b = wg_b + gu * w_up_off;
                const uint8_t* s_b = sg_b + gu * s_up_off;
                uint32_t sc0 = load_s4_safe(s_b,       s_off, s_lim);
                uint32_t sc1 = load_s4_safe(s_b + sr1, s_off, s_lim);
                uint32_t sc2 = load_s4_safe(s_b + sr2, s_off, s_lim);
                uint32_t sc3 = load_s4_safe(s_b + sr3, s_off, s_lim);
                for (int j = 0; j < n_k32; ++j) {
                    const int k0 = blk1024 + (j << 5);
                    uint4 x8[NB];
                    #pragma unroll
                    for (int b = 0; b < NB; ++b)
                        x8[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0 + tid * 8) : make_uint4(0u, 0u, 0u, 0u);
                    const int w_off = k0 + k_w * 4;
                    const int src_sc = (gid & 3) * 8 + (j >> 2), sb = (j & 3) * 8;
                    uint32_t wl0 = *reinterpret_cast<const uint32_t*>(w_b + w_off);
                    uint32_t wl1 = *reinterpret_cast<const uint32_t*>(w_b + wr1 + w_off);
                    uint32_t wl2 = *reinterpret_cast<const uint32_t*>(w_b + wr2 + w_off);
                    uint32_t wl3 = *reinterpret_cast<const uint32_t*>(w_b + wr3 + w_off);
                    uint32_t s0a = __shfl_sync(0xFFFFFFFFu, sc0, src_sc);
                    uint32_t s0b = __shfl_sync(0xFFFFFFFFu, sc1, src_sc);
                    uint32_t s1a = __shfl_sync(0xFFFFFFFFu, sc2, src_sc);
                    uint32_t s1b = __shfl_sync(0xFFFFFFFFu, sc3, src_sc);
                    uint32_t s0w = (gid < 4) ? s0a : s0b, s1w = (gid < 4) ? s1a : s1b;
                    const float f0 = ue8m0_to_float((s0w >> sb) & 0xFFu) * 16.0f, f1 = ue8m0_to_float((s1w >> sb) & 0xFFu) * 16.0f;
                    if (gu) mxfp8_k32_mma_step<NB>(wl0, wl1, wl2, wl3, f0, f1, x8, nb, gid, tid, du);
                    else    mxfp8_k32_mma_step<NB>(wl0, wl1, wl2, wl3, f0, f1, x8, nb, gid, tid, dg);
                }
            }
        }

        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < I) out_inter[size_t(p0) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][0], du[b][0], gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p0) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][2], du[b][2], gate_softcap, up_softcap));
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < I) out_inter[size_t(p1) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][1], du[b][1], gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p1) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][3], du[b][3], gate_softcap, up_softcap));
            }
        }
    }
}

// v16.3b: Zero-shuffle LDG.64 MXFP8 Down (k32 = 8 FP8 weights/lane = 1 exact scale block, 0 shuffles)
template <int NB>
__device__ __forceinline__ void mxfp8_k32_mma_noshfl(
    uint2 w0, uint2 w1, float sc0, float sc1,
    const half* const (&x_gid)[NB], int k0, int nb, float (&d)[NB][4]
) {
    const uint32_t a00 = h2_bits(unpack_e4m3x2_div16(w0.x & 0xFFFFu)), a10 = h2_bits(unpack_e4m3x2_div16(w1.x & 0xFFFFu));
    const uint32_t a01 = h2_bits(unpack_e4m3x2_div16(w0.x >> 16)),     a11 = h2_bits(unpack_e4m3x2_div16(w1.x >> 16));
    const uint32_t a02 = h2_bits(unpack_e4m3x2_div16(w0.y & 0xFFFFu)), a12 = h2_bits(unpack_e4m3x2_div16(w1.y & 0xFFFFu));
    const uint32_t a03 = h2_bits(unpack_e4m3x2_div16(w0.y >> 16)),     a13 = h2_bits(unpack_e4m3x2_div16(w1.y >> 16));
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (NB > 1 && b >= nb) break;
        const uint4 xv = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0) : make_uint4(0u, 0u, 0u, 0u);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a00, a10, xv.x);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a01, a11, xv.y);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a02, a12, xv.z);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a03, a13, xv.w);
        d[b][0] = fmaf(t0, sc0, d[b][0]); d[b][1] = fmaf(t1, sc0, d[b][1]);
        d[b][2] = fmaf(t2, sc1, d[b][2]); d[b][3] = fmaf(t3, sc1, d[b][3]);
    }
}

template <int NB>
__global__ void __launch_bounds__(64) mxfp8_moe_down_large_tc_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out, float* __restrict__ out_fp32, int D, int I
) {
    if (blockIdx.y >= counts_out[1]) return;
    const int u_idx = large_u[blockIdx.y];

    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3;
    const int warp_row = blockIdx.x * 32 + warp_id * 16;
    const int row0 = warp_row + gid, row1 = row0 + 8;
    const int sr0 = min(row0, D - 1), sr1 = min(row1, D - 1);

    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx], p_end = expert_offsets[u_idx + 1];
    const int w_row_s = I, s_row_s = I >> 5;
    const uint8_t* wd0 = w_down + size_t(expert) * size_t(D) * size_t(w_row_s) + size_t(sr0) * w_row_s + tid * 8;
    const uint8_t* wd1 = w_down + size_t(expert) * size_t(D) * size_t(w_row_s) + size_t(sr1) * w_row_s + tid * 8;
    const uint8_t* sd0 = s_down + size_t(expert) * size_t(D) * size_t(s_row_s) + size_t(sr0) * s_row_s;
    const uint8_t* sd1 = s_down + size_t(expert) * size_t(D) * size_t(s_row_s) + size_t(sr1) * s_row_s;

    for (int base = p_start; base < p_end; base += 8 * NB) {
        const int nb = min(NB, (p_end - base + 7) >> 3);
        const half* x_gid[NB];
        float d[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            x_gid[b] = (gid < cnt) ? (inter + size_t(pair_indices[base + 8 * b + gid]) * I + tid * 8) : nullptr;
            d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
        }
        // Returns dot/16 directly (moe_pair_reduce_kernel applies topk_weights * 16.0f)
        for (int k0 = 0; k0 < I; k0 += 32) {
            const uint2 w0 = *reinterpret_cast<const uint2*>(wd0 + k0);
            const uint2 w1 = *reinterpret_cast<const uint2*>(wd1 + k0);
            mxfp8_k32_mma_noshfl<NB>(w0, w1, ue8m0_to_float(sd0[k0 >> 5]), ue8m0_to_float(sd1[k0 >> 5]), x_gid, k0, nb, d);
        }

        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < D) out_fp32[size_t(p0) * D + row0] = d[b][0];
                if (row1 < D) out_fp32[size_t(p0) * D + row1] = d[b][2];
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < D) out_fp32[size_t(p1) * D + row0] = d[b][1];
                if (row1 < D) out_fp32[size_t(p1) * D + row1] = d[b][3];
            }
        }
    }
}

// v16.10: Tile-split MXFP8 Gate+Up (M > 8 only; bit-identical to untouched <1> decode)
template <int NB>
__global__ void mxfp8_moe_gate_up_large_tc_tiled_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ w_gate_up,
    const uint8_t* __restrict__ s_gate_up, const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ pair_indices,
    const int32_t* __restrict__ large_u, const int32_t* __restrict__ counts_out,
    half* __restrict__ out_inter, int D, int I, float gate_softcap, float up_softcap
, const int32_t* __restrict__ tile_u, const int32_t* __restrict__ tile_base, const int32_t* __restrict__ tile_cnt) {
    if (blockIdx.y >= tile_cnt[0]) return;
    const int u_idx = tile_u[blockIdx.y];

    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid = lane & 3, r_grp = lane >> 3, k_w = lane & 7;
    const int warp_row = blockIdx.x * 32 + warp_id * 16;
    const int row0 = warp_row + gid, row1 = row0 + 8;

    const int lr0 = min(warp_row + 0  + r_grp, I - 1);
    const int dr1 = min(warp_row + 4  + r_grp, I - 1) - lr0;
    const int dr2 = min(warp_row + 8  + r_grp, I - 1) - lr0;
    const int dr3 = min(warp_row + 12 + r_grp, I - 1) - lr0;

    const int expert  = unique_experts[u_idx];
    const int p_start = expert_offsets[u_idx], p_end = expert_offsets[u_idx + 1];
    const int w_row_s = D, s_row_s = D >> 5;
    const int w_up_off = I * w_row_s, s_up_off = I * s_row_s;
    const uint8_t* wg_b = w_gate_up + size_t(expert) * size_t(2 * I) * size_t(w_row_s) + size_t(lr0) * w_row_s;
    const uint8_t* sg_b = s_gate_up + size_t(expert) * size_t(2 * I) * size_t(s_row_s) + size_t(lr0) * s_row_s;
    const int wr1 = dr1 * w_row_s, wr2 = dr2 * w_row_s, wr3 = dr3 * w_row_s;
    const int sr1 = dr1 * s_row_s, sr2 = dr2 * s_row_s, sr3 = dr3 * s_row_s;

    { const int base = tile_base[blockIdx.y];
        const int nb = min(NB, (p_end - base + 7) >> 3);
        const half* x_gid[NB];
        float dg[NB][4], du[NB][4];
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            x_gid[b] = (gid < cnt) ? (x + size_t(pair_indices[base + 8 * b + gid] >> 3) * D) : nullptr;
            dg[b][0] = dg[b][1] = dg[b][2] = dg[b][3] = 0.0f;
            du[b][0] = du[b][1] = du[b][2] = du[b][3] = 0.0f;
        }
        for (int blk1024 = 0; blk1024 < D; blk1024 += 1024) {
            const int k_rem = min(1024, D - blk1024);
            const int n_k32 = k_rem >> 5;
            const int s_off = (blk1024 >> 5) + k_w * 4;
            const int s_lim = (blk1024 >> 5) + n_k32;
            #pragma unroll
            for (int gu = 0; gu < 2; ++gu) {  // gate rows, then up rows
                const uint8_t* w_b = wg_b + gu * w_up_off;
                const uint8_t* s_b = sg_b + gu * s_up_off;
                uint32_t sc0 = load_s4_safe(s_b,       s_off, s_lim);
                uint32_t sc1 = load_s4_safe(s_b + sr1, s_off, s_lim);
                uint32_t sc2 = load_s4_safe(s_b + sr2, s_off, s_lim);
                uint32_t sc3 = load_s4_safe(s_b + sr3, s_off, s_lim);
                for (int j = 0; j < n_k32; ++j) {
                    const int k0 = blk1024 + (j << 5);
                    uint4 x8[NB];
                    #pragma unroll
                    for (int b = 0; b < NB; ++b)
                        x8[b] = x_gid[b] ? *reinterpret_cast<const uint4*>(x_gid[b] + k0 + tid * 8) : make_uint4(0u, 0u, 0u, 0u);
                    const int w_off = k0 + k_w * 4;
                    const int src_sc = (gid & 3) * 8 + (j >> 2), sb = (j & 3) * 8;
                    uint32_t wl0 = *reinterpret_cast<const uint32_t*>(w_b + w_off);
                    uint32_t wl1 = *reinterpret_cast<const uint32_t*>(w_b + wr1 + w_off);
                    uint32_t wl2 = *reinterpret_cast<const uint32_t*>(w_b + wr2 + w_off);
                    uint32_t wl3 = *reinterpret_cast<const uint32_t*>(w_b + wr3 + w_off);
                    uint32_t s0a = __shfl_sync(0xFFFFFFFFu, sc0, src_sc);
                    uint32_t s0b = __shfl_sync(0xFFFFFFFFu, sc1, src_sc);
                    uint32_t s1a = __shfl_sync(0xFFFFFFFFu, sc2, src_sc);
                    uint32_t s1b = __shfl_sync(0xFFFFFFFFu, sc3, src_sc);
                    uint32_t s0w = (gid < 4) ? s0a : s0b, s1w = (gid < 4) ? s1a : s1b;
                    const float f0 = ue8m0_to_float((s0w >> sb) & 0xFFu) * 16.0f, f1 = ue8m0_to_float((s1w >> sb) & 0xFFu) * 16.0f;
                    if (gu) mxfp8_k32_mma_step<NB>(wl0, wl1, wl2, wl3, f0, f1, x8, nb, gid, tid, du);
                    else    mxfp8_k32_mma_step<NB>(wl0, wl1, wl2, wl3, f0, f1, x8, nb, gid, tid, dg);
                }
            }
        }

        const int c0 = tid * 2, c1 = tid * 2 + 1;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int cnt = min(8, p_end - base - 8 * b);
            if (c0 < cnt) {
                const int p0 = pair_indices[base + 8 * b + c0];
                if (row0 < I) out_inter[size_t(p0) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][0], du[b][0], gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p0) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][2], du[b][2], gate_softcap, up_softcap));
            }
            if (c1 < cnt) {
                const int p1 = pair_indices[base + 8 * b + c1];
                if (row0 < I) out_inter[size_t(p1) * I + row0] = __float2half(softcapped_swiglu_f32(dg[b][1], du[b][1], gate_softcap, up_softcap));
                if (row1 < I) out_inter[size_t(p1) * I + row1] = __float2half(softcapped_swiglu_f32(dg[b][3], du[b][3], gate_softcap, up_softcap));
            }
        }
    }
}

// v16.10: Tile-split 4-warp sX NB=8 MXFP8 Down (M > 8 only; 0 bank conflicts, 0 spills, bit-identical to untouched <1> decode)
template <int NB>
__device__ __forceinline__ void mxfp8_k32_mma_sx_noshfl_v1610(
    uint2 w0, uint2 w1, float sc0, float sc1,
    const uint4 (&sX)[8 * NB][4], int nb, int gid, int tid, float (&d)[NB][4]
) {
    const uint32_t a00 = h2_bits(unpack_e4m3x2_div16(w0.x & 0xFFFFu)), a10 = h2_bits(unpack_e4m3x2_div16(w1.x & 0xFFFFu));
    const uint32_t a01 = h2_bits(unpack_e4m3x2_div16(w0.x >> 16)),     a11 = h2_bits(unpack_e4m3x2_div16(w1.x >> 16));
    const uint32_t a02 = h2_bits(unpack_e4m3x2_div16(w0.y & 0xFFFFu)), a12 = h2_bits(unpack_e4m3x2_div16(w1.y & 0xFFFFu));
    const uint32_t a03 = h2_bits(unpack_e4m3x2_div16(w0.y >> 16)),     a13 = h2_bits(unpack_e4m3x2_div16(w1.y >> 16));
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b >= nb) break;
        const uint4 xv = sX[8 * b + gid][tid];
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a00, a10, xv.x);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a01, a11, xv.y);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a02, a12, xv.z);
        mma_m16n8k8_f32_f16(t0, t1, t2, t3, a03, a13, xv.w);
        d[b][0] = fmaf(t0, sc0, d[b][0]); d[b][1] = fmaf(t1, sc0, d[b][1]);
        d[b][2] = fmaf(t2, sc1, d[b][2]); d[b][3] = fmaf(t3, sc1, d[b][3]);
    }
}

template <int NB>
__global__ void __launch_bounds__(128) mxfp8_moe_down_sx_4warp_tiled_kernel(
    const half* __restrict__ inter, const uint8_t* __restrict__ w_down,
    const uint8_t* __restrict__ s_down, const float* __restrict__ topk_weights,
    const int32_t* __restrict__ unique_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pair_indices, const int32_t* __restrict__ large_u,
    const int32_t* __restrict__ counts_out, float* __restrict__ out_fp32, int D, int I,
    const int32_t* __restrict__ tile_u, const int32_t* __restrict__ tile_base,
    const int32_t* __restrict__ tile_cnt
) {
    (void)topk_weights; (void)large_u; (void)counts_out;
    if (blockIdx.y >= tile_cnt[0]) return;
    const int u_idx = tile_u[blockIdx.y], base = tile_base[blockIdx.y];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tid = lane & 3;
    const int wrow = blockIdx.x * 64 + wid * 16, row0 = wrow + gid, row1 = row0 + 8;
    const int sr0 = min(row0, D - 1), sr1 = min(row1, D - 1);
    const int ex = unique_experts[u_idx], pe = expert_offsets[u_idx + 1];
    const int wrs = I, srs = I >> 5;
    const uint8_t* wd0 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr0) * wrs + tid * 8;
    const uint8_t* wd1 = w_down + size_t(ex) * size_t(D) * wrs + size_t(sr1) * wrs + tid * 8;
    const uint8_t* sd0 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr0) * srs;
    const uint8_t* sd1 = s_down + size_t(ex) * size_t(D) * srs + size_t(sr1) * srs;

    __shared__ __align__(16) uint4 sX[8 * NB][4];
    __shared__ int32_t s_pr[8 * NB];
    const int pairs_in = min(8 * NB, pe - base), nb = (pairs_in + 7) >> 3, x_lim = nb << 5;
    if (threadIdx.x < 8 * NB) s_pr[threadIdx.x] = (threadIdx.x < pairs_in) ? pair_indices[base + threadIdx.x] : -1;
    float d[NB][4];
    #pragma unroll
    for (int b = 0; b < NB; ++b) d[b][0] = d[b][1] = d[b][2] = d[b][3] = 0.0f;
    __syncthreads();

    for (int k0 = 0; k0 < I; k0 += 32) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < x_lim; idx += 128) {
            const int r = idx >> 2, c = idx & 3, pr = s_pr[r];
            sX[r][c] = (pr >= 0)
                ? *reinterpret_cast<const uint4*>(inter + size_t(pr) * I + k0 + c * 8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        const uint2 w0 = *reinterpret_cast<const uint2*>(wd0 + k0);
        const uint2 w1 = *reinterpret_cast<const uint2*>(wd1 + k0);
        mxfp8_k32_mma_sx_noshfl_v1610<NB>(w0, w1, ue8m0_to_float(sd0[k0 >> 5]), ue8m0_to_float(sd1[k0 >> 5]), sX, nb, gid, tid, d);
    }
    const int c0 = tid * 2, c1 = tid * 2 + 1;
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int cnt = min(8, pe - base - 8 * b);
        if (c0 < cnt) {
            const int p0 = pair_indices[base + 8 * b + c0];
            if (row0 < D) out_fp32[size_t(p0) * D + row0] = d[b][0];
            if (row1 < D) out_fp32[size_t(p0) * D + row1] = d[b][2];
        }
        if (c1 < cnt) {
            const int p1 = pair_indices[base + 8 * b + c1];
            if (row0 < D) out_fp32[size_t(p1) * D + row0] = d[b][1];
            if (row1 < D) out_fp32[size_t(p1) * D + row1] = d[b][3];
        }
    }
}

// ============================================================================
// 6. Row-Wise W8A16 INT8 Linear (M=1 + LDG.128 K=64 Adaptive-Grid TC)
// ============================================================================
__global__ void w8a16_linear_m1_kernel(
    const half* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ scale, half* __restrict__ out, int N, int K
) {
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int8_t* wp = w + size_t(row) * K;
    const int num_c16 = K >> 4;
    float acc = 0.0f;
    for (int c = lane; c < num_c16; c += 32) {
        int4  w16 = *reinterpret_cast<const int4*>(wp + c * 16);
        uint4 x0  = *reinterpret_cast<const uint4*>(x + c * 16);
        uint4 x1  = *reinterpret_cast<const uint4*>(x + c * 16 + 8);
        acc += dot16_i8_hfma2_div128(w16, x0, x1);
    }
    acc = warp_reduce_sum(acc) * (scale[row] * 128.0f);
    if (lane == 0) out[row] = __float2half(acc);
}

__global__ void w8a16_linear_m1_smallk_kernel(
    const half* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ scale, half* __restrict__ out, int N, int K
) {
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int8_t* wp = w + size_t(row) * K;
    const int num_c8 = K >> 3;
    float acc = 0.0f;
    for (int c = lane; c < num_c8; c += 32) {
        int2  w8 = *reinterpret_cast<const int2*>(wp + c * 8);
        uint4 x8 = *reinterpret_cast<const uint4*>(x + c * 8);
        acc += dot8_i8_hfma2_div128(w8, x8);
    }
    acc = warp_reduce_sum(acc) * (scale[row] * 128.0f);
    if (lane == 0) out[row] = __float2half(acc);
}

__global__ void w8a16_add_argmax_s1_kernel(
    const half* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ scale, const half* __restrict__ base_row,
    float* __restrict__ blk_vals, int32_t* __restrict__ blk_idxs, int N, int K
) {
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + warp_id * 4;
    const int num_c8 = K >> 3;
    uint4 x8_cached = (num_c8 == 32) ? *reinterpret_cast<const uint4*>(x + lane * 8) : make_uint4(0u, 0u, 0u, 0u);

    float best_v = -1e30f;
    int best_i = 0;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        if (row < N) {
            const int8_t* wp = w + size_t(row) * K;
            float acc = 0.0f;
            if (num_c8 == 32) {
                int2 w8 = *reinterpret_cast<const int2*>(wp + lane * 8);
                acc = dot8_i8_hfma2_div128(w8, x8_cached);
            } else {
                for (int c = lane; c < num_c8; c += 32) {
                    int2  w8 = *reinterpret_cast<const int2*>(wp + c * 8);
                    uint4 x8 = *reinterpret_cast<const uint4*>(x + c * 8);
                    acc += dot8_i8_hfma2_div128(w8, x8);
                }
            }
            float val = warp_reduce_sum(acc) * (scale[row] * 128.0f) + __half2float(base_row[row]);
            if (lane == 0 && val > best_v) { best_v = val; best_i = row; }
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp_id] = best_v; s_i[warp_id] = best_i; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_v[0]; int32_t bi = s_i[0];
        #pragma unroll
        for (int w_i = 1; w_i < 8; ++w_i) {
            if (s_v[w_i] > bv) { bv = s_v[w_i]; bi = s_i[w_i]; }
        }
        blk_vals[blockIdx.x] = bv;
        blk_idxs[blockIdx.x] = bi;
    }
}

__global__ void argmax_reduce_s2_val_kernel(
    const float* __restrict__ vals, const int32_t* __restrict__ idxs,
    float* __restrict__ out_val, int64_t* __restrict__ out_idx, int n
) {
    const int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = bv; s_i[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_v[tid + stride] > s_v[tid]) {
            s_v[tid] = s_v[tid + stride];
            s_i[tid] = s_i[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) { out_val[0] = s_v[0]; out_idx[0] = int64_t(s_i[0]); }
}

__global__ void argmax_reduce_s2_kernel(
    const float* __restrict__ vals, const int32_t* __restrict__ idxs,
    int64_t* __restrict__ out_idx, int n
) {
    const int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = bv; s_i[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_v[tid + stride] > s_v[tid]) {
            s_v[tid] = s_v[tid + stride];
            s_i[tid] = s_i[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = int64_t(s_i[0]);
}

// step 6: W8A16 split-K. One block = 16 output rows x 4 warps. Warp s sums K-blocks [s*n/4, (s+1)*n/4) (the 32-wide
// tail goes to warp 3); the four partials are added as (0 + 1) + (2 + 3). That puts 4x the weight loads in flight:
// the one-warp-per-16-rows kernel ran at about a third of DRAM bandwidth. A row's result depends only on its own
// x row and the weights, so it is the same for every M and batch position (DSpark == M=1).
__global__ void w8a16_linear_splitk_kernel(
    const half* __restrict__ x, const int8_t* __restrict__ w,
    const float* __restrict__ scale, half* __restrict__ out, int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gid     = lane >> 2;
    const int tid     = lane & 3;

    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;
    const int sr0  = min(row0, N - 1);
    const int sr1  = min(row1, N - 1);

    const int8_t* w_r0 = w + size_t(sr0) * K;
    const int8_t* w_r1 = w + size_t(sr1) * K;
    const float sc0 = scale[sr0] * 128.0f;
    const float sc1 = scale[sr1] * 128.0f;
    const int num_b64 = K >> 6;
    const int b_lo = (warp_id * num_b64) >> 2, b_hi = ((warp_id + 1) * num_b64) >> 2;
    __shared__ float s_d[4][32][4];

    for (int m0 = 0; m0 < M; m0 += 8) {
        const int cnt = min(8, M - m0);
        const half* x_gid = (gid < cnt) ? (x + size_t(m0 + gid) * K) : nullptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 4
        for (int b = b_lo; b < b_hi; ++b) {
            const int k_off = (b << 6) + (tid << 4);
            const int4 w0 = *reinterpret_cast<const int4*>(w_r0 + k_off);
            const int4 w1 = *reinterpret_cast<const int4*>(w_r1 + k_off);
            const uint4 xa = x_gid ? *reinterpret_cast<const uint4*>(x_gid + k_off)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = x_gid ? *reinterpret_cast<const uint4*>(x_gid + k_off + 8) : make_uint4(0u, 0u, 0u, 0u);

            half2 a0_0, a0_1, a1_0, a1_1;
            unpack_i8x4_div128(w0.x, a0_0, a0_1); unpack_i8x4_div128(w1.x, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xa.x);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xa.y);

            unpack_i8x4_div128(w0.y, a0_0, a0_1); unpack_i8x4_div128(w1.y, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xa.z);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xa.w);

            unpack_i8x4_div128(w0.z, a0_0, a0_1); unpack_i8x4_div128(w1.z, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xb.x);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xb.y);

            unpack_i8x4_div128(w0.w, a0_0, a0_1); unpack_i8x4_div128(w1.w, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xb.z);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xb.w);
        }

        if (warp_id == 3 && (K & 32)) {
            const int k_off = (num_b64 << 6) + (tid << 3);
            const int2 w0 = *reinterpret_cast<const int2*>(w_r0 + k_off);
            const int2 w1 = *reinterpret_cast<const int2*>(w_r1 + k_off);
            const uint4 xa = x_gid ? *reinterpret_cast<const uint4*>(x_gid + k_off) : make_uint4(0u, 0u, 0u, 0u);
            half2 a0_0, a0_1, a1_0, a1_1;
            unpack_i8x4_div128(w0.x, a0_0, a0_1); unpack_i8x4_div128(w1.x, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xa.x);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xa.y);
            unpack_i8x4_div128(w0.y, a0_0, a0_1); unpack_i8x4_div128(w1.y, a1_0, a1_1);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_0), h2_bits(a1_0), xa.z);
            mma_m16n8k8_f32_f16(d0, d1, d2, d3, h2_bits(a0_1), h2_bits(a1_1), xa.w);
        }

        s_d[warp_id][lane][0] = d0; s_d[warp_id][lane][1] = d1; s_d[warp_id][lane][2] = d2; s_d[warp_id][lane][3] = d3;
        __syncthreads();
        if (warp_id == 0) {
            d0 = (s_d[0][lane][0] + s_d[1][lane][0]) + (s_d[2][lane][0] + s_d[3][lane][0]);
            d1 = (s_d[0][lane][1] + s_d[1][lane][1]) + (s_d[2][lane][1] + s_d[3][lane][1]);
            d2 = (s_d[0][lane][2] + s_d[1][lane][2]) + (s_d[2][lane][2] + s_d[3][lane][2]);
            d3 = (s_d[0][lane][3] + s_d[1][lane][3]) + (s_d[2][lane][3] + s_d[3][lane][3]);
            const int c0 = tid * 2, c1 = tid * 2 + 1;
            if (c0 < cnt) {
                if (row0 < N) out[size_t(m0 + c0) * N + row0] = __float2half(d0 * sc0);
                if (row1 < N) out[size_t(m0 + c0) * N + row1] = __float2half(d2 * sc1);
            }
            if (c1 < cnt) {
                if (row0 < N) out[size_t(m0 + c1) * N + row0] = __float2half(d1 * sc0);
                if (row1 < N) out[size_t(m0 + c1) * N + row1] = __float2half(d3 * sc1);
            }
        }
        __syncthreads();  // M > 8: the next batch reuses s_d
    }
}

// ============================================================================
// 7. CUDA-Graph-Safe Lock-Free 2-GPU P2P AllReduce (Double-Buffered)
// ============================================================================
__global__ void p2p_allreduce_fp16_kernel(
    half* __restrict__ local_data, half* __restrict__ peer_stage,
    const half* __restrict__ local_stage, uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ timeout_flag, int N
) {
    const int tid = threadIdx.x;
    const int N8 = N >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(local_data);
    uint4* dst_peer  = reinterpret_cast<uint4*>(peer_stage);
    for (int i = tid; i < N8; i += blockDim.x) dst_peer[i] = src[i];
    __syncthreads();

    if (tid == 0) {
        uint32_t seq = local_seq[0] + 1u;
        local_seq[0] = seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(seq) : "memory");
        uint64_t t0 = clock64();
        while (true) {
            uint32_t seen = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local_flag) : "memory");
            if (seen >= seq) break;
            if (clock64() - t0 > 300000000ULL) { timeout_flag[0] = 1; break; }
        }
    }
    __syncthreads();
    if (timeout_flag[0]) return;

    half2* l_h2 = reinterpret_cast<half2*>(local_data);
    const half2* p_h2 = reinterpret_cast<const half2*>(local_stage);
    const int N2 = N >> 1;
    for (int i = tid; i < N2; i += blockDim.x) l_h2[i] = __hadd2(l_h2[i], p_h2[i]);
}

// ============================================================================
// 7b. Fused P2P AllReduce + static short-conv4 + residual-stack write/accumulate + rollback hist.
//     grid = C/256 blocks x 128 threads; each block owns 256 channels and syncs through its own
//     flag slot (flags/seq sized >= C/256), so no grid barrier is needed. Sum is fp16 like the old
//     allreduce (fp32 MoE partials are rounded RN first, as .to(fp16) did); conv math matches
//     static_short_conv4_step_kernel. Replaces allreduce + conv (+ MoE cast) launches.
// ============================================================================
__device__ __forceinline__ half2 ld_pair_h2(const half* p, size_t off) {
    return *reinterpret_cast<const half2*>(p + off);
}
__device__ __forceinline__ half2 ld_pair_h2(const float* p, size_t off) {
    const float2 f = *reinterpret_cast<const float2*>(p + off);
    return __floats2half2_rn(f.x, f.y);
}

template <typename TIn>
__global__ void p2p_allreduce_sconv_kernel(
    const TIn* __restrict__ local_in, half* __restrict__ peer_stage, const half* local_stage,
    uint32_t* __restrict__ peer_flag, uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ timeout_flag,
    const half* __restrict__ weight, float* __restrict__ state, float* __restrict__ out,
    half* __restrict__ hist, int hist_stride, bool accumulate, int M, int C, float inv_scale
) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int ch = b * 256 + tid * 2;

    for (int t = 0; t < M; ++t) {
        const size_t off = size_t(t) * C + ch;
        *reinterpret_cast<half2*>(peer_stage + off) = ld_pair_h2(local_in, off);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        uint32_t seq = local_seq[b] + 1u;
        local_seq[b] = seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag + b), "r"(seq) : "memory");
        uint64_t t0 = clock64();
        while (true) {
            uint32_t seen = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local_flag + b) : "memory");
            if (seen >= seq) break;
            if (clock64() - t0 > 300000000ULL) { timeout_flag[0] = 1; break; }
        }
    }
    __syncthreads();
    if (timeout_flag[0]) return;

    float w[2][4], h[2][3];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) w[u][k] = __half2float(weight[(ch + u) * 4 + k]);
        #pragma unroll
        for (int k = 0; k < 3; ++k) h[u][k] = state[(ch + u) * 3 + k];
    }
    for (int t = 0; t < M; ++t) {
        const size_t off = size_t(t) * C + ch;
        const unsigned int pbits = __ldcg(reinterpret_cast<const unsigned int*>(local_stage + off));  // peer-written: skip L1
        const half2 s = __hadd2(ld_pair_h2(local_in, off), *reinterpret_cast<const half2*>(&pbits));
        if (hist) *reinterpret_cast<half2*>(hist + size_t(t) * hist_stride + ch) = s;
        const float2 cf = __half22float2(s);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float cur = u ? cf.y : cf.x;
            float y = (w[u][0] * h[u][0] + w[u][1] * h[u][1] + w[u][2] * h[u][2] + w[u][3] * cur + cur) * inv_scale;
            float* o = out + off + u;
            *o = accumulate ? __fadd_rn(*o, y) : y;
            h[u][0] = h[u][1]; h[u][1] = h[u][2]; h[u][2] = cur;
        }
    }
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) state[(ch + u) * 3 + k] = h[u][k];
    }
}

// ============================================================================
// 7c. CUDA-Graph-safe 2-GPU argmax exchange for the sharded DSpark Markov head.
//     Each rank sends (max_val, global_idx) of its vocab shard; both pick (val desc, idx asc),
//     so both ranks emit the same token. Stage = 2 slots x {val bits, idx}, slot = seq & 1.
// ============================================================================
__global__ void p2p_argmax_exchange_kernel(
    const float* __restrict__ val, const int64_t* __restrict__ idx, int offset,
    uint32_t* peer_stage, const uint32_t* local_stage,
    uint32_t* __restrict__ peer_flag, uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ timeout_flag, int64_t* __restrict__ out_idx
) {
    if (threadIdx.x != 0) return;
    const float v = val[0];
    const uint32_t gi = uint32_t(int(idx[0]) + offset);
    const uint32_t seq = local_seq[0] + 1u;
    local_seq[0] = seq;
    const int slot = int(seq & 1u) * 2;
    volatile uint32_t* ps = peer_stage;
    ps[slot] = __float_as_uint(v);
    ps[slot + 1] = gi;
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(seq) : "memory");
    uint64_t t0 = clock64();
    while (true) {
        uint32_t seen = 0u;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local_flag) : "memory");
        if (seen >= seq) break;
        if (clock64() - t0 > 300000000ULL) { timeout_flag[0] = 1; out_idx[0] = int64_t(gi); return; }
    }
    const volatile uint32_t* ls = local_stage;
    const float pv = __uint_as_float(ls[slot]);
    const uint32_t pi = ls[slot + 1];
    out_idx[0] = int64_t((pv > v || (pv == v && pi < gi)) ? pi : gi);
}

// ============================================================================
// C++ Launchers
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor> launch_moe_router_top8(
    torch::Tensor logits, c10::optional<torch::Tensor> gate_bias, double route_scale
) {
    c10::cuda::CUDAGuard guard(logits.device());
    int M = logits.size(0);
    auto topk_ids = torch::empty({M, 8}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
    auto topk_w   = torch::empty({M, 8}, torch::TensorOptions().dtype(torch::kFloat32).device(logits.device()));
    auto logits_f = logits.scalar_type() == torch::kFloat32 ? logits.contiguous() : logits.to(torch::kFloat32);
    c10::optional<torch::Tensor> bias_f;
    const float* bias_ptr = nullptr;
    if (gate_bias.has_value()) {
        bias_f = gate_bias->scalar_type() == torch::kFloat32 ? gate_bias->contiguous() : gate_bias->to(torch::kFloat32);
        bias_ptr = bias_f->data_ptr<float>();
    }
    moe_router_top8_sigmoid_kernel<<<M, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        logits_f.data_ptr<float>(), bias_ptr,
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(), float(route_scale), M);
    return {topk_ids, topk_w};
}

std::tuple<torch::Tensor, torch::Tensor> launch_moe_router_fp16_top8(
    torch::Tensor x_fp16, torch::Tensor w_fp16, c10::optional<torch::Tensor> gate_bias, double route_scale
) {
    c10::cuda::CUDAGuard guard(x_fp16.device());
    int M = x_fp16.size(0), D = x_fp16.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor logits_f;
    if (M <= 8) {
        logits_f = torch::empty({M, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(x_fp16.device()));
        const half* xp = reinterpret_cast<const half*>(x_fp16.data_ptr<at::Half>());
        const half* wp = reinterpret_cast<const half*>(w_fp16.data_ptr<at::Half>());
        float* lp = logits_f.data_ptr<float>();
        switch (M) {
            case 1: moe_router_gemv_fp16_kernel<1><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 2: moe_router_gemv_fp16_kernel<2><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 3: moe_router_gemv_fp16_kernel<3><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 4: moe_router_gemv_fp16_kernel<4><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 5: moe_router_gemv_fp16_kernel<5><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 6: moe_router_gemv_fp16_kernel<6><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            case 7: moe_router_gemv_fp16_kernel<7><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
            default: moe_router_gemv_fp16_kernel<8><<<32, 128, 0, stream>>>(xp, wp, lp, D); break;
        }
    } else {
        logits_f = at::linear(x_fp16, w_fp16).to(torch::kFloat32);
    }
    auto topk_ids = torch::empty({M, 8}, torch::TensorOptions().dtype(torch::kInt32).device(x_fp16.device()));
    auto topk_w   = torch::empty({M, 8}, torch::TensorOptions().dtype(torch::kFloat32).device(x_fp16.device()));
    const float* bias_ptr = gate_bias.has_value() ? gate_bias->data_ptr<float>() : nullptr;
    moe_router_top8_sigmoid_kernel<<<M, 128, 0, stream>>>(
        logits_f.data_ptr<float>(), bias_ptr,
        topk_ids.data_ptr<int32_t>(), topk_w.data_ptr<float>(), float(route_scale), M);
    return {topk_ids, topk_w};
}

// Fixed-order sum of each token's 8 expert outputs (replaces fp32 atomicAdd, whose order varied run to run).
// Same fmaf chain as the m1 down kernels; outer_s == nullptr means mxfp8 (weight x16).
// v16.3b: float4-vectorized fixed-order pair reduction (exact same fmaf chain)
__global__ void moe_pair_reduce_kernel(
    const float* __restrict__ pair_out, const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const float* __restrict__ outer_s, float* __restrict__ out, int D
) {
    const int t = blockIdx.y, col4 = blockIdx.x * 128 + threadIdx.x, D4 = D >> 2;
    if (col4 >= D4) return;
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int pr = t * 8 + k;
        const float w = outer_s ? topk_weights[pr] * outer_s[topk_ids[pr]] : topk_weights[pr] * 16.0f;
        const float4 v = reinterpret_cast<const float4*>(pair_out + size_t(pr) * D)[col4];
        tot.x = fmaf(v.x, w, tot.x);
        tot.y = fmaf(v.y, w, tot.y);
        tot.z = fmaf(v.z, w, tot.z);
        tot.w = fmaf(v.w, w, tot.w);
    }
    reinterpret_cast<float4*>(out + size_t(t) * D)[col4] = tot;
}

// step 5c: prefill (M > 8) takes 4 batches of 8 pairs per weight pass; decode keeps 1 (same per-pair math, fewer registers)
#define MOE_LARGE_LAUNCH(KERNEL, GRID, ...) \
    do { if (M > 8) KERNEL<4><<<GRID, 64, 0, stream>>>(__VA_ARGS__); \
         else       KERNEL<1><<<GRID, 64, 0, stream>>>(__VA_ARGS__); } while (0)
#define MOE_LARGE_LAUNCH_TILED(K_BASE, K_TILED, NB_TILED, TH_TILED, GRID_BASE, GX_TILED, GY_BASE, UOFF, LU, CNT, ...) \
    do { \
        if (M > 8) { \
            const int _tile_sz = 8 * (NB_TILED); \
            const int _max_tiles = (M * 8 + _tile_sz - 1) / _tile_sz + (GY_BASE); \
            auto _tw = get_moe_tile_worklist(_max_tiles); \
            moe_build_tiles_kernel<<<1, 128, 0, stream>>>((LU), (CNT), (UOFF), _tw.tile_u, _tw.tile_base, _tw.tile_cnt, _tile_sz, _max_tiles); \
            K_TILED<NB_TILED><<<dim3((GX_TILED), _max_tiles), (TH_TILED), 0, stream>>>(__VA_ARGS__, _tw.tile_u, _tw.tile_base, _tw.tile_cnt); \
        } else { \
            K_BASE<1><<<GRID_BASE, 64, 0, stream>>>(__VA_ARGS__); \
        } \
    } while (0)
#define MOE_LARGE_LAUNCH_SX_TILED(K_BASE, K_SX_TILED, GRID_BASE, GX_SX, GY_BASE, UOFF, LU, CNT, ...) \
    do { \
        if (M > 8) { \
            const int _max_tiles = (M * 8 + 63) / 64 + (GY_BASE); \
            auto _tw = get_moe_tile_worklist(_max_tiles); \
            moe_build_tiles_kernel<<<1, 128, 0, stream>>>((LU), (CNT), (UOFF), _tw.tile_u, _tw.tile_base, _tw.tile_cnt, 64, _max_tiles); \
            K_SX_TILED<8><<<dim3((GX_SX), _max_tiles), 128, 0, stream>>>(__VA_ARGS__, _tw.tile_u, _tw.tile_base, _tw.tile_cnt); \
        } else { \
            K_BASE<1><<<GRID_BASE, 64, 0, stream>>>(__VA_ARGS__); \
        } \
    } while (0)
#define MOE_LARGE_LAUNCH_SX(K_BASE, K_SX, GRID_BASE, GRID_SX, ...) \
    do { if (M > 8) K_SX<8><<<GRID_SX, 128, 0, stream>>>(__VA_ARGS__); \
         else       K_BASE<1><<<GRID_BASE, 64, 0, stream>>>(__VA_ARGS__); } while (0)

torch::Tensor launch_nvfp4_moe_forward(
    torch::Tensor x, torch::Tensor w_gate_up, torch::Tensor s_gate_up, torch::Tensor outer_gu,
    torch::Tensor w_down, torch::Tensor s_down, torch::Tensor outer_down,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double gate_softcap, double up_softcap,
    bool return_fp32
) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), D = x.size(1), I = w_gate_up.size(1) / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto inter = torch::empty({M, 8, I}, x.options());


    int total_pairs = M * 8;
    TORCH_CHECK(total_pairs <= 8192, "MoE supports M <= 1024 (total_pairs <= 8192)");
    auto opts_i  = torch::TensorOptions().dtype(torch::kInt32).device(x.device());
    auto u_exp   = torch::empty({total_pairs}, opts_i);
    auto u_off   = torch::empty({total_pairs + 1}, opts_i);
    auto p_idx   = torch::empty({total_pairs}, opts_i);
    auto small_u = torch::empty({total_pairs}, opts_i);
    auto large_u = torch::empty({total_pairs}, opts_i);
    auto cnts    = torch::empty({2}, opts_i);
    build_expert_groups_bucketed_kernel<<<1, 128, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), u_exp.data_ptr<int32_t>(),
        u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(),
        small_u.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(),
        cnts.data_ptr<int32_t>(), total_pairs);

    auto pair_out = torch::empty({total_pairs, D}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    int max_large_gy = std::min(total_pairs, 128);

    MOE_LARGE_LAUNCH_SX_TILED(nvfp4_moe_gate_up_large_tc_kernel, nvfp4_moe_gate_up_sx_4warp_tiled_kernel, dim3((I + 31) / 32, max_large_gy), ((I) + 63) / 64, max_large_gy, u_off.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<const half*>(x.data_ptr<at::Half>()), w_gate_up.data_ptr<uint8_t>(), s_gate_up.data_ptr<uint8_t>(), outer_gu.data_ptr<float>(), u_exp.data_ptr<int32_t>(), u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<half*>(inter.data_ptr<at::Half>()), D, I, float(gate_softcap), float(up_softcap));

    MOE_LARGE_LAUNCH_SX_TILED(nvfp4_moe_down_large_tc_kernel, nvfp4_moe_down_sx_4warp_tiled_kernel, dim3((D + 31) / 32, max_large_gy), ((D) + 63) / 64, max_large_gy, u_off.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<const half*>(inter.data_ptr<at::Half>()), w_down.data_ptr<uint8_t>(), s_down.data_ptr<uint8_t>(), outer_down.data_ptr<float>(), topk_weights.data_ptr<float>(), u_exp.data_ptr<int32_t>(), u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), pair_out.data_ptr<float>(), D, I);

    auto out_fp32 = torch::empty({M, D}, pair_out.options());
    moe_pair_reduce_kernel<<<dim3(((D >> 2) + 127) / 128, M), 128, 0, stream>>>(pair_out.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), outer_down.data_ptr<float>(), out_fp32.data_ptr<float>(), D);
    return return_fp32 ? out_fp32 : out_fp32.to(torch::kFloat16);
}

torch::Tensor launch_mxfp8_moe_forward(
    torch::Tensor x, torch::Tensor w_gate_up, torch::Tensor s_gate_up,
    torch::Tensor w_down, torch::Tensor s_down,
    torch::Tensor topk_ids, torch::Tensor topk_weights, double gate_softcap, double up_softcap,
    bool return_fp32
) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), D = x.size(1), I = w_gate_up.size(1) / 2;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto inter = torch::empty({M, 8, I}, x.options());


    int total_pairs = M * 8;
    TORCH_CHECK(total_pairs <= 8192, "MoE supports M <= 1024 (total_pairs <= 8192)");
    auto opts_i  = torch::TensorOptions().dtype(torch::kInt32).device(x.device());
    auto u_exp   = torch::empty({total_pairs}, opts_i);
    auto u_off   = torch::empty({total_pairs + 1}, opts_i);
    auto p_idx   = torch::empty({total_pairs}, opts_i);
    auto small_u = torch::empty({total_pairs}, opts_i);
    auto large_u = torch::empty({total_pairs}, opts_i);
    auto cnts    = torch::empty({2}, opts_i);
    build_expert_groups_bucketed_kernel<<<1, 128, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), u_exp.data_ptr<int32_t>(),
        u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(),
        small_u.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(),
        cnts.data_ptr<int32_t>(), total_pairs);

    auto pair_out = torch::empty({total_pairs, D}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    int max_large_gy = std::min(total_pairs, 128);

    MOE_LARGE_LAUNCH_TILED(mxfp8_moe_gate_up_large_tc_kernel, mxfp8_moe_gate_up_large_tc_tiled_kernel, 4, 64, dim3((I + 31) / 32, max_large_gy), (I + 31) / 32, max_large_gy, u_off.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<const half*>(x.data_ptr<at::Half>()), w_gate_up.data_ptr<uint8_t>(), s_gate_up.data_ptr<uint8_t>(), u_exp.data_ptr<int32_t>(), u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<half*>(inter.data_ptr<at::Half>()), D, I, float(gate_softcap), float(up_softcap));

    MOE_LARGE_LAUNCH_TILED(mxfp8_moe_down_large_tc_kernel, mxfp8_moe_down_sx_4warp_tiled_kernel, 8, 128, dim3((D + 31) / 32, max_large_gy), ((D) + 63) / 64, max_large_gy, u_off.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), reinterpret_cast<const half*>(inter.data_ptr<at::Half>()), w_down.data_ptr<uint8_t>(), s_down.data_ptr<uint8_t>(), topk_weights.data_ptr<float>(), u_exp.data_ptr<int32_t>(), u_off.data_ptr<int32_t>(), p_idx.data_ptr<int32_t>(), large_u.data_ptr<int32_t>(), cnts.data_ptr<int32_t>(), pair_out.data_ptr<float>(), D, I);

    auto out_fp32 = torch::empty({M, D}, pair_out.options());
    moe_pair_reduce_kernel<<<dim3(((D >> 2) + 127) / 128, M), 128, 0, stream>>>(pair_out.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), nullptr, out_fp32.data_ptr<float>(), D);
    return return_fp32 ? out_fp32 : out_fp32.to(torch::kFloat16);
}

torch::Tensor launch_w8a16_linear(torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), K = x.size(1), N = w_int8.size(0);
    TORCH_CHECK((K & 31) == 0, "w8a16_linear requires K divisible by 32");
    auto out = torch::empty({M, N}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    // one kernel for every M and N: M == 1 and verify rows share the same math
    w8a16_linear_splitk_kernel<<<(N + 15) / 16, 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        w_int8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), M, N, K);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> launch_w8a16_add_max(
    torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale, torch::Tensor base_row
) {
    c10::cuda::CUDAGuard guard(x.device());
    int K = x.size(-1), N = w_int8.size(0);
    int n_blks = (N + 31) / 32;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto blk_v = torch::empty({n_blks}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto blk_i = torch::empty({n_blks}, torch::TensorOptions().dtype(torch::kInt32).device(x.device()));
    auto out_v = torch::empty({1}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto out_i = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));

    w8a16_add_argmax_s1_kernel<<<n_blks, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        w_int8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
        reinterpret_cast<const half*>(base_row.data_ptr<at::Half>()),
        blk_v.data_ptr<float>(), blk_i.data_ptr<int32_t>(), N, K);
    argmax_reduce_s2_val_kernel<<<1, 256, 0, stream>>>(
        blk_v.data_ptr<float>(), blk_i.data_ptr<int32_t>(),
        out_v.data_ptr<float>(), out_i.data_ptr<int64_t>(), n_blks);
    return {out_v, out_i};
}

torch::Tensor launch_w8a16_add_argmax(
    torch::Tensor x, torch::Tensor w_int8, torch::Tensor w_scale, torch::Tensor base_row
) {
    c10::cuda::CUDAGuard guard(x.device());
    int K = x.size(-1), N = w_int8.size(0);
    int n_blks = (N + 31) / 32;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto blk_v = torch::empty({n_blks}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto blk_i = torch::empty({n_blks}, torch::TensorOptions().dtype(torch::kInt32).device(x.device()));
    auto out_i = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt64).device(x.device()));

    w8a16_add_argmax_s1_kernel<<<n_blks, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        w_int8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
        reinterpret_cast<const half*>(base_row.data_ptr<at::Half>()),
        blk_v.data_ptr<float>(), blk_i.data_ptr<int32_t>(), N, K);
    argmax_reduce_s2_kernel<<<1, 256, 0, stream>>>(
        blk_v.data_ptr<float>(), blk_i.data_ptr<int32_t>(), out_i.data_ptr<int64_t>(), n_blks);
    return out_i;
}

void launch_p2p_allreduce_fp16(
    torch::Tensor local_data, torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq,
    torch::Tensor timeout_flag
) {
    c10::cuda::CUDAGuard guard(local_data.device());
    int N = int(local_data.numel());
    TORCH_CHECK((N & 7) == 0, "p2p_allreduce_fp16 requires numel divisible by 8");
    p2p_allreduce_fp16_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<half*>(local_data.data_ptr<at::Half>()),
        reinterpret_cast<half*>(peer_stage.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(local_stage.data_ptr<at::Half>()),
        reinterpret_cast<uint32_t*>(peer_flag.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(local_flag.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(local_seq.data_ptr<int32_t>()),
        timeout_flag.data_ptr<int32_t>(), N);
}

} // namespace loopt4

namespace loopt4 {

// v16.1: 1-pass INT8->FP16 rowwise weight dequantization (replaces w_q.to(fp16) * w_s in prefill)
__global__ void dequant_w8_to_fp16_kernel(
    const int8_t* __restrict__ w_q, const float* __restrict__ w_s,
    half* __restrict__ out, int N, int K
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= N) return;
    const int lane = threadIdx.x & 63;
    const int n_c16 = K >> 4;
    const half2 sc2 = __float2half2_rn(w_s[row] * 128.0f);
    const int8_t* wp = w_q + size_t(row) * K;
    half* op = out + size_t(row) * K;

    for (int c = lane; c < n_c16; c += 64) {
        const int4 w16 = *reinterpret_cast<const int4*>(wp + (c << 4));
        half2 h0, h1, h2, h3, h4, h5, h6, h7;
        unpack_i8x4_div128(w16.x, h0, h1);
        unpack_i8x4_div128(w16.y, h2, h3);
        unpack_i8x4_div128(w16.z, h4, h5);
        unpack_i8x4_div128(w16.w, h6, h7);
        uint4* dst = reinterpret_cast<uint4*>(op + (c << 4));
        dst[0] = make_uint4(h2_bits(__hmul2(h0, sc2)), h2_bits(__hmul2(h1, sc2)),
                            h2_bits(__hmul2(h2, sc2)), h2_bits(__hmul2(h3, sc2)));
        dst[1] = make_uint4(h2_bits(__hmul2(h4, sc2)), h2_bits(__hmul2(h5, sc2)),
                            h2_bits(__hmul2(h6, sc2)), h2_bits(__hmul2(h7, sc2)));
    }
}

__device__ __forceinline__ uint4 ld_vec8_h2(const half* p, size_t idx8) {
    return reinterpret_cast<const uint4*>(p)[idx8];
}
__device__ __forceinline__ uint4 ld_vec8_h2(const float* p, size_t idx8) {
    const float4 a = reinterpret_cast<const float4*>(p)[idx8 * 2];
    const float4 b = reinterpret_cast<const float4*>(p)[idx8 * 2 + 1];
    return make_uint4(
        h2_bits(__floats2half2_rn(a.x, a.y)), h2_bits(__floats2half2_rn(a.z, a.w)),
        h2_bits(__floats2half2_rn(b.x, b.y)), h2_bits(__floats2half2_rn(b.z, b.w)));
}

// v16.1: Multi-CTA coalesced 16-byte (uint4) P2P AllReduce for prefill (M > 8); in-place into local_stage (0 allocs)
template <typename TIn>
__global__ void p2p_allreduce_vec16_kernel(
    const TIn* __restrict__ local_in, half* peer_stage, half* local_stage,
    uint32_t* __restrict__ peer_flag, uint32_t* __restrict__ local_flag, uint32_t* __restrict__ local_seq,
    int32_t* __restrict__ timeout_flag, size_t N8
) {
    const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x;
    const size_t i0 = (size_t(b) * N8) / nb;
    const size_t i1 = (size_t(b + 1) * N8) / nb;

    uint4* dst_peer = reinterpret_cast<uint4*>(peer_stage);
    for (size_t i = i0 + tid; i < i1; i += blockDim.x) {
        dst_peer[i] = ld_vec8_h2(local_in, i);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        uint32_t seq = local_seq[b] + 1u;
        local_seq[b] = seq;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag + b), "r"(seq) : "memory");
        uint64_t t0 = clock64();
        while (true) {
            uint32_t seen = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(local_flag + b) : "memory");
            if (seen >= seq) break;
            if (clock64() - t0 > 300000000ULL) { timeout_flag[0] = 1; break; }
        }
    }
    __syncthreads();
    if (timeout_flag[0]) return;

    uint4* stage_u4 = reinterpret_cast<uint4*>(local_stage);
    for (size_t i = i0 + tid; i < i1; i += blockDim.x) {
        const uint4 lv = ld_vec8_h2(local_in, i);
        const uint4 pv = __ldcg(stage_u4 + i);
        stage_u4[i] = make_uint4(
            h2_bits(__hadd2(*reinterpret_cast<const half2*>(&lv.x), *reinterpret_cast<const half2*>(&pv.x))),
            h2_bits(__hadd2(*reinterpret_cast<const half2*>(&lv.y), *reinterpret_cast<const half2*>(&pv.y))),
            h2_bits(__hadd2(*reinterpret_cast<const half2*>(&lv.z), *reinterpret_cast<const half2*>(&pv.z))),
            h2_bits(__hadd2(*reinterpret_cast<const half2*>(&lv.w), *reinterpret_cast<const half2*>(&pv.w))));
    }
}

void preload_static_short_conv4();
torch::Tensor launch_static_short_conv4(
    torch::Tensor x, torch::Tensor weight, torch::Tensor state, bool out_fp32,
    c10::optional<torch::Tensor> out, bool accumulate, c10::optional<torch::Tensor> hist);

torch::Tensor launch_dequant_w8_fp16(torch::Tensor w_int8, torch::Tensor w_scale) {
    c10::cuda::CUDAGuard guard(w_int8.device());
    TORCH_CHECK(w_int8.is_contiguous() && w_scale.is_contiguous(), "dequant_w8_fp16: contiguous inputs");
    const int N = int(w_int8.size(0)), K = int(w_int8.size(1));
    TORCH_CHECK((K & 15) == 0, "dequant_w8_fp16: K must be divisible by 16");
    auto out = torch::empty({N, K}, w_int8.options().dtype(torch::kFloat16));
    dequant_w8_to_fp16_kernel<<<(N + 3) / 4, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        w_int8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), N, K);
    return out;
}

void launch_p2p_allreduce_sconv(
    torch::Tensor local_in, torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq, torch::Tensor timeout_flag,
    torch::Tensor weight, torch::Tensor state, torch::Tensor out, bool accumulate, c10::optional<torch::Tensor> hist
) {
    c10::cuda::CUDAGuard guard(local_in.device());
    const int M = local_in.size(0), C = local_in.size(1);
    TORCH_CHECK(local_in.is_contiguous() && C % 256 == 0, "p2p_allreduce_sconv: contiguous [M, C], C % 256 == 0");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32 && out.size(0) == M && out.size(1) == C,
                "p2p_allreduce_sconv: out must be contiguous fp32 [M, C]");
    TORCH_CHECK(peer_stage.numel() >= int64_t(M) * C && local_stage.numel() >= int64_t(M) * C, "p2p_allreduce_sconv: stage too small");
    TORCH_CHECK(peer_flag.numel() >= C / 256 && local_flag.numel() >= C / 256 && local_seq.numel() >= C / 256,
                "p2p_allreduce_sconv: need one flag/seq slot per 256 channels");
    half* hist_ptr = nullptr;
    int hist_stride = 0;
    if (hist.has_value()) {
        TORCH_CHECK(hist->scalar_type() == torch::kFloat16 && hist->stride(1) == 1 && hist->size(0) >= M && hist->size(1) == C,
                    "p2p_allreduce_sconv: bad hist");
        hist_ptr = reinterpret_cast<half*>(hist->data_ptr<at::Half>());
        hist_stride = int(hist->stride(0));
    }
    constexpr float kInvSqrt5 = 0.44721359549995793f;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* ps = reinterpret_cast<half*>(peer_stage.data_ptr<at::Half>());
    auto* ls = reinterpret_cast<const half*>(local_stage.data_ptr<at::Half>());
    auto* pf = reinterpret_cast<uint32_t*>(peer_flag.data_ptr<int32_t>());
    auto* lf = reinterpret_cast<uint32_t*>(local_flag.data_ptr<int32_t>());
    auto* sq = reinterpret_cast<uint32_t*>(local_seq.data_ptr<int32_t>());
    auto* wp = reinterpret_cast<const half*>(weight.data_ptr<at::Half>());
    if (M > 8) {
        preload_static_short_conv4();
        const int n_blks = std::min({32, int(peer_flag.numel()), int(local_flag.numel()), int(local_seq.numel())});
        const size_t N8 = (size_t(M) * C) >> 3;
        TORCH_CHECK(local_stage.is_contiguous(), "p2p_allreduce_sconv: local_stage must be contiguous");
        auto* ls_rw = reinterpret_cast<half*>(local_stage.data_ptr<at::Half>());
        if (local_in.scalar_type() == torch::kFloat32) {
            p2p_allreduce_vec16_kernel<float><<<n_blks, 256, 0, stream>>>(
                local_in.data_ptr<float>(), ps, ls_rw, pf, lf, sq, timeout_flag.data_ptr<int32_t>(), N8);
        } else {
            TORCH_CHECK(local_in.scalar_type() == torch::kFloat16, "p2p_allreduce_sconv: fp16 or fp32 input");
            p2p_allreduce_vec16_kernel<half><<<n_blks, 256, 0, stream>>>(
                reinterpret_cast<const half*>(local_in.data_ptr<at::Half>()), ps, ls_rw, pf, lf, sq, timeout_flag.data_ptr<int32_t>(), N8);
        }
        auto summed_view = local_stage.view({-1}).narrow(0, 0, int64_t(M) * C).view({M, C});
        launch_static_short_conv4(summed_view, weight, state, true, out, accumulate, hist);
        return;
    }
    if (local_in.scalar_type() == torch::kFloat32) {
        p2p_allreduce_sconv_kernel<float><<<C / 256, 128, 0, stream>>>(
            local_in.data_ptr<float>(), ps, ls, pf, lf, sq, timeout_flag.data_ptr<int32_t>(),
            wp, state.data_ptr<float>(), out.data_ptr<float>(), hist_ptr, hist_stride, accumulate, M, C, kInvSqrt5);
    } else {
        TORCH_CHECK(local_in.scalar_type() == torch::kFloat16, "p2p_allreduce_sconv: fp16 or fp32 input");
        p2p_allreduce_sconv_kernel<half><<<C / 256, 128, 0, stream>>>(
            reinterpret_cast<const half*>(local_in.data_ptr<at::Half>()), ps, ls, pf, lf, sq, timeout_flag.data_ptr<int32_t>(),
            wp, state.data_ptr<float>(), out.data_ptr<float>(), hist_ptr, hist_stride, accumulate, M, C, kInvSqrt5);
    }
}

void launch_p2p_argmax_exchange(
    torch::Tensor val, torch::Tensor idx, int64_t offset,
    torch::Tensor peer_stage, torch::Tensor local_stage,
    torch::Tensor peer_flag, torch::Tensor local_flag, torch::Tensor local_seq, torch::Tensor timeout_flag,
    torch::Tensor out_idx
) {
    c10::cuda::CUDAGuard guard(val.device());
    TORCH_CHECK(peer_stage.numel() >= 4 && local_stage.numel() >= 4, "p2p_argmax_exchange: stage needs 4 int32");
    TORCH_CHECK(out_idx.scalar_type() == torch::kInt64 && idx.scalar_type() == torch::kInt64, "p2p_argmax_exchange: int64 idx/out");
    p2p_argmax_exchange_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        val.data_ptr<float>(), idx.data_ptr<int64_t>(), int(offset),
        reinterpret_cast<uint32_t*>(peer_stage.data_ptr<int32_t>()),
        reinterpret_cast<const uint32_t*>(local_stage.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(peer_flag.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(local_flag.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(local_seq.data_ptr<int32_t>()),
        timeout_flag.data_ptr<int32_t>(), out_idx.data_ptr<int64_t>());
}

} // namespace loopt4
