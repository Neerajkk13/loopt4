#include "common_sm75.cuh"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace loopt4 {

// v16.1: 192 threads (6 warps, 93.75% occ on sm_75) x 3 float4s = 2304 floats; grid dim3(Q, M) shares block_sums in L2
__global__ void attn_res_fp32_kernel(
    const float* __restrict__ block_sums, const float* __restrict__ queries,
    const half* __restrict__ rms_weight, float* __restrict__ out_fp32, half* __restrict__ out_fp16,
    int M, int num_blocks, int rms_stride, float eps
) {
    constexpr int D = 2304, MAXB = 6;
    const int q_idx = blockIdx.x, tok = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;

    const float4* q4 = reinterpret_cast<const float4*>(queries + size_t(q_idx) * D);
    float4 q_reg[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) q_reg[k] = q4[tid + k * 192];

    __shared__ float s_w[MAXB];
    __shared__ float s_part[6][2 * MAXB];
    __shared__ float s_red[6];

    float part[2 * MAXB];
    #pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        float sq_sum = 0.0f, dot_q = 0.0f;
        if (b < num_blocks) {
            const float4* v4 = reinterpret_cast<const float4*>(block_sums + (size_t(b) * M + tok) * D);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float4 v = v4[tid + k * 192];
                const float4 q = q_reg[k];
                sq_sum = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_sum))));
                dot_q  = fmaf(v.x, q.x, fmaf(v.y, q.y, fmaf(v.z, q.z, fmaf(v.w, q.w, dot_q))));
            }
        }
        part[b] = sq_sum;
        part[MAXB + b] = dot_q;
    }
    {
        const int lane = tid & 31, wid = tid >> 5;
        #pragma unroll
        for (int j = 0; j < 2 * MAXB; ++j) {
            float v = warp_reduce_sum(part[j]);
            if (lane == 0) s_part[wid][j] = v;
        }
        __syncthreads();
        if (wid == 0) {
            #pragma unroll
            for (int j = 0; j < 2 * MAXB; ++j) part[j] = warp_reduce_sum(lane < 6 ? s_part[lane][j] : 0.0f);
            if (lane == 0) {
                float alpha[MAXB], inv_rms[MAXB], mx = -1e30f;
                for (int b = 0; b < num_blocks; ++b) {
                    float inv_r = rsqrtf(part[b] / float(D) + eps);
                    inv_rms[b] = inv_r;
                    alpha[b]   = (part[MAXB + b] * inv_r) * (1.0f / 48.0f);
                    mx = fmaxf(mx, alpha[b]);
                }
                float denom = 0.0f;
                for (int b = 0; b < num_blocks; ++b) { alpha[b] = expf(alpha[b] - mx); denom += alpha[b]; }
                float inv_d = 1.0f / denom;
                for (int b = 0; b < num_blocks; ++b) s_w[b] = (alpha[b] * inv_d) * inv_rms[b];
            }
        }
        __syncthreads();
    }

    float4 reg_x[3];
    float sq_final = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int vi = tid + k * 192;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int b = 0; b < num_blocks; ++b) {
            const float wb = s_w[b];
            const float4 v = reinterpret_cast<const float4*>(block_sums + (size_t(b) * M + tok) * D)[vi];
            acc.x = fmaf(v.x, wb, acc.x);
            acc.y = fmaf(v.y, wb, acc.y);
            acc.z = fmaf(v.z, wb, acc.z);
            acc.w = fmaf(v.w, wb, acc.w);
        }
        reg_x[k] = acc;
        sq_final = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq_final))));
    }

    const size_t out_off = (size_t(q_idx) * M + tok) * D;
    if (rms_weight != nullptr) {
        const float inv_f = rsqrtf(block_reduce_sum<6>(sq_final, s_red) / float(D) + eps);
        const uint2* rw2 = reinterpret_cast<const uint2*>(rms_weight + size_t(q_idx) * rms_stride);
        uint2* out2 = reinterpret_cast<uint2*>(out_fp16 + out_off);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int vi = tid + k * 192;
            const uint2 rbits = rw2[vi];
            const float2 r0 = __half22float2(*reinterpret_cast<const half2*>(&rbits.x));
            const float2 r1 = __half22float2(*reinterpret_cast<const half2*>(&rbits.y));
            const float4 ax = reg_x[k];
            const half2 h0 = __floats2half2_rn(ax.x * inv_f * r0.x, ax.y * inv_f * r0.y);
            const half2 h1 = __floats2half2_rn(ax.z * inv_f * r1.x, ax.w * inv_f * r1.y);
            out2[vi] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    } else {
        float4* out4 = reinterpret_cast<float4*>(out_fp32 + out_off);
        #pragma unroll
        for (int k = 0; k < 3; ++k) out4[tid + k * 192] = reg_x[k];
    }
}

// ============================================================================
// Zero-Spill Templated <M_VAL> Fused Message Controller Pipeline
// ============================================================================
__global__ void pair_rmsnorm_fp16_kernel(
    const float* __restrict__ dest, const float* __restrict__ msg,
    half* __restrict__ pair_out, int M, int dest_s_stride, float eps
) {
    constexpr int D = 2304;
    const int tok = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];

    const float* d_p = dest + (size_t(s) * dest_s_stride + tok) * D;
    const float* m_p = msg  + (size_t(s) * M + tok) * D;

    float d_reg[9], m_reg[9];
    float sq_d = 0.0f, sq_m = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        d_reg[k] = d_p[i]; sq_d += d_reg[k] * d_reg[k];
        m_reg[k] = m_p[i]; sq_m += m_reg[k] * m_reg[k];
    }
    float inv_d = rsqrtf(block_reduce_sum<8>(sq_d, s_red) / float(D) + eps);
    float inv_m = rsqrtf(block_reduce_sum<8>(sq_m, s_red) / float(D) + eps);

    half* out_p = pair_out + (size_t(s) * M + tok) * (2 * D);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        out_p[i]     = __float2half(d_reg[k] * inv_d);
        out_p[D + i] = __float2half(m_reg[k] * inv_m);
    }
}

template <int M_VAL>
__global__ void ctrl_down_64_kernel(
    const half* __restrict__ pair,      // [S, M, 4608] fp16
    const half* __restrict__ ctrl_down, // [S, 64, 4608] fp16
    float* __restrict__ hidden_out      // [S, M, 64] fp32
) {
    constexpr int K2 = 4608;
    const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_red[4];

    const half* w_p = ctrl_down + (size_t(s) * 64 + r) * K2;
    const half* p_base = pair + size_t(s) * M_VAL * K2;

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int c = tid; c < (K2 >> 3); c += 128) {
        uint4 w8 = *reinterpret_cast<const uint4*>(w_p + c * 8);
        const half2* wh = reinterpret_cast<const half2*>(&w8);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            uint4 x8 = *reinterpret_cast<const uint4*>(p_base + size_t(m) * K2 + c * 8);
            const half2* xh = reinterpret_cast<const half2*>(&x8);
            half2 h = __hmul2(wh[0], xh[0]);
            h = __hfma2(wh[1], xh[1], h);
            h = __hfma2(wh[2], xh[2], h);
            h = __hfma2(wh[3], xh[3], h);
            acc[m] += __low2float(h) + __high2float(h);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float tot = block_reduce_sum<4>(acc[m], s_red);
        if (tid == 0) hidden_out[(size_t(s) * M_VAL + m) * 64 + r] = tot;
    }
}

template <int M_VAL>
__global__ void ctrl_gf_blend_part_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ msg,
    const float* __restrict__ hidden,     // [S, M, 64] fp32
    const half* __restrict__ ctrl_gf_t,   // [S, 64, 4608] fp16
    float* __restrict__ blended_tmp,      // [S, M, 2304] fp32
    float* __restrict__ sq_accum,         // [18, S, M] fp32 per-block partials
    int dest_s_stride
) {
    constexpr int D = 2304;
    const int d   = blockIdx.x * 128 + threadIdx.x;
    const int s   = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float s_h[M_VAL][64];
    __shared__ float s_red[4];

    const float* h_s = hidden + size_t(s) * M_VAL * 64;
    const int total_h = M_VAL * 64;
    for (int i = tid; i < total_h; i += 128) s_h[i >> 6][i & 63] = h_s[i];
    __syncthreads();

    float g_acc[M_VAL], f_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g_acc[m] = 0.0f; f_acc[m] = 0.0f; }

    const half* gf_s = ctrl_gf_t + size_t(s) * 64 * (2 * D) + d;
    for (int r = 0; r < 64; ++r) {
        const half* row_p = gf_s + size_t(r) * (2 * D);
        float wg = __half2float(row_p[0]);
        float wf = __half2float(row_p[D]);
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float hm = s_h[m][r];
            g_acc[m] = fmaf(hm, wg, g_acc[m]);
            f_acc[m] = fmaf(hm, wf, f_acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float dp = dest[(size_t(s) * dest_s_stride + m) * D + d];
        float mp = msg[(size_t(s) * M_VAL + m) * D + d];
        float val = (1.0f - tanhf(f_acc[m])) * dp + tanhf(g_acc[m]) * mp;
        blended_tmp[(size_t(s) * M_VAL + m) * D + d] = val;
        float bsq = block_reduce_sum<4>(val * val, s_red);
        if (tid == 0) sq_accum[(blockIdx.x * gridDim.y + s) * M_VAL + m] = bsq;  // summed in fixed order by finalize
    }
}

__global__ void ctrl_rmsnorm_finalize_kernel(
    const float* __restrict__ blended_tmp,
    const float* __restrict__ sq_accum,
    const half* __restrict__ norm_weight,
    half* __restrict__ out,
    int M, int norm_s_stride, float eps
) {
    constexpr int D = 2304;
    const int tok = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float ss = 0.0f;
    for (int b = 0; b < D / 128; ++b) ss += sq_accum[(b * gridDim.y + s) * M + tok];  // blend_part grid.x = D/128
    const float inv_r = rsqrtf(ss / float(D) + eps);
    const float* src = blended_tmp + (size_t(s) * M + tok) * D;
    const half*  nw  = norm_weight + size_t(s) * norm_s_stride;
    half*        dst = out + (size_t(s) * M + tok) * D;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        dst[i] = __float2half(src[i] * inv_r * __half2float(nw[i]));
    }
}

__global__ void ctrl_gf_blend_rmsnorm_kernel(
    const float* __restrict__ dest, const float* __restrict__ msg,
    const float* __restrict__ hidden, const half* __restrict__ ctrl_gf_t,
    const half* __restrict__ norm_weight, half* __restrict__ out,
    int M, int dest_s_stride, int norm_s_stride, float eps
) {
    constexpr int D = 2304;
    const int tok = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_h[64];
    __shared__ float s_red[8];

    if (tid < 64) s_h[tid] = hidden[(size_t(s) * M + tok) * 64 + tid];
    __syncthreads();

    float g_acc[9] = {0,0,0,0,0,0,0,0,0};
    float f_acc[9] = {0,0,0,0,0,0,0,0,0};
    const half* gf_s = ctrl_gf_t + size_t(s) * 64 * (2 * D);

    for (int r = 0; r < 64; ++r) {
        float hr = s_h[r];
        const half* row_g = gf_s + size_t(r) * (2 * D);
        const half* row_f = row_g + D;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            int i = tid + k * 256;
            g_acc[k] = fmaf(hr, __half2float(row_g[i]), g_acc[k]);
            f_acc[k] = fmaf(hr, __half2float(row_f[i]), f_acc[k]);
        }
    }

    const float* d_p = dest + (size_t(s) * dest_s_stride + tok) * D;
    const float* m_p = msg  + (size_t(s) * M + tok) * D;
    float reg_x[9]; float sq_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        float val = (1.0f - tanhf(f_acc[k])) * d_p[i] + tanhf(g_acc[k]) * m_p[i];
        reg_x[k] = val; sq_sum += val * val;
    }

    float inv_r = rsqrtf(block_reduce_sum<8>(sq_sum, s_red) / float(D) + eps);
    const half* nw_p = norm_weight + size_t(s) * norm_s_stride;
    half* o_p = out + (size_t(s) * M + tok) * D;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        o_p[i] = __float2half(reg_x[k] * inv_r * __half2float(nw_p[i]));
    }
}

// ============================================================================
// Fused RelBias Scaled L2-Clip (+ Global Log-Scaling)
// ============================================================================
__global__ void rel_l2_clip_scale_kernel(
    const half* __restrict__ r_raw, const float* __restrict__ rel_scale,
    half* __restrict__ out, int n_heads, int r_row_stride,
    int start_pos_arg, const int32_t* __restrict__ pos_ptr,
    bool is_global, float clip_thresh, float log_n_floor, float log_alpha
) {
    const int head = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x;
    float val = __half2float(r_raw[size_t(tok) * r_row_stride + head * 16 + lane])
              * rel_scale[head * 16 + lane];
    float sq = val * val;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off, 16);

    val *= fminf(1.0f, clip_thresh / (sqrtf(sq) + 1e-6f));
    if (is_global) {
        int pos = (pos_ptr ? pos_ptr[0] : start_pos_arg) + tok;
        float ratio = float(pos + 1) / log_n_floor;
        if (ratio > 1.0f) val *= (1.0f + log_alpha * logf(ratio));
    }
    out[(size_t(tok) * n_heads + head) * 16 + lane] = __float2half(val);
}

// rs = x @ w_rs^T (rounded to fp16 like F.linear), L2-clip/log-scale the 16-d rel query (fp16 like
// rel_l2_clip_scale), project to the 1024 rel logits, and emit the sink logit. Replaces ~5 launches/visit.
// grid (n_heads, M), 128 threads. w_rs rows: [n_heads*16 rel rows ; n_heads sink rows].
__global__ void rel_bias_sink_fused_kernel(
    const half* __restrict__ x, const half* __restrict__ w_rs, const float* __restrict__ rel_scale,
    const half* __restrict__ rel_proj, half* __restrict__ rel_out, float* __restrict__ sink_out,
    int n_heads, int K, int start_pos_arg, const int32_t* __restrict__ pos_ptr,
    bool is_global, float clip_thresh, float log_n_floor, float log_alpha
) {
    const int head = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_r[17];
    __shared__ float s_c[16];
    const half* xp = x + size_t(tok) * K;

    for (int j = warp; j < 17; j += 4) {
        const int row = (j < 16) ? (head * 16 + j) : (n_heads * 16 + head);
        const half* wp = w_rs + size_t(row) * K;
        float acc = 0.0f;
        for (int c = lane * 8; c < K; c += 256) {
            uint4 w8 = *reinterpret_cast<const uint4*>(wp + c);
            uint4 x8 = *reinterpret_cast<const uint4*>(xp + c);
            const half2* wh = reinterpret_cast<const half2*>(&w8);
            const half2* xh = reinterpret_cast<const half2*>(&x8);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 wf = __half22float2(wh[u]), xf = __half22float2(xh[u]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_r[j] = __half2float(__float2half(acc));
    }
    __syncthreads();

    if (tid < 16) {
        float val = s_r[tid] * rel_scale[head * 16 + tid];
        float sq = val * val;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFu, sq, off, 16);
        val *= fminf(1.0f, clip_thresh / (sqrtf(sq) + 1e-6f));
        if (is_global) {
            int pos = (pos_ptr ? pos_ptr[0] : start_pos_arg) + tok;
            float ratio = float(pos + 1) / log_n_floor;
            if (ratio > 1.0f) val *= (1.0f + log_alpha * logf(ratio));
        }
        s_c[tid] = __half2float(__float2half(val));
    }
    __syncthreads();

    if (tid == 0) sink_out[size_t(tok) * n_heads + head] = s_r[16];
    half* op = rel_out + (size_t(tok) * n_heads + head) * 1024;
    for (int d = tid; d < 1024; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc = fmaf(s_c[k], __half2float(rel_proj[k * 1024 + d]), acc);
        op[d] = __float2half(acc);
    }
}

// v16.1: vectorized blend + RMSNorm reading fp16 gain/forget produced by cuBLAS torch::bmm (M > 8 prefill)
__global__ void blend_rmsnorm_fp16gf_kernel(
    const float* __restrict__ dest, const float* __restrict__ msg,
    const half* __restrict__ gain_forget_f16, const half* __restrict__ norm_weight,
    half* __restrict__ out, int M, int dest_s_stride, int norm_s_stride, float eps
) {
    constexpr int D = 2304;
    const int tok = blockIdx.x, s = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float s_red[6];

    const float4* d4 = reinterpret_cast<const float4*>(dest + (size_t(s) * dest_s_stride + tok) * D);
    const float4* m4 = reinterpret_cast<const float4*>(msg  + (size_t(s) * M + tok) * D);
    const half* gf_base = gain_forget_f16 + (size_t(s) * M + tok) * (2 * D);
    const uint2* g2 = reinterpret_cast<const uint2*>(gf_base);
    const uint2* f2 = reinterpret_cast<const uint2*>(gf_base + D);

    float4 reg_x[3];
    float sq_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int vi = tid + k * 192;
        const float4 dv = d4[vi], mv = m4[vi];
        const uint2 gb = g2[vi], fb = f2[vi];
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gb.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gb.y));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&fb.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&fb.y));
        float4 x;
        x.x = (1.0f - tanhf(f0.x)) * dv.x + tanhf(g0.x) * mv.x;
        x.y = (1.0f - tanhf(f0.y)) * dv.y + tanhf(g0.y) * mv.y;
        x.z = (1.0f - tanhf(f1.x)) * dv.z + tanhf(g1.x) * mv.z;
        x.w = (1.0f - tanhf(f1.y)) * dv.w + tanhf(g1.y) * mv.w;
        reg_x[k] = x;
        sq_sum = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sq_sum))));
    }

    const float inv_r = rsqrtf(block_reduce_sum<6>(sq_sum, s_red) / float(D) + eps);
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_weight + size_t(s) * norm_s_stride);
    uint2* out2 = reinterpret_cast<uint2*>(out + (size_t(s) * M + tok) * D);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int vi = tid + k * 192;
        const uint2 nb = nw2[vi];
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nb.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nb.y));
        const float4 x = reg_x[k];
        const half2 h0 = __floats2half2_rn(x.x * inv_r * n0.x, x.y * inv_r * n0.y);
        const half2 h1 = __floats2half2_rn(x.z * inv_r * n1.x, x.w * inv_r * n1.y);
        out2[vi] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__global__ void blend_rmsnorm_kernel(
    const float* __restrict__ dest, const float* __restrict__ msg,
    const float* __restrict__ gain_forget, const half* __restrict__ norm_weight,
    half* __restrict__ out, int M, int dest_s_stride, int norm_s_stride, float eps
) {
    constexpr int D = 2304;
    const int tok = blockIdx.x, s = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    const float* d_ptr = dest + (size_t(s) * dest_s_stride + tok) * D;
    const float* m_ptr = msg  + (size_t(s) * M + tok) * D;
    const float* gf_p  = gain_forget + (size_t(s) * M + tok) * (2 * D);
    const half*  nw_p  = norm_weight + size_t(s) * norm_s_stride;
    float reg_x[9]; float sq_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        float val = (1.0f - tanhf(gf_p[D + i])) * d_ptr[i] + tanhf(gf_p[i]) * m_ptr[i];
        reg_x[k] = val; sq_sum += val * val;
    }
    float inv_r = rsqrtf(block_reduce_sum<8>(sq_sum, s_red) / float(D) + eps);
    half* o_ptr = out + (size_t(s) * M + tok) * D;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        o_ptr[i] = __float2half(reg_x[k] * inv_r * __half2float(nw_p[i]));
    }
}

// v16.5: 4-way ILP prefetch in static_short_conv4 (exact same arithmetic & __fadd_rn -> 100% bit-identical!)
__global__ void static_short_conv4_step_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    float* __restrict__ state, half* __restrict__ out_f16, float* __restrict__ out_f32,
    int M, int C, float inv_scale, int x_stride, half* __restrict__ hist, int hist_stride, bool accumulate
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;

    float w0 = __half2float(weight[ch * 4 + 0]), w1 = __half2float(weight[ch * 4 + 1]);
    float w2 = __half2float(weight[ch * 4 + 2]), w3 = __half2float(weight[ch * 4 + 3]);
    float h0 = state[ch * 3 + 0], h1 = state[ch * 3 + 1], h2 = state[ch * 3 + 2];

    int t = 0;
    for (; t + 3 < M; t += 4) {
        const half xh0 = x[size_t(t + 0) * x_stride + ch];
        const half xh1 = x[size_t(t + 1) * x_stride + ch];
        const half xh2 = x[size_t(t + 2) * x_stride + ch];
        const half xh3 = x[size_t(t + 3) * x_stride + ch];
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (out_f32 && accumulate) {
            o0 = out_f32[size_t(t + 0) * C + ch];
            o1 = out_f32[size_t(t + 1) * C + ch];
            o2 = out_f32[size_t(t + 2) * C + ch];
            o3 = out_f32[size_t(t + 3) * C + ch];
        }
        if (hist) {
            hist[size_t(t + 0) * hist_stride + ch] = xh0;
            hist[size_t(t + 1) * hist_stride + ch] = xh1;
            hist[size_t(t + 2) * hist_stride + ch] = xh2;
            hist[size_t(t + 3) * hist_stride + ch] = xh3;
        }
        const float c0 = __half2float(xh0), c1 = __half2float(xh1), c2 = __half2float(xh2), c3 = __half2float(xh3);
        const float y0 = (w0 * h0 + w1 * h1 + w2 * h2 + w3 * c0 + c0) * inv_scale;
        const float y1 = (w0 * h1 + w1 * h2 + w2 * c0 + w3 * c1 + c1) * inv_scale;
        const float y2 = (w0 * h2 + w1 * c0 + w2 * c1 + w3 * c2 + c2) * inv_scale;
        const float y3 = (w0 * c0 + w1 * c1 + w2 * c2 + w3 * c3 + c3) * inv_scale;
        if (out_f32) {
            out_f32[size_t(t + 0) * C + ch] = accumulate ? __fadd_rn(o0, y0) : y0;
            out_f32[size_t(t + 1) * C + ch] = accumulate ? __fadd_rn(o1, y1) : y1;
            out_f32[size_t(t + 2) * C + ch] = accumulate ? __fadd_rn(o2, y2) : y2;
            out_f32[size_t(t + 3) * C + ch] = accumulate ? __fadd_rn(o3, y3) : y3;
        } else {
            out_f16[size_t(t + 0) * C + ch] = __float2half(y0);
            out_f16[size_t(t + 1) * C + ch] = __float2half(y1);
            out_f16[size_t(t + 2) * C + ch] = __float2half(y2);
            out_f16[size_t(t + 3) * C + ch] = __float2half(y3);
        }
        h0 = c1; h1 = c2; h2 = c3;
    }
    for (; t < M; ++t) {
        const half xv = x[size_t(t) * x_stride + ch];
        float cur = __half2float(xv);
        if (hist) hist[size_t(t) * hist_stride + ch] = xv;
        float y = (w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur + cur) * inv_scale;
        if (out_f32) out_f32[size_t(t) * C + ch] = accumulate ? __fadd_rn(out_f32[size_t(t) * C + ch], y) : y;
        else         out_f16[size_t(t) * C + ch] = __float2half(y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    state[ch * 3 + 0] = h0; state[ch * 3 + 1] = h1; state[ch * 3 + 2] = h2;
}

__global__ void dynamic_short_conv4_step_kernel(
    const half* __restrict__ x, const half* __restrict__ static_w,
    const float* __restrict__ dyn_w, float* __restrict__ state,
    half* __restrict__ out, int M, int C
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int head = ch >> 7;

    float sw0 = __half2float(static_w[0 * C + ch]), sw1 = __half2float(static_w[1 * C + ch]);
    float sw2 = __half2float(static_w[2 * C + ch]), sw3 = __half2float(static_w[3 * C + ch]);
    float h0 = state[ch * 3 + 0], h1 = state[ch * 3 + 1], h2 = state[ch * 3 + 2];

    constexpr float kInv3 = 1.0f / 3.0f;
    for (int t = 0; t < M; ++t) {
        float cur = __half2float(x[t * C + ch]);
        const float* dw = dyn_w + (t * (C >> 7) + head) * 4;
        float y = ((sw0 + dw[0]) * cur + (sw1 + dw[1]) * h2 + (sw2 + dw[2]) * h1 + (sw3 + dw[3]) * h0 + cur) * kInv3;
        out[t * C + ch] = __float2half(y);
        h0 = h1; h1 = h2; h2 = cur;
    }
    state[ch * 3 + 0] = h0; state[ch * 3 + 1] = h1; state[ch * 3 + 2] = h2;
}

// ============================================================================
// C++ Launchers
// ============================================================================
torch::Tensor launch_attn_res_fp32(
    torch::Tensor block_sums, torch::Tensor queries,
    c10::optional<torch::Tensor> rms_weight, double eps
) {
    c10::cuda::CUDAGuard guard(block_sums.device());
    block_sums = block_sums.contiguous();
    int num_blocks = block_sums.size(0), M = block_sums.size(1), D = block_sums.size(2);
    TORCH_CHECK(num_blocks >= 1 && num_blocks <= 6 && D == 2304, "attn_res_fp32: needs 1..6 blocks of D=2304");
    auto q_2d = (queries.dim() == 1 ? queries.unsqueeze(0) : queries).contiguous();
    int Q = q_2d.size(0);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (rms_weight.has_value()) {
        auto rw = rms_weight->contiguous();
        int rms_stride = (rw.dim() == 2 && rw.size(0) == Q) ? D : 0;
        auto out_f16 = torch::empty({Q, M, D}, torch::TensorOptions().dtype(torch::kFloat16).device(block_sums.device()));
        attn_res_fp32_kernel<<<dim3(Q, M), 192, 0, stream>>>(
            block_sums.data_ptr<float>(), q_2d.data_ptr<float>(),
            reinterpret_cast<const half*>(rw.data_ptr<at::Half>()),
            nullptr, reinterpret_cast<half*>(out_f16.data_ptr<at::Half>()),
            M, num_blocks, rms_stride, float(eps));
        return out_f16;
    } else {
        auto out_f32 = torch::empty({Q, M, D}, torch::TensorOptions().dtype(torch::kFloat32).device(block_sums.device()));
        attn_res_fp32_kernel<<<dim3(Q, M), 192, 0, stream>>>(
            block_sums.data_ptr<float>(), q_2d.data_ptr<float>(),
            nullptr, out_f32.data_ptr<float>(), nullptr,
            M, num_blocks, 0, float(eps));
        return out_f32;
    }
}

torch::Tensor launch_fused_controller_blend(
    torch::Tensor dest, torch::Tensor msg,
    torch::Tensor ctrl_down, torch::Tensor ctrl_gf_t,
    torch::Tensor norm_weight, double eps
) {
    c10::cuda::CUDAGuard guard(msg.device());
    dest = dest.contiguous(); msg = msg.contiguous();
    ctrl_down = ctrl_down.contiguous(); ctrl_gf_t = ctrl_gf_t.contiguous();
    norm_weight = norm_weight.contiguous();

    int S = msg.size(0), M = msg.size(1), D = msg.size(2);
    int dest_s_stride = (dest.size(0) == S) ? M : 0;
    int norm_s_stride = (norm_weight.dim() == 2 && norm_weight.size(0) == S) ? D : 0;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto pair = torch::empty({S, M, 2 * D}, torch::TensorOptions().dtype(torch::kFloat16).device(msg.device()));
    pair_rmsnorm_fp16_kernel<<<dim3(M, S), 256, 0, stream>>>(
        dest.data_ptr<float>(), msg.data_ptr<float>(),
        reinterpret_cast<half*>(pair.data_ptr<at::Half>()), M, dest_s_stride, float(eps));

    auto out = torch::empty({S, M, D}, torch::TensorOptions().dtype(torch::kFloat16).device(msg.device()));
    if (M <= 8) {
        auto hidden = torch::empty({S, M, 64}, torch::TensorOptions().dtype(torch::kFloat32).device(msg.device()));
        auto tmp    = torch::empty({S, M, D},  torch::TensorOptions().dtype(torch::kFloat32).device(msg.device()));
        auto sq     = torch::empty({2304 / 128, S, M},     torch::TensorOptions().dtype(torch::kFloat32).device(msg.device()));
        const half* pp  = reinterpret_cast<const half*>(pair.data_ptr<at::Half>());
        const half* cdp = reinterpret_cast<const half*>(ctrl_down.data_ptr<at::Half>());
        const half* gfp = reinterpret_cast<const half*>(ctrl_gf_t.data_ptr<at::Half>());
        float* hp = hidden.data_ptr<float>();
        float* tp = tmp.data_ptr<float>();
        float* sp = sq.data_ptr<float>();
        const float* dp = dest.data_ptr<float>();
        const float* mp = msg.data_ptr<float>();

        #define LAUNCH_CTRL(MV) do { \
            ctrl_down_64_kernel<MV><<<dim3(64, S), 128, 0, stream>>>(pp, cdp, hp); \
            ctrl_gf_blend_part_kernel<MV><<<dim3(18, S), 128, 0, stream>>>(dp, mp, hp, gfp, tp, sp, dest_s_stride); \
        } while (0)
        switch (M) {
            case 1: LAUNCH_CTRL(1); break;
            case 2: LAUNCH_CTRL(2); break;
            case 3: LAUNCH_CTRL(3); break;
            case 4: LAUNCH_CTRL(4); break;
            case 5: LAUNCH_CTRL(5); break;
            case 6: LAUNCH_CTRL(6); break;
            case 7: LAUNCH_CTRL(7); break;
            default: LAUNCH_CTRL(8); break;
        }
        #undef LAUNCH_CTRL

        ctrl_rmsnorm_finalize_kernel<<<dim3(M, S), 256, 0, stream>>>(
            tp, sp, reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()), M, norm_s_stride, float(eps));
    } else {
        auto hidden_f16 = torch::bmm(pair, ctrl_down.transpose(1, 2));
        auto gf_f16     = torch::bmm(hidden_f16, ctrl_gf_t).contiguous();
        blend_rmsnorm_fp16gf_kernel<<<dim3(M, S), 192, 0, stream>>>(
            dest.data_ptr<float>(), msg.data_ptr<float>(),
            reinterpret_cast<const half*>(gf_f16.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            M, dest_s_stride, norm_s_stride, float(eps));
    }
    return out;
}

torch::Tensor launch_rel_l2_clip_scale(
    torch::Tensor r_raw, torch::Tensor rel_scale,
    int64_t start_pos, c10::optional<torch::Tensor> pos_buf,
    bool is_global, double clip_thresh, double log_n_floor, double log_alpha
) {
    c10::cuda::CUDAGuard guard(r_raw.device());
    int M = r_raw.size(0), n_heads = rel_scale.size(0);
    int r_stride = r_raw.stride(0);
    auto out = torch::empty({M, n_heads, 16}, r_raw.options());
    const int32_t* pos_ptr = pos_buf.has_value() ? pos_buf->data_ptr<int32_t>() : nullptr;
    rel_l2_clip_scale_kernel<<<dim3(n_heads, M), 16, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(r_raw.data_ptr<at::Half>()),
        rel_scale.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        n_heads, r_stride, int(start_pos), pos_ptr,
        is_global, float(clip_thresh), float(log_n_floor), float(log_alpha));
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> launch_rel_bias_sink_fused(
    torch::Tensor x, torch::Tensor w_rs, torch::Tensor rel_scale, torch::Tensor rel_proj,
    int64_t start_pos, c10::optional<torch::Tensor> pos_buf,
    bool is_global, double clip_thresh, double log_n_floor, double log_alpha
) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), K = x.size(1), n_heads = rel_scale.size(0);
    TORCH_CHECK(x.is_contiguous() && w_rs.is_contiguous() && rel_proj.is_contiguous() && rel_scale.is_contiguous(),
                "rel_bias_sink_fused: inputs must be contiguous");
    TORCH_CHECK(K % 8 == 0 && w_rs.size(0) == n_heads * 17 && w_rs.size(1) == K, "rel_bias_sink_fused: bad w_rs");
    TORCH_CHECK(rel_proj.size(0) == 16 && rel_proj.size(1) == 1024 && rel_scale.size(1) == 16, "rel_bias_sink_fused: bad rel shapes");
    auto rel_out = torch::empty({M, n_heads, 1024}, x.options());
    auto sink = torch::empty({M, n_heads}, x.options().dtype(torch::kFloat32));
    const int32_t* pos_ptr = pos_buf.has_value() ? pos_buf->data_ptr<int32_t>() : nullptr;
    rel_bias_sink_fused_kernel<<<dim3(n_heads, M), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w_rs.data_ptr<at::Half>()), rel_scale.data_ptr<float>(),
        reinterpret_cast<const half*>(rel_proj.data_ptr<at::Half>()),
        reinterpret_cast<half*>(rel_out.data_ptr<at::Half>()), sink.data_ptr<float>(),
        n_heads, K, int(start_pos), pos_ptr, is_global, float(clip_thresh), float(log_n_floor), float(log_alpha));
    return {rel_out, sink};
}

torch::Tensor launch_blend_rmsnorm(
    torch::Tensor dest, torch::Tensor msg, torch::Tensor gain_forget,
    torch::Tensor norm_weight, double eps
) {
    c10::cuda::CUDAGuard guard(msg.device());
    dest = dest.contiguous(); msg = msg.contiguous();
    gain_forget = gain_forget.contiguous(); norm_weight = norm_weight.contiguous();
    int S = msg.size(0), M = msg.size(1), D = msg.size(2);
    int dest_s_stride = (dest.size(0) == S) ? M : 0;
    int norm_s_stride = (norm_weight.dim() == 2 && norm_weight.size(0) == S) ? D : 0;
    auto out = torch::empty({S, M, D}, torch::TensorOptions().dtype(torch::kFloat16).device(msg.device()));
    blend_rmsnorm_kernel<<<dim3(M, S), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        dest.data_ptr<float>(), msg.data_ptr<float>(), gain_forget.data_ptr<float>(),
        reinterpret_cast<const half*>(norm_weight.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), M, dest_s_stride, norm_s_stride, float(eps));
    return out;
}

void preload_static_short_conv4() {
    static bool loaded[8] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 8 && !loaded[dev]) {
        cudaFuncAttributes attr;
        cudaFuncGetAttributes(&attr, static_short_conv4_step_kernel);
        loaded[dev] = true;
    }
}

torch::Tensor launch_static_short_conv4(
    torch::Tensor x, torch::Tensor weight, torch::Tensor state, bool out_fp32,
    c10::optional<torch::Tensor> out, bool accumulate, c10::optional<torch::Tensor> hist
) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), C = x.size(1);
    TORCH_CHECK(x.stride(1) == 1, "static_short_conv4: x rows must be unit-stride");
    TORCH_CHECK(!accumulate || (out_fp32 && out.has_value()), "accumulate requires out_fp32 and out");
    constexpr float kInvSqrt5 = 0.44721359549995793f;
    int blocks = (C + 31) / 32;
    auto stream = at::cuda::getCurrentCUDAStream();
    half* hist_ptr = nullptr;
    int hist_stride = 0;
    if (hist.has_value()) {
        TORCH_CHECK(hist->scalar_type() == torch::kFloat16 && hist->stride(1) == 1 && hist->size(0) >= M && hist->size(1) == C,
                    "static_short_conv4: bad hist");
        hist_ptr = reinterpret_cast<half*>(hist->data_ptr<at::Half>());
        hist_stride = int(hist->stride(0));
    }
    torch::Tensor y;
    if (out.has_value()) {
        y = *out;
        TORCH_CHECK(y.is_contiguous() && y.size(0) == M && y.size(1) == C, "static_short_conv4: bad out");
        TORCH_CHECK(y.scalar_type() == (out_fp32 ? torch::kFloat32 : torch::kFloat16), "static_short_conv4: out dtype");
    } else {
        y = torch::empty({M, C}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kFloat16));
    }
    static_short_conv4_step_kernel<<<blocks, 32, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
        state.data_ptr<float>(),
        out_fp32 ? nullptr : reinterpret_cast<half*>(y.data_ptr<at::Half>()),
        out_fp32 ? y.data_ptr<float>() : nullptr,
        M, C, kInvSqrt5, int(x.stride(0)), hist_ptr, hist_stride, accumulate);
    return y;
}

torch::Tensor launch_dynamic_short_conv4(
    torch::Tensor x, torch::Tensor static_w, torch::Tensor dyn_w, torch::Tensor state
) {
    c10::cuda::CUDAGuard guard(x.device());
    int M = x.size(0), C = x.size(1);
    auto out = torch::empty_like(x);
    dynamic_short_conv4_step_kernel<<<(C + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(static_w.data_ptr<at::Half>()),
        dyn_w.data_ptr<float>(), state.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), M, C);
    return out;
}

// Row-local fp32 reductions in a fixed order, so a row's result never depends on the batch size
// (torch mean / cuBLAS pick kernels by shape, which broke DSpark == M=1).
__global__ void row_inv_rms_kernel(const float* __restrict__ x, float* __restrict__ out, int K, float eps) {
    __shared__ float s_red[8];
    const float* xr = x + size_t(blockIdx.x) * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) acc = fmaf(xr[i], xr[i], acc);
    const float ss = block_reduce_sum<8>(acc, s_red);
    if (threadIdx.x == 0) out[blockIdx.x] = rsqrtf(ss / float(K) + eps);
}

__global__ void rows_linear_f32_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int N, int K) {
    __shared__ float s_red[8];
    const float* xr = x + size_t(blockIdx.y) * K;
    const float* wr = w + size_t(blockIdx.x) * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) acc = fmaf(xr[i], wr[i], acc);
    const float t = block_reduce_sum<8>(acc, s_red);
    if (threadIdx.x == 0) out[size_t(blockIdx.y) * N + blockIdx.x] = t;
}

torch::Tensor launch_row_inv_rms(torch::Tensor x, double eps) {  // x [..., K] fp32 -> [..., 1]
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "row_inv_rms: fp32 input");
    auto xc = x.contiguous();
    const int K = int(xc.size(-1)), rows = int(xc.numel() / K);
    auto sizes = xc.sizes().vec(); sizes.back() = 1;
    auto out = torch::empty(sizes, xc.options());
    row_inv_rms_kernel<<<rows, 256, 0, at::cuda::getCurrentCUDAStream()>>>(xc.data_ptr<float>(), out.data_ptr<float>(), K, float(eps));
    return out;
}

torch::Tensor launch_rows_linear_f32(torch::Tensor x, torch::Tensor w) {  // x [M, K] fp32, w [N, K] fp32 -> [M, N]
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && w.scalar_type() == torch::kFloat32, "rows_linear_f32: fp32 inputs");
    auto xc = x.contiguous(); auto wc = w.contiguous();
    const int M = int(xc.size(0)), K = int(xc.size(1)), N = int(wc.size(0));
    TORCH_CHECK(wc.size(1) == K, "rows_linear_f32: K mismatch");
    auto out = torch::empty({M, N}, xc.options());
    rows_linear_f32_kernel<<<dim3(N, M), 256, 0, at::cuda::getCurrentCUDAStream()>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), out.data_ptr<float>(), N, K);
    return out;
}

} // namespace loopt4
