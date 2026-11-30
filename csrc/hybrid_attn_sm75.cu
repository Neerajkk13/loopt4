#include "common_sm75.cuh"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <mma.h>

namespace loopt4 {

#define SET_SMEM_MAX(KERNEL_FN) do { \
    static bool _co[8] = {}; \
    int _dev = 0; cudaGetDevice(&_dev); \
    if (_dev >= 0 && _dev < 8 && !_co[_dev]) { \
        cudaFuncSetAttribute(KERNEL_FN, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        _co[_dev] = true; \
    } \
} while (0)

__device__ __forceinline__ float block_max_128(float v, float* smem4) {
    __syncthreads();
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) smem4[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(smem4[0], smem4[1]), fmaxf(smem4[2], smem4[3]));
}

__global__ void qkv_norm_cache_write_kernel(
    half* __restrict__ q, const half* __restrict__ q_scale,
    const half* __restrict__ k, const half* __restrict__ v,
    half* __restrict__ k_cache, half* __restrict__ v_cache,
    int start_pos_arg, const int32_t* __restrict__ pos_ptr,
    int M, int n_q, int n_kv, int max_slots, bool is_swa,
    float qk_clip_thresh, float rms_eps, float log_n_floor, float log_alpha, int q_stride,
    int8_t* __restrict__ kq_cache, int8_t* __restrict__ vq_cache
) {
    const int start_pos = pos_ptr ? pos_ptr[0] : start_pos_arg;
    const int tok = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_red[4];
    __shared__ float s_mx[4];

    if (blk < n_q) {
        half* q_ptr = q + size_t(tok) * q_stride + blk * 128;
        float val = __half2float(q_ptr[tid]) * (q_scale ? __half2float(q_scale[blk * 128 + tid]) : 1.0f);
        float sq = block_reduce_sum<4>(val * val, s_red);
        val *= fminf(1.0f, qk_clip_thresh / (sqrtf(sq) + 1e-6f));
        if (!is_swa) {
            float ratio = float(start_pos + tok + 1) / log_n_floor;
            if (ratio > 1.0f) val *= (1.0f + log_alpha * logf(ratio));
        }
        q_ptr[tid] = __float2half(val);
    } else {
        const int kv_h = blk - n_q;
        const int pos  = start_pos + tok;
        const int slot = is_swa ? (pos & (max_slots - 1)) : pos;

        const half* k_in = k + (tok * n_kv + kv_h) * 128;
        const half* v_in = v + (tok * n_kv + kv_h) * 128;

        float kv = __half2float(k_in[tid]);
        float k_sq = block_reduce_sum<4>(kv * kv, s_red);
        const float kn = kv * fminf(1.0f, qk_clip_thresh / (sqrtf(k_sq) + 1e-6f));

        float vv = __half2float(v_in[tid]);
        float v_sq = block_reduce_sum<4>(vv * vv, s_red);
        const float vn = vv * rsqrtf(v_sq / 128.0f + rms_eps);
        if (kq_cache) {
            int8_t* krow = kq_cache + size_t(slot) * (n_kv * 132);
            int8_t* vrow = vq_cache + size_t(slot) * (n_kv * 132);
            const float ka = block_max_128(fabsf(kn), s_mx), va = block_max_128(fabsf(vn), s_mx);
            krow[kv_h * 128 + tid] = int8_t(ka > 0.0f ? __float2int_rn(kn * (127.0f / ka)) : 0);
            vrow[kv_h * 128 + tid] = int8_t(va > 0.0f ? __float2int_rn(vn * (127.0f / va)) : 0);
            if (tid == 0) {
                reinterpret_cast<float*>(krow + n_kv * 128)[kv_h] = ka / 127.0f;
                reinterpret_cast<float*>(vrow + n_kv * 128)[kv_h] = va / 127.0f;
            }
        } else {
            k_cache[(size_t(slot) * n_kv + kv_h) * 128 + tid] = __float2half(kn);
            v_cache[(size_t(slot) * n_kv + kv_h) * 128 + tid] = __float2half(vn);
        }
    }
}

__global__ void hybrid_gqa_attn_sm75_kernel(
    const half* __restrict__ q, const half* __restrict__ gate,
    const half* __restrict__ k_cache, const half* __restrict__ v_cache,
    const half* __restrict__ rel_logits, const float* __restrict__ attn_sink,
    half* __restrict__ out, int start_pos_arg, const int32_t* __restrict__ pos_ptr,
    int M, int n_q, int n_kv, int group_size, int max_slots, bool is_swa, int window_size,
    int q_stride, int g_stride
) {
    const int start_pos = pos_ptr ? pos_ptr[0] : start_pos_arg;
    const int q_head = blockIdx.x, tok = blockIdx.y;
    if (tok >= M) return;

    const int kv_head = q_head / group_size, tid = threadIdx.x;
    __shared__ float s_red[4];

    const int cur_pos  = start_pos + tok;
    const int kv_begin = is_swa ? max(0, cur_pos - window_size + 1) : 0;
    const int kv_end   = cur_pos + 1;

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float q_val = __half2float(q[size_t(tok) * q_stride + q_head * 128 + tid]) * kInvSqrt128;

    float m_i = attn_sink[tok * n_q + q_head];
    float l_i = 1.0f, o_acc = 0.0f;
    const half* rel_ptr = rel_logits ? (rel_logits + (size_t(tok) * n_q + q_head) * 1024) : nullptr;

    for (int p = kv_begin; p < kv_end; ++p) {
        const int slot = is_swa ? (p & (max_slots - 1)) : p;
        const size_t kv_off = (size_t(slot) * n_kv + kv_head) * 128 + tid;
        float dot = block_reduce_sum<4>(q_val * __half2float(k_cache[kv_off]), s_red);

        int dist = cur_pos - p;
        if (rel_ptr && dist < 1024) dot += __half2float(rel_ptr[dist]);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        o_acc = o_acc * alpha + beta * __half2float(v_cache[kv_off]);
        l_i   = l_i * alpha + beta;
        m_i   = m_new;
    }

    float o_norm = o_acc / fmaxf(l_i, 1e-12f);
    if (gate) o_norm *= sigmoid_f32(__half2float(gate[size_t(tok) * g_stride + q_head * 128 + tid]));
    out[(tok * n_q + q_head) * 128 + tid] = __float2half(o_norm);
}

// ---------------------------------------------------------------------------------------------------------------
// v2 decode/verify attention (M <= 8)
// ---------------------------------------------------------------------------------------------------------------
constexpr int V2_TILE = 256, V2_MAX_M = 8, V2_ROWS = 3 * V2_MAX_M;
constexpr int V2_LAUNCH_ROWS = 512;
constexpr int V2_LDQ = 136;
constexpr int V2_LDS = 264;
constexpr int V2_LDO = 132;

__device__ __forceinline__ float warp_max_xor(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_xor(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

template <int NMT>
__global__ void __launch_bounds__(256) attn_v2_partial_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ v_cache,
    const half* __restrict__ rel_logits, float* __restrict__ part_o, float* __restrict__ part_ml,
    int start_pos_arg, const int32_t* __restrict__ pos_ptr, int M, int n_q, int n_kv, int max_slots,
    bool is_swa, int window_size, int n_sub, int q_stride, int row_step
) {
    using namespace nvcuda;
    const int rs = blockIdx.z;
    const int start_pos = (pos_ptr ? pos_ptr[0] : start_pos_arg) + rs * V2_MAX_M * row_step;
    M = min(V2_MAX_M, M - rs * V2_MAX_M);
    q += size_t(rs) * V2_MAX_M * q_stride;
    if (rel_logits) rel_logits += size_t(rs) * V2_MAX_M * n_q * 1024;
    part_o  += size_t(rs) * gridDim.x * gridDim.y * V2_ROWS * 128;
    part_ml += size_t(rs) * gridDim.x * gridDim.y * V2_ROWS * 2;
    const int G  = V2_TILE * n_sub;
    const int lo = is_swa ? max(0, start_pos - window_size + 1) : 0;
    const int hi = start_pos + (M - 1) * row_step;
    const int x = blockIdx.x, kvh = blockIdx.y, g = lo / G + x;
    const int g_lo = max(lo, g * G), g_hi = min(hi, g * G + G - 1);
    if (g_lo > g_hi) return;

    __shared__ __align__(32) half  sQ[32 * V2_LDQ];
    __shared__ __align__(32) float sS[32 * V2_LDS];
    __shared__ float s_m[32], s_l[32], s_a[32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, R = 3 * M;
    const int ldkv = n_kv * 128;

    for (int i = tid; i < 32 * 16; i += 256) {
        const int r = i >> 4, c = (i & 15) * 8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (r < R) val = *reinterpret_cast<const uint4*>(q + size_t(r / 3) * q_stride + (kvh * 3 + r % 3) * 128 + c);
        *reinterpret_cast<uint4*>(sQ + r * V2_LDQ + c) = val;
    }
    if (tid < 32) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }
    float o_run[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_run[i] = 0.0f;
    __syncthreads();

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int t = g_lo / V2_TILE; t <= g_hi / V2_TILE; ++t) {
        const int k0 = t * V2_TILE;
        const int slot0 = is_swa ? (k0 & (max_slots - 1)) : k0;

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NMT][2];
            #pragma unroll
            for (int mt = 0; mt < NMT; ++mt) { wmma::fill_fragment(acc[mt][0], 0.0f); wmma::fill_fragment(acc[mt][1], 0.0f); }
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[NMT];
                #pragma unroll
                for (int mt = 0; mt < NMT; ++mt) wmma::load_matrix_sync(a[mt], sQ + mt * 16 * V2_LDQ + kk * 16, V2_LDQ);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
                    wmma::load_matrix_sync(b, k_cache + (size_t(slot0 + warp * 32 + nt * 16) * n_kv + kvh) * 128 + kk * 16, ldkv);
                    #pragma unroll
                    for (int mt = 0; mt < NMT; ++mt) wmma::mma_sync(acc[mt][nt], a[mt], b, acc[mt][nt]);
                }
            }
            #pragma unroll
            for (int mt = 0; mt < NMT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    wmma::store_matrix_sync(sS + mt * 16 * V2_LDS + warp * 32 + nt * 16, acc[mt][nt], V2_LDS, wmma::mem_row_major);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp * 4 + i;
            if (r >= NMT * 16) break;
            const int m = r / 3, p = start_pos + m * row_step;
            const bool rv = r < R;
            const half* relp = (rel_logits && rv) ? rel_logits + (size_t(m) * n_q + kvh * 3 + r % 3) * 1024 : nullptr;
            float s[8], mx = -INFINITY;
            #pragma unroll
            for (int j8 = 0; j8 < 8; ++j8) {
                const int j = lane + 32 * j8, kp = k0 + j, dist = p - kp;
                const bool ok = rv && dist >= 0 && (!is_swa || dist < window_size);
                float v = sS[r * V2_LDS + j] * kInvSqrt128;
                if (ok && relp && dist < 1024) v += __half2float(relp[dist]);
                s[j8] = ok ? v : -INFINITY;
                mx = fmaxf(mx, s[j8]);
            }
            mx = warp_max_xor(mx);
            const float m_old = s_m[r];
            half* P = reinterpret_cast<half*>(sS + r * V2_LDS);
            __syncwarp();
            if (mx == -INFINITY) {
                #pragma unroll
                for (int j8 = 0; j8 < 8; ++j8) P[lane + 32 * j8] = __float2half(0.0f);
                if (lane == 0) s_a[r] = -1.0f;
            } else {
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_new == m_old) ? 1.0f : __expf(m_old - m_new);
                float sum = 0.0f;
                #pragma unroll
                for (int j8 = 0; j8 < 8; ++j8) {
                    const half ph = __float2half(__expf(s[j8] - m_new));
                    P[lane + 32 * j8] = ph;
                    sum += __half2float(ph);
                }
                sum = warp_sum_xor(sum);
                if (lane == 0) { s_m[r] = m_new; s_l[r] = s_l[r] * alpha + sum; s_a[r] = alpha; }
            }
        }
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NMT];
            #pragma unroll
            for (int mt = 0; mt < NMT; ++mt) wmma::fill_fragment(acc[mt], 0.0f);
            const half* sP = reinterpret_cast<const half*>(sS);
            #pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
                wmma::load_matrix_sync(b, v_cache + (size_t(slot0 + kk * 16) * n_kv + kvh) * 128 + warp * 16, ldkv);
                #pragma unroll
                for (int mt = 0; mt < NMT; ++mt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
                    wmma::load_matrix_sync(a, sP + mt * 16 * (2 * V2_LDS) + kk * 16, 2 * V2_LDS);
                    wmma::mma_sync(acc[mt], a, b, acc[mt]);
                }
            }
            __syncthreads();
            #pragma unroll
            for (int mt = 0; mt < NMT; ++mt)
                wmma::store_matrix_sync(sS + mt * 16 * V2_LDO + warp * 16, acc[mt], V2_LDO, wmma::mem_row_major);
        }
        __syncthreads();

        {
            const int r = tid >> 3, d0 = (tid & 7) * 16;
            if (r < NMT * 16) {
                const float a = s_a[r];
                if (a >= 0.0f) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) o_run[i] = o_run[i] * a + sS[r * V2_LDO + d0 + i];
                }
            }
        }
        __syncthreads();
    }

    const int r = tid >> 3, d0 = (tid & 7) * 16;
    if (r < R) {
        const size_t idx = size_t(x * n_kv + kvh) * V2_ROWS + r;
        #pragma unroll
        for (int i = 0; i < 16; ++i) part_o[idx * 128 + d0 + i] = o_run[i];
        if ((tid & 7) == 0) { part_ml[idx * 2] = s_m[r]; part_ml[idx * 2 + 1] = s_l[r]; }
    }
}

// ============================================================================================
// v3: global layers with INT8 KV cache + v16.2b interleaved-HMMA / bulk-exp2f kernels
// ============================================================================================
constexpr int V3_G = 1024, V3_SLICE = 512;
constexpr int V3P_KP = 80, V3P_VP = 132;
constexpr float kInvSqrt128     = 0.08838834764831845f;
constexpr float kLog2E          = 1.4426950408889634f;
constexpr float kLn2            = 0.6931471805599453f;
constexpr float kInvSqrt128Log2E = kInvSqrt128 * kLog2E;

__device__ __forceinline__ void mma_16808(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ uint32_t s8pair_h2(uint32_t wx, uint32_t sel) {
    uint32_t r = __byte_perm(wx, 0x64646464u, sel);
    half2 h = __hsub2(*reinterpret_cast<half2*>(&r), __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t s8pair_h2_scaled(uint32_t wx, uint32_t sel, half2 sc2) {
    uint32_t r = __byte_perm(wx, 0x64646464u, sel);
    half2 h = __hmul2(__hsub2(*reinterpret_cast<half2*>(&r), __float2half2_rn(1152.0f)), sc2);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float v3_mix(float x0, float a, float x1, float b) { return __fmaf_rn(x0, a, __fmul_rn(x1, b)); }
__device__ __forceinline__ void v3_merge_ab(float& mm, float& ll, float m1, float l1, float& a, float& b) {
    a = 1.0f; b = 0.0f;
    if (l1 != 0.0f) {
        if (ll == 0.0f) { a = 0.0f; b = 1.0f; mm = m1; ll = l1; }
        else { const float mn = fmaxf(mm, m1); a = __expf(mm - mn); b = __expf(m1 - mn); ll = v3_mix(ll, a, l1, b); mm = mn; }
    }
}

// Interleaved i-outer / nt-inner QK^T helper (hides 25-cycle LDS.128 & 16-cycle HMMA RAW latency; bitwise identical!)
__device__ __forceinline__ void qkt_smem_interleaved(
    const uint32_t* __restrict__ sK, const uint32_t (&qa)[16][2], int gq, int t, float (&sc)[4][4]
) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
    const uint32_t* kp0 = sK + (0 * 8 + gq) * V3P_KP + t * 20;
    const uint32_t* kp1 = sK + (1 * 8 + gq) * V3P_KP + t * 20;
    const uint32_t* kp2 = sK + (2 * 8 + gq) * V3P_KP + t * 20;
    const uint32_t* kp3 = sK + (3 * 8 + gq) * V3P_KP + t * 20;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w0 = reinterpret_cast<const uint4*>(kp0)[i];
        const uint4 w1 = reinterpret_cast<const uint4*>(kp1)[i];
        const uint4 w2 = reinterpret_cast<const uint4*>(kp2)[i];
        const uint4 w3 = reinterpret_cast<const uint4*>(kp3)[i];
        mma_16808(sc[0], qa[4 * i + 0][0], qa[4 * i + 0][1], w0.x);
        mma_16808(sc[1], qa[4 * i + 0][0], qa[4 * i + 0][1], w1.x);
        mma_16808(sc[2], qa[4 * i + 0][0], qa[4 * i + 0][1], w2.x);
        mma_16808(sc[3], qa[4 * i + 0][0], qa[4 * i + 0][1], w3.x);

        mma_16808(sc[0], qa[4 * i + 1][0], qa[4 * i + 1][1], w0.y);
        mma_16808(sc[1], qa[4 * i + 1][0], qa[4 * i + 1][1], w1.y);
        mma_16808(sc[2], qa[4 * i + 1][0], qa[4 * i + 1][1], w2.y);
        mma_16808(sc[3], qa[4 * i + 1][0], qa[4 * i + 1][1], w3.y);

        mma_16808(sc[0], qa[4 * i + 2][0], qa[4 * i + 2][1], w0.z);
        mma_16808(sc[1], qa[4 * i + 2][0], qa[4 * i + 2][1], w1.z);
        mma_16808(sc[2], qa[4 * i + 2][0], qa[4 * i + 2][1], w2.z);
        mma_16808(sc[3], qa[4 * i + 2][0], qa[4 * i + 2][1], w3.z);

        mma_16808(sc[0], qa[4 * i + 3][0], qa[4 * i + 3][1], w0.w);
        mma_16808(sc[1], qa[4 * i + 3][0], qa[4 * i + 3][1], w1.w);
        mma_16808(sc[2], qa[4 * i + 3][0], qa[4 * i + 3][1], w2.w);
        mma_16808(sc[3], qa[4 * i + 3][0], qa[4 * i + 3][1], w3.w);
    }
}

// Software-prefetched PV helper (hides LDS.128 latency across 16 independent output accumulators; bitwise identical!)
__device__ __forceinline__ void pv_smem_prefetched(
    const uint32_t* __restrict__ sV, const uint32_t (&pa)[4][2], int gq, int t, float (&o)[16][4]
) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const uint4* vp = reinterpret_cast<const uint4*>(sV + (nt * 4 + t) * V3P_VP + gq * 16);
        uint4 w_cur = vp[0];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 w_nxt = (i < 3) ? vp[i + 1] : w_cur;
            mma_16808(o[4 * i + 0], pa[nt][0], pa[nt][1], w_cur.x);
            mma_16808(o[4 * i + 1], pa[nt][0], pa[nt][1], w_cur.y);
            mma_16808(o[4 * i + 2], pa[nt][0], pa[nt][1], w_cur.z);
            mma_16808(o[4 * i + 3], pa[nt][0], pa[nt][1], w_cur.w);
            w_cur = w_nxt;
        }
    }
}

// M <= 5 decode/verify (bitwise identical to v15!)
template <int NMT>
__global__ void __launch_bounds__(128) attn_v3_partial_kernel(
    const half* __restrict__ q, const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
    const half* __restrict__ rel_logits, float* __restrict__ part_o, float* __restrict__ part_ml,
    int start_pos_arg, const int32_t* __restrict__ pos_ptr, int M, int n_q, int n_kv, int q_stride, int row_step
) {
    const int x = blockIdx.y, kvh = blockIdx.x % n_kv, rs = blockIdx.x / n_kv;
    const int start_pos = (pos_ptr ? pos_ptr[0] : start_pos_arg) + rs * V2_MAX_M * row_step;
    M = min(V2_MAX_M, M - rs * V2_MAX_M);
    q += size_t(rs) * V2_MAX_M * q_stride;
    if (rel_logits) rel_logits += size_t(rs) * V2_MAX_M * n_q * 1024;
    part_o  += size_t(rs) * gridDim.y * n_kv * V2_ROWS * 128;
    part_ml += size_t(rs) * gridDim.y * n_kv * V2_ROWS * 2;
    const int hi = start_pos + (M - 1) * row_step;
    if (x * V3_G > hi) return;
    const int R = 3 * M, RB = n_kv * 132;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int mt = warp >> 1, sl = warp & 1;

    __shared__ __align__(16) union {
        half  sQ[NMT * 16 * V2_LDQ];
        float sO[NMT][16][128];
    } smem;
    __shared__ float sML[NMT][16][2];
    for (int i = tid; i < NMT * 16 * 16; i += blockDim.x) {
        const int r = i >> 4, c = (i & 15) * 8;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (r < R) val = *reinterpret_cast<const uint4*>(q + size_t(r / 3) * q_stride + (kvh * 3 + r % 3) * 128 + c);
        *reinterpret_cast<uint4*>(smem.sQ + r * V2_LDQ + c) = val;
    }
    __syncthreads();

    const int r0 = mt * 16 + gq, r1 = r0 + 8;
    uint32_t qa[16][2];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        qa[s][0] = *reinterpret_cast<const uint32_t*>(smem.sQ + r0 * V2_LDQ + t * 32 + 2 * s);
        qa[s][1] = *reinterpret_cast<const uint32_t*>(smem.sQ + r1 * V2_LDQ + t * 32 + 2 * s);
    }
    __syncthreads();

    int pr[2]; bool rv[2]; const half* relp[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = e ? r1 : r0, m = rr / 3;
        rv[e] = rr < R;
        pr[e] = start_pos + m * row_step;
        relp[e] = (rel_logits && rv[e]) ? rel_logits + (size_t(m) * n_q + kvh * 3 + rr % 3) * 1024 : nullptr;
    }
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.0f, 0.0f};
    float o[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    const int base = x * V3_G + sl * V3_SLICE;
    #pragma unroll 1
    for (int k0 = base; k0 < base + V3_SLICE && k0 <= hi; k0 += 32) {
        float sc[4][4];
        {
            uint4 kw[4][2];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int8_t* kp = kc + size_t(k0 + nt * 8 + gq) * RB + kvh * 128 + t * 32;
                kw[nt][0] = *reinterpret_cast<const uint4*>(kp);
                kw[nt][1] = *reinterpret_cast<const uint4*>(kp + 16);
                sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            }
            // Interleaved s-outer / nt-inner QK^T (breaks 16-cycle HMMA RAW chain; bitwise identical!)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t x0 = (i < 4 ? (i == 0 ? kw[0][0].x : i == 1 ? kw[0][0].y : i == 2 ? kw[0][0].z : kw[0][0].w)
                                           : (i == 4 ? kw[0][1].x : i == 5 ? kw[0][1].y : i == 6 ? kw[0][1].z : kw[0][1].w)) ^ 0x80808080u;
                const uint32_t x1 = (i < 4 ? (i == 0 ? kw[1][0].x : i == 1 ? kw[1][0].y : i == 2 ? kw[1][0].z : kw[1][0].w)
                                           : (i == 4 ? kw[1][1].x : i == 5 ? kw[1][1].y : i == 6 ? kw[1][1].z : kw[1][1].w)) ^ 0x80808080u;
                const uint32_t x2 = (i < 4 ? (i == 0 ? kw[2][0].x : i == 1 ? kw[2][0].y : i == 2 ? kw[2][0].z : kw[2][0].w)
                                           : (i == 4 ? kw[2][1].x : i == 5 ? kw[2][1].y : i == 6 ? kw[2][1].z : kw[2][1].w)) ^ 0x80808080u;
                const uint32_t x3 = (i < 4 ? (i == 0 ? kw[3][0].x : i == 1 ? kw[3][0].y : i == 2 ? kw[3][0].z : kw[3][0].w)
                                           : (i == 4 ? kw[3][1].x : i == 5 ? kw[3][1].y : i == 6 ? kw[3][1].z : kw[3][1].w)) ^ 0x80808080u;
                mma_16808(sc[0], qa[2 * i + 0][0], qa[2 * i + 0][1], s8pair_h2(x0, 0x4140u));
                mma_16808(sc[1], qa[2 * i + 0][0], qa[2 * i + 0][1], s8pair_h2(x1, 0x4140u));
                mma_16808(sc[2], qa[2 * i + 0][0], qa[2 * i + 0][1], s8pair_h2(x2, 0x4140u));
                mma_16808(sc[3], qa[2 * i + 0][0], qa[2 * i + 0][1], s8pair_h2(x3, 0x4140u));
                mma_16808(sc[0], qa[2 * i + 1][0], qa[2 * i + 1][1], s8pair_h2(x0, 0x4342u));
                mma_16808(sc[1], qa[2 * i + 1][0], qa[2 * i + 1][1], s8pair_h2(x1, 0x4342u));
                mma_16808(sc[2], qa[2 * i + 1][0], qa[2 * i + 1][1], s8pair_h2(x2, 0x4342u));
                mma_16808(sc[3], qa[2 * i + 1][0], qa[2 * i + 1][1], s8pair_h2(x3, 0x4342u));
            }
        }
        uint4 vw[4][2];
        float ks[4][2], vs[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int8_t* vp = vc + size_t(k0 + nt * 8 + t * 2) * RB + kvh * 128 + gq * 16;
            vw[nt][0] = *reinterpret_cast<const uint4*>(vp);
            vw[nt][1] = *reinterpret_cast<const uint4*>(vp + RB);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const size_t row = size_t(k0 + nt * 8 + t * 2 + u) * RB + n_kv * 128;
                ks[nt][u] = reinterpret_cast<const float*>(kc + row)[kvh];
                vs[nt][u] = reinterpret_cast<const float*>(vc + row)[kvh];
            }
        }
        uint32_t pa[4][2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[8], mx = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int kp = k0 + nt * 8 + t * 2 + u, dist = pr[e] - kp;
                    const bool ok = rv[e] && dist >= 0;
                    float sv = __fmul_rn(__fmul_rn(sc[nt][e * 2 + u], ks[nt][u]), kInvSqrt128);
                    if (ok && relp[e] && dist < 1024) sv = __fadd_rn(sv, __half2float(relp[e][dist]));
                    v[nt * 2 + u] = ok ? sv : -INFINITY;
                    mx = fmaxf(mx, v[nt * 2 + u]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const bool live = mx != -INFINITY;
            const float m_new = live ? fmaxf(m_run[e], mx) : m_run[e];
            float pw[8], sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { pw[i] = live ? __expf(v[i] - m_new) : 0.0f; sum += pw[i]; }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (live) {
                if (m_new != m_run[e]) {
                    const float alpha = __expf(m_run[e] - m_new);
                    l_run[e] = __fmaf_rn(l_run[e], alpha, sum);
                    m_run[e] = m_new;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][e * 2] *= alpha; o[j][e * 2 + 1] *= alpha; }
                } else {
                    l_run[e] = __fadd_rn(l_run[e], sum);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) pa[nt][e] = pack_h2(pw[nt * 2] * vs[nt][0], pw[nt * 2 + 1] * vs[nt][1]);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint4 va = vw[nt][0], vb = vw[nt][1];
            const uint32_t A4[4] = {va.x ^ 0x80808080u, va.y ^ 0x80808080u, va.z ^ 0x80808080u, va.w ^ 0x80808080u};
            const uint32_t B4[4] = {vb.x ^ 0x80808080u, vb.y ^ 0x80808080u, vb.z ^ 0x80808080u, vb.w ^ 0x80808080u};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ulo = __byte_perm(A4[w], B4[w], 0x5140u), uhi = __byte_perm(A4[w], B4[w], 0x7362u);
                mma_16808(o[w * 4 + 0], pa[nt][0], pa[nt][1], s8pair_h2(ulo, 0x4140u));
                mma_16808(o[w * 4 + 1], pa[nt][0], pa[nt][1], s8pair_h2(ulo, 0x4342u));
                mma_16808(o[w * 4 + 2], pa[nt][0], pa[nt][1], s8pair_h2(uhi, 0x4140u));
                mma_16808(o[w * 4 + 3], pa[nt][0], pa[nt][1], s8pair_h2(uhi, 0x4342u));
            }
        }
    }

    if (sl == 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                smem.sO[mt][gq][(t * 2 + u) * 16 + j] = o[j][u];
                smem.sO[mt][gq + 8][(t * 2 + u) * 16 + j] = o[j][2 + u];
            }
        if (t == 0) {
            sML[mt][gq][0] = m_run[0]; sML[mt][gq][1] = l_run[0];
            sML[mt][gq + 8][0] = m_run[1]; sML[mt][gq + 8][1] = l_run[1];
        }
    }
    __syncthreads();
    if (sl == 0) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = e ? r1 : r0, lr = rr - mt * 16;
            if (rr >= R) continue;
            float a, b, mm = m_run[e], ll = l_run[e];
            v3_merge_ab(mm, ll, sML[mt][lr][0], sML[mt][lr][1], a, b);
            const size_t idx = size_t(x * n_kv + kvh) * V2_ROWS + rr;
            #pragma unroll
            for (int j = 0; j < 16; ++j)
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int d = (t * 2 + u) * 16 + j;
                    part_o[idx * 128 + d] = v3_mix(o[j][e * 2 + u], a, smem.sO[mt][lr][d], b);
                }
            if (t == 0) { part_ml[idx * 2] = mm; part_ml[idx * 2 + 1] = ll; }
        }
    }
}

// M = 6..8 decode/verify on 512-key slices with interleaved QK^T & guarded rescaling (100% bitwise == M=1!)
__global__ void __launch_bounds__(64, 3) attn_v3_dec2_512_kernel(
    const half* __restrict__ q, const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
    const half* __restrict__ rel_logits, float* __restrict__ part_o, float* __restrict__ part_ml,
    int start_pos_arg, const int32_t* __restrict__ pos_ptr, int M, int n_q, int n_kv, int q_stride, int row_step
) {
    const int s_idx = blockIdx.y, kvh = blockIdx.x;
    const int start_pos = pos_ptr ? pos_ptr[0] : start_pos_arg;
    const int R = 3 * M, RB = n_kv * 132;
    const int hi = start_pos + (M - 1) * row_step;
    const int k_beg = s_idx * V3_SLICE;
    if (k_beg > hi) return;
    const int k_end = min(k_beg + V3_SLICE, hi + 1);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint32_t smem[32 * V3P_KP + 16 * V3P_VP + 64];
    uint32_t* sK = smem;
    uint32_t* sV = smem + 32 * V3P_KP;
    float* sKs = reinterpret_cast<float*>(sV + 16 * V3P_VP);
    float* sVs = sKs + 32;

    const int r0 = warp * 16 + gq, r1 = r0 + 8;
    uint32_t qa[16][2];
    {
        const half* qp0 = (r0 < R) ? (q + size_t(r0 / 3) * q_stride + (kvh * 3 + r0 % 3) * 128 + t * 32) : nullptr;
        const half* qp1 = (r1 < R) ? (q + size_t(r1 / 3) * q_stride + (kvh * 3 + r1 % 3) * 128 + t * 32) : nullptr;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 a0 = qp0 ? *reinterpret_cast<const uint4*>(qp0 + i * 8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1 = qp1 ? *reinterpret_cast<const uint4*>(qp1 + i * 8) : make_uint4(0u, 0u, 0u, 0u);
            qa[4 * i + 0][0] = a0.x; qa[4 * i + 1][0] = a0.y; qa[4 * i + 2][0] = a0.z; qa[4 * i + 3][0] = a0.w;
            qa[4 * i + 0][1] = a1.x; qa[4 * i + 1][1] = a1.y; qa[4 * i + 2][1] = a1.z; qa[4 * i + 3][1] = a1.w;
        }
    }

    int pr[2]; bool rv[2]; const half* relp[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = e ? r1 : r0, m = rr / 3;
        rv[e] = rr < R;
        pr[e] = start_pos + m * row_step;
        relp[e] = (rel_logits && rv[e]) ? rel_logits + (size_t(m) * n_q + kvh * 3 + rr % 3) * 1024 : nullptr;
    }
    float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.0f, 0.0f};
    float o[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    #pragma unroll 1
    for (int k0 = k_beg; k0 < k_end; k0 += 32) {
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int idx = tid + h * 64, key = idx >> 3, c16 = idx & 7;
            const uint4 w = *reinterpret_cast<const uint4*>(kc + size_t(k0 + key) * RB + kvh * 128 + c16 * 16);
            const uint32_t W[4] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u, w.z ^ 0x80808080u, w.w ^ 0x80808080u};
            uint4* dst = reinterpret_cast<uint4*>(sK + key * V3P_KP + (c16 >> 1) * 20 + (c16 & 1) * 8);
            dst[0] = make_uint4(s8pair_h2(W[0], 0x4140u), s8pair_h2(W[0], 0x4342u), s8pair_h2(W[1], 0x4140u), s8pair_h2(W[1], 0x4342u));
            dst[1] = make_uint4(s8pair_h2(W[2], 0x4140u), s8pair_h2(W[2], 0x4342u), s8pair_h2(W[3], 0x4140u), s8pair_h2(W[3], 0x4342u));
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int idx = tid + h * 64, p = idx >> 3, c16 = idx & 7;
            const int8_t* vp = vc + size_t(k0 + 2 * p) * RB + kvh * 128 + c16 * 16;
            const uint4 va = *reinterpret_cast<const uint4*>(vp), vb = *reinterpret_cast<const uint4*>(vp + RB);
            const uint32_t A4[4] = {va.x ^ 0x80808080u, va.y ^ 0x80808080u, va.z ^ 0x80808080u, va.w ^ 0x80808080u};
            const uint32_t B4[4] = {vb.x ^ 0x80808080u, vb.y ^ 0x80808080u, vb.z ^ 0x80808080u, vb.w ^ 0x80808080u};
            uint4* dst = reinterpret_cast<uint4*>(sV + p * V3P_VP + c16 * 16);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ulo = __byte_perm(A4[w], B4[w], 0x5140u), uhi = __byte_perm(A4[w], B4[w], 0x7362u);
                dst[w] = make_uint4(s8pair_h2(ulo, 0x4140u), s8pair_h2(ulo, 0x4342u), s8pair_h2(uhi, 0x4140u), s8pair_h2(uhi, 0x4342u));
            }
        }
        {
            const int key = tid & 31;
            const int8_t* base = (tid < 32 ? kc : vc) + size_t(k0 + key) * RB + n_kv * 128;
            (tid < 32 ? sKs : sVs)[key] = reinterpret_cast<const float*>(base)[kvh];
        }
        __syncthreads();

        float sc[4][4];
        qkt_smem_interleaved(sK, qa, gq, t, sc);

        uint32_t pa[4][2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[8], mx = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int kk = nt * 8 + t * 2 + u, dist = pr[e] - (k0 + kk);
                    const bool ok = rv[e] && dist >= 0;
                    float sv = __fmul_rn(__fmul_rn(sc[nt][e * 2 + u], sKs[kk]), kInvSqrt128);
                    if (ok && relp[e] && dist < 1024) sv = __fadd_rn(sv, __half2float(relp[e][dist]));
                    v[nt * 2 + u] = ok ? sv : -INFINITY;
                    mx = fmaxf(mx, v[nt * 2 + u]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const bool live = mx != -INFINITY;
            const float m_new = live ? fmaxf(m_run[e], mx) : m_run[e];
            float pw[8], sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { pw[i] = live ? __expf(v[i] - m_new) : 0.0f; sum += pw[i]; }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (live) {
                if (m_new != m_run[e]) {
                    const float alpha = __expf(m_run[e] - m_new);
                    l_run[e] = __fmaf_rn(l_run[e], alpha, sum);
                    m_run[e] = m_new;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][e * 2] *= alpha; o[j][e * 2 + 1] *= alpha; }
                } else {
                    l_run[e] = __fadd_rn(l_run[e], sum);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                pa[nt][e] = pack_h2(pw[nt * 2] * sVs[nt * 8 + t * 2], pw[nt * 2 + 1] * sVs[nt * 8 + t * 2 + 1]);
        }
        pv_smem_prefetched(sV, pa, gq, t, o);
    }

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = e ? r1 : r0;
        if (!rv[e]) continue;
        const size_t idx = size_t(s_idx * n_kv + kvh) * V2_ROWS + rr;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int u = 0; u < 2; ++u)
                part_o[idx * 128 + (t * 2 + u) * 16 + j] = o[j][e * 2 + u];
        if (t == 0) { part_ml[idx * 2] = m_run[e]; part_ml[idx * 2 + 1] = l_run[e]; }
    }
}

// v16.6: Native 130-TOPS sm_75 INT8 Tensor Core global prefill (k64, NW=4, 0 spills, deadlock-free, G=16384 @ >=64k)
constexpr int V3P4_ROWS = 64;
constexpr int V3I8_SK_P = 36;   // 32 words + 4 pad (zero bank conflicts on LDS.128)
constexpr int V3I8_SV_P = 132;  // 128 words + 4 pad

__device__ __forceinline__ void mma_s8(int32_t (&c)[2], uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma_u8s8(int32_t (&c)[2], uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
__device__ __forceinline__ uint32_t pack_u8x4(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

__global__ void quant_q_int8_kernel(
    const half* __restrict__ q, int8_t* __restrict__ q_i8, float* __restrict__ q_sc,
    int n_q, int q_stride
) {
    const int qh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
    __shared__ float s_mx[4];
    const float v = __half2float(q[size_t(m) * q_stride + qh * 128 + tid]);
    float mx = warp_max_xor(fabsf(v));
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    const float a = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
    const size_t out_row = size_t(m) * n_q + qh;
    q_i8[out_row * 128 + tid] = int8_t(a > 0.0f ? __float2int_rn(v * (127.0f / a)) : 0);
    if (tid == 0) q_sc[out_row] = a * (1.0f / 127.0f);
}

__global__ void __launch_bounds__(128, 3) attn_v3_prefill_i8tc_k64_kernel(
    const int8_t* __restrict__ qi8, const float* __restrict__ qsc,
    const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
    const half* __restrict__ rel_logits, float* __restrict__ part_o, float* __restrict__ part_ml,
    int start_pos, int M, int n_q, int n_kv, int G
) {
    constexpr int ROWS = V3P4_ROWS, NT = 128;
    const int n_rb = (3 * M + ROWS - 1) / ROWS;
    const int x = blockIdx.y, rb = blockIdx.x % n_rb, kvh = blockIdx.x / n_rb;
    const int R = 3 * M, RB = n_kv * 132, row_lo = rb * ROWS;
    const int k_beg = x * G, k_end = min(k_beg + G, start_pos + ((min(row_lo + ROWS, R) - 1) / 3) + 1);
    if (k_beg >= k_end) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;

    // 18,980 B total SmEm -> 3 blocks/SM (56.9 KB <= 64 KB carveout); frees 12 peak regs/thread
    __shared__ __align__(16) uint32_t sK[64 * V3I8_SK_P];
    __shared__ __align__(16) uint32_t sV[16 * V3I8_SV_P];
    __shared__ float sKs[64], sVs_norm[64], sVscale_out;
    __shared__ float s_qs[64], s_m[64], s_l[64];
    __shared__ int s_wmin[4], s_whi[4];

    const int lr0 = warp * 16 + gq, lr1 = lr0 + 8;
    const int gr0 = row_lo + lr0;
    if (t == 0) {
        s_qs[lr0] = (gr0     < R) ? (qsc[(gr0       / 3) * n_q + kvh * 3 + (gr0       % 3)] * kInvSqrt128Log2E) : 0.0f;
        s_qs[lr1] = (gr0 + 8 < R) ? (qsc[((gr0 + 8) / 3) * n_q + kvh * 3 + ((gr0 + 8) % 3)] * kInvSqrt128Log2E) : 0.0f;
        s_m[lr0] = -INFINITY; s_m[lr1] = -INFINITY;
        s_l[lr0] = 0.0f;      s_l[lr1] = 0.0f;
    }
    if (lane == 0) {
        const int wl = row_lo + warp * 16;
        s_wmin[warp] = start_pos + (wl / 3);
        s_whi[warp]  = (wl < R) ? (start_pos + ((min(wl + 16, R) - 1) / 3)) : -1;
    }

    uint32_t qa[8][2];
    {
        const int8_t* qp0 = (gr0     < R) ? (qi8 + (size_t(gr0       / 3) * n_q + kvh * 3 + (gr0       % 3)) * 128 + t * 32) : nullptr;
        const int8_t* qp1 = (gr0 + 8 < R) ? (qi8 + (size_t((gr0 + 8) / 3) * n_q + kvh * 3 + ((gr0 + 8) % 3)) * 128 + t * 32) : nullptr;
        const uint4 a0 = qp0 ? *reinterpret_cast<const uint4*>(qp0)      : make_uint4(0u, 0u, 0u, 0u);
        const uint4 a1 = qp0 ? *reinterpret_cast<const uint4*>(qp0 + 16) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b0 = qp1 ? *reinterpret_cast<const uint4*>(qp1)      : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b1 = qp1 ? *reinterpret_cast<const uint4*>(qp1 + 16) : make_uint4(0u, 0u, 0u, 0u);
        qa[0][0] = a0.x; qa[1][0] = a0.y; qa[2][0] = a0.z; qa[3][0] = a0.w;
        qa[4][0] = a1.x; qa[5][0] = a1.y; qa[6][0] = a1.z; qa[7][0] = a1.w;
        qa[0][1] = b0.x; qa[1][1] = b0.y; qa[2][1] = b0.z; qa[3][1] = b0.w;
        qa[4][1] = b1.x; qa[5][1] = b1.y; qa[6][1] = b1.z; qa[7][1] = b1.w;
    }

    float o[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    #pragma unroll 1
    for (int k0 = k_beg; k0 < k_end; k0 += 64) {
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < 512; idx += NT) {
            const int key = idx >> 3, c16 = idx & 7;
            *reinterpret_cast<uint4*>(sK + key * V3I8_SK_P + c16 * 4) =
                *reinterpret_cast<const uint4*>(kc + size_t(k0 + key) * RB + kvh * 128 + c16 * 16);
        }
        #pragma unroll
        for (int idx = tid; idx < 256; idx += NT) {
            const int q = idx >> 4, c8 = idx & 15;
            const int ka = k0 + (q >> 2) * 16 + (q & 3) * 2;
            const int8_t* vb0 = vc + size_t(ka) * RB + kvh * 128 + c8 * 8;
            const uint2 va  = *reinterpret_cast<const uint2*>(vb0);
            const uint2 vb  = *reinterpret_cast<const uint2*>(vb0 + RB);
            const uint2 vc_ = *reinterpret_cast<const uint2*>(vb0 + 8 * RB);
            const uint2 vd  = *reinterpret_cast<const uint2*>(vb0 + 9 * RB);
            uint4* dst = reinterpret_cast<uint4*>(sV + q * V3I8_SV_P + c8 * 8);
            {
                const uint32_t ab01 = __byte_perm(va.x, vb.x, 0x5140u), cd01 = __byte_perm(vc_.x, vd.x, 0x5140u);
                const uint32_t ab23 = __byte_perm(va.x, vb.x, 0x7362u), cd23 = __byte_perm(vc_.x, vd.x, 0x7362u);
                dst[0] = make_uint4(__byte_perm(ab01, cd01, 0x5410u), __byte_perm(ab01, cd01, 0x7632u),
                                    __byte_perm(ab23, cd23, 0x5410u), __byte_perm(ab23, cd23, 0x7632u));
            }
            {
                const uint32_t ab01 = __byte_perm(va.y, vb.y, 0x5140u), cd01 = __byte_perm(vc_.y, vd.y, 0x5140u);
                const uint32_t ab23 = __byte_perm(va.y, vb.y, 0x7362u), cd23 = __byte_perm(vc_.y, vd.y, 0x7362u);
                dst[1] = make_uint4(__byte_perm(ab01, cd01, 0x5410u), __byte_perm(ab01, cd01, 0x7632u),
                                    __byte_perm(ab23, cd23, 0x5410u), __byte_perm(ab23, cd23, 0x7632u));
            }
        }
        if (tid < 32) {
            const bool v0 = (k0 + tid < k_end);
            const bool v1 = (k0 + tid + 32 < k_end);
            const size_t r0 = size_t(k0 + tid) * RB + n_kv * 128;
            const size_t r1 = size_t(k0 + tid + 32) * RB + n_kv * 128;
            sKs[tid]      = v0 ? reinterpret_cast<const float*>(kc + r0)[kvh] : 0.0f;
            sKs[tid + 32] = v1 ? reinterpret_cast<const float*>(kc + r1)[kvh] : 0.0f;
            const float vs0 = v0 ? reinterpret_cast<const float*>(vc + r0)[kvh] : 0.0f;
            const float vs1 = v1 ? reinterpret_cast<const float*>(vc + r1)[kvh] : 0.0f;
            const float vmax = warp_max_xor(fmaxf(vs0, vs1));
            const float inv = (vmax > 0.0f) ? (255.0f / vmax) : 0.0f;
            sVs_norm[tid]      = vs0 * inv;
            sVs_norm[tid + 32] = vs1 * inv;
            if (tid == 0) sVscale_out = vmax * (1.0f / 255.0f);
        }
        __syncthreads();
        if (k0 > s_whi[warp]) continue;

        // Parallel e=0,1 QK^T in nt=0..7 (1 uint4 + 2 s32x2 accumulators -> -8 peak regs, same 16 LDS.128)
        const int wmin = s_wmin[warp];
        const bool chunk_bulk = (row_lo + warp * 16 + 16 <= R) && (k0 + 63 <= wmin) && (!rel_logits || (wmin - (k0 + 63) >= 1024));
        float v_all[2][16];
        float mx_row[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t s0[2] = {0, 0}, s1[2] = {0, 0};
            const uint32_t* kp = sK + (nt * 8 + gq) * V3I8_SK_P + t * 8;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 w = reinterpret_cast<const uint4*>(kp)[i];
                const uint32_t b[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    mma_s8(s0, qa[4 * i + q][0], b[q]);
                    mma_s8(s1, qa[4 * i + q][1], b[q]);
                }
            }
            const int kk0 = nt * 8 + t * 2;
            const float ks0 = sKs[kk0 + 0], ks1 = sKs[kk0 + 1];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float qs_e = s_qs[lr0 + e * 8];
                float sv0 = float(e ? s1[0] : s0[0]) * (qs_e * ks0);
                float sv1 = float(e ? s1[1] : s0[1]) * (qs_e * ks1);
                if (!chunk_bulk) {
                    const int rr = gr0 + e * 8;
                    const bool ok_row = rr < R;
                    const int m_r = rr / 3, pr_e = start_pos + m_r;
                    const half* relp_e = (rel_logits && ok_row)
                        ? (rel_logits + (size_t(m_r) * n_q + kvh * 3 + rr % 3) * 1024) : nullptr;
                    const int d0 = pr_e - (k0 + kk0), d1 = d0 - 1;
                    const bool ok0 = ok_row && d0 >= 0, ok1 = ok_row && d1 >= 0;
                    if (ok0 && relp_e && d0 < 1024) sv0 = fmaf(__half2float(relp_e[d0]), kLog2E, sv0);
                    if (ok1 && relp_e && d1 < 1024) sv1 = fmaf(__half2float(relp_e[d1]), kLog2E, sv1);
                    sv0 = ok0 ? sv0 : -INFINITY;
                    sv1 = ok1 ? sv1 : -INFINITY;
                }
                v_all[e][nt * 2 + 0] = sv0;
                v_all[e][nt * 2 + 1] = sv1;
                mx_row[e] = fmaxf(mx_row[e], fmaxf(sv0, sv1));
            }
        }

        // Online softmax + uint8 P packing (all 32 warp lanes execute __shfl_xor_sync unconditionally)
        uint32_t pa[4][2];
        float pv_sc[2];
        const float vs_out = sVscale_out;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int lr = lr0 + e * 8;
            const float m_old = s_m[lr], l_old = s_l[lr];
            float mx = mx_row[e];
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const bool live = (mx != -INFINITY);
            const float mx_safe = live ? mx : 0.0f;
            float sum_c = 0.0f;
            #pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const int kbase0 = p4 * 16 + t * 2, kbase1 = kbase0 + 8;
                const float p0 = live ? exp2f(v_all[e][p4 * 4 + 0] - mx_safe) : 0.0f;
                const float p1 = live ? exp2f(v_all[e][p4 * 4 + 1] - mx_safe) : 0.0f;
                const float p2 = live ? exp2f(v_all[e][p4 * 4 + 2] - mx_safe) : 0.0f;
                const float p3 = live ? exp2f(v_all[e][p4 * 4 + 3] - mx_safe) : 0.0f;
                sum_c += (p0 + p1) + (p2 + p3);
                pa[p4][e] = live ? pack_u8x4(
                    __float2uint_rn(p0 * sVs_norm[kbase0 + 0]),
                    __float2uint_rn(p1 * sVs_norm[kbase0 + 1]),
                    __float2uint_rn(p2 * sVs_norm[kbase1 + 0]),
                    __float2uint_rn(p3 * sVs_norm[kbase1 + 1])) : 0u;
            }
            // All 32 warp lanes execute __shfl_xor_sync unconditionally (no sm_75 ITS deadlock)
            sum_c += __shfl_xor_sync(0xffffffffu, sum_c, 1);
            sum_c += __shfl_xor_sync(0xffffffffu, sum_c, 2);
            if (live) {
                const float m_new = fmaxf(m_old, mx);
                const float beta = (mx == m_new) ? 1.0f : exp2f(mx - m_new);
                float l_new;
                if (m_new > m_old) {
                    const float alpha = exp2f(m_old - m_new);
                    l_new = fmaf(l_old, alpha, sum_c * beta);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][e * 2] *= alpha; o[j][e * 2 + 1] *= alpha; }
                } else {
                    l_new = fmaf(sum_c, beta, l_old);
                }
                if (t == 0) { s_m[lr] = m_new; s_l[lr] = l_new; }
                pv_sc[e] = beta * vs_out;
            } else {
                pv_sc[e] = 0.0f;
            }
        }

        // 64-key PV in 2x32-key halves (8 interleaved IMMA accumulators -> 1 I2F + FFMA per 64 keys)
        const uint32_t* vbase_ptr = sV + t * V3I8_SV_P + gq * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int32_t c0[4][2], c1[4][2];
            #pragma unroll
            for (int u = 0; u < 4; ++u) { c0[u][0] = c0[u][1] = c1[u][0] = c1[u][1] = 0; }
            #pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                const uint4 wa = reinterpret_cast<const uint4*>(vbase_ptr + (2 * hp + 0) * 4 * V3I8_SV_P)[i];
                const uint4 wb = reinterpret_cast<const uint4*>(vbase_ptr + (2 * hp + 1) * 4 * V3I8_SV_P)[i];
                const uint32_t ba[4] = {wa.x, wa.y, wa.z, wa.w};
                const uint32_t bb[4] = {wb.x, wb.y, wb.z, wb.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) { mma_u8s8(c0[u], pa[2 * hp + 0][0], ba[u]); mma_u8s8(c1[u], pa[2 * hp + 0][1], ba[u]); }
                #pragma unroll
                for (int u = 0; u < 4; ++u) { mma_u8s8(c0[u], pa[2 * hp + 1][0], bb[u]); mma_u8s8(c1[u], pa[2 * hp + 1][1], bb[u]); }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                o[4 * i + u][0] = fmaf(float(c0[u][0]), pv_sc[0], o[4 * i + u][0]);
                o[4 * i + u][1] = fmaf(float(c0[u][1]), pv_sc[0], o[4 * i + u][1]);
                o[4 * i + u][2] = fmaf(float(c1[u][0]), pv_sc[1], o[4 * i + u][2]);
                o[4 * i + u][3] = fmaf(float(c1[u][1]), pv_sc[1], o[4 * i + u][3]);
            }
        }
    }

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int lr = lr0 + e * 8, rr = gr0 + e * 8, m = rr / 3;
        if (rr >= R || (start_pos + m) < k_beg) continue;
        const size_t idx = ((size_t(m / V2_MAX_M) * gridDim.y + x) * n_kv + kvh) * V2_ROWS + (m % V2_MAX_M) * 3 + rr % 3;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int u = 0; u < 2; ++u)
                part_o[idx * 128 + (t * 2 + u) * 16 + j] = o[j][e * 2 + u];
        if (t == 0) {
            const float lf = s_l[lr];
            part_ml[idx * 2]     = (lf > 0.0f) ? (s_m[lr] * kLn2) : -INFINITY;
            part_ml[idx * 2 + 1] = lf;
        }
    }
}

// v16.6: Single-wave FP16 SWA prefill on full-speed T4 FP32-accum TC pipe (NW=2, 0 spills)
__global__ void __launch_bounds__(64, 3) attn_swa_prefill_fp16_kernel(
    const half* __restrict__ q, const half* __restrict__ kc, const half* __restrict__ vc,
    const half* __restrict__ rel_logits, const float* __restrict__ attn_sink, const half* __restrict__ gate,
    half* __restrict__ out, int start_pos, int M, int n_q, int n_kv, int max_slots, int window_size,
    int q_stride, int g_stride
) {
    const int kvh = blockIdx.x % n_kv, rb = blockIdx.x / n_kv;
    const int R = 3 * M, row_lo = rb * 32;
    const int m_first = row_lo / 3, m_last = (min(row_lo + 32, R) - 1) / 3;
    const int lo_blk = max(0, start_pos + m_first - window_size + 1);
    const int hi_blk = start_pos + m_last;
    const int k_start = lo_blk & ~31;
    const int mask = max_slots - 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;

    __shared__ __align__(16) uint32_t smem[32 * V3P_KP + 16 * V3P_VP];
    uint32_t* sK = smem;
    uint32_t* sV = smem + 32 * V3P_KP;

    const int gr0 = row_lo + warp * 16 + gq, gr1 = gr0 + 8;
    uint32_t qa[16][2];
    {
        const half* qp0 = (gr0 < R) ? (q + size_t(gr0 / 3) * q_stride + (kvh * 3 + gr0 % 3) * 128 + t * 32) : nullptr;
        const half* qp1 = (gr1 < R) ? (q + size_t(gr1 / 3) * q_stride + (kvh * 3 + gr1 % 3) * 128 + t * 32) : nullptr;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 a0 = qp0 ? *reinterpret_cast<const uint4*>(qp0 + i * 8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 a1 = qp1 ? *reinterpret_cast<const uint4*>(qp1 + i * 8) : make_uint4(0u, 0u, 0u, 0u);
            qa[4 * i + 0][0] = a0.x; qa[4 * i + 1][0] = a0.y; qa[4 * i + 2][0] = a0.z; qa[4 * i + 3][0] = a0.w;
            qa[4 * i + 0][1] = a1.x; qa[4 * i + 1][1] = a1.y; qa[4 * i + 2][1] = a1.z; qa[4 * i + 3][1] = a1.w;
        }
    }

    const int pr0 = start_pos + (gr0 / 3), pr1 = start_pos + (gr1 / 3);
    const bool rv0 = gr0 < R, rv1 = gr1 < R;
    const half* relp0 = (rel_logits && rv0) ? (rel_logits + (size_t(gr0 / 3) * n_q + kvh * 3 + gr0 % 3) * 1024) : nullptr;
    const half* relp1 = (rel_logits && rv1) ? (rel_logits + (size_t(gr1 / 3) * n_q + kvh * 3 + gr1 % 3) * 1024) : nullptr;

    float m_run[2], l_run[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = e ? gr1 : gr0;
        if (rr < R && attn_sink) {
            m_run[e] = attn_sink[(rr / 3) * n_q + kvh * 3 + rr % 3] * kLog2E;
            l_run[e] = 1.0f;
        } else {
            m_run[e] = -INFINITY;
            l_run[e] = 0.0f;
        }
    }
    float o[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    #pragma unroll 1
    for (int k0 = k_start; k0 <= hi_blk; k0 += 32) {
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int idx = tid + h * 64, key = idx >> 4, c8 = idx & 15;
            const int kp = k0 + key;
            const uint4 w = (kp <= hi_blk)
                ? *reinterpret_cast<const uint4*>(kc + (size_t(kp & mask) * n_kv + kvh) * 128 + c8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sK + key * V3P_KP + (c8 >> 2) * 20 + (c8 & 3) * 4) = w;
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int idx = tid + h * 64, p = idx >> 4, c8 = idx & 15;
            const int kpa = k0 + 2 * p, kpb = kpa + 1;
            const uint4 va = (kpa <= hi_blk)
                ? *reinterpret_cast<const uint4*>(vc + (size_t(kpa & mask) * n_kv + kvh) * 128 + c8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vb = (kpb <= hi_blk)
                ? *reinterpret_cast<const uint4*>(vc + (size_t(kpb & mask) * n_kv + kvh) * 128 + c8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4* dst = reinterpret_cast<uint4*>(sV + p * V3P_VP + c8 * 8);
            dst[0] = make_uint4(
                __byte_perm(va.x, vb.x, 0x5410u), __byte_perm(va.x, vb.x, 0x7632u),
                __byte_perm(va.y, vb.y, 0x5410u), __byte_perm(va.y, vb.y, 0x7632u));
            dst[1] = make_uint4(
                __byte_perm(va.z, vb.z, 0x5410u), __byte_perm(va.z, vb.z, 0x7632u),
                __byte_perm(va.w, vb.w, 0x5410u), __byte_perm(va.w, vb.w, 0x7632u));
        }
        __syncthreads();

        float sc[4][4];
        qkt_smem_interleaved(sK, qa, gq, t, sc);

        uint32_t pa[4][2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const bool ok_row = e ? rv1 : rv0;
            const int pr_e = e ? pr1 : pr0;
            const half* relp_e = e ? relp1 : relp0;
            float v[8], mx = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int kk = nt * 8 + t * 2 + u, dist = pr_e - (k0 + kk);
                    const bool ok = ok_row && dist >= 0 && dist < window_size;
                    float sv = sc[nt][e * 2 + u] * kInvSqrt128Log2E;
                    if (ok && relp_e && dist < 1024) sv = fmaf(__half2float(relp_e[dist]), kLog2E, sv);
                    v[nt * 2 + u] = ok ? sv : -INFINITY;
                    mx = fmaxf(mx, v[nt * 2 + u]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const bool live = mx != -INFINITY;
            const float m_new = live ? fmaxf(m_run[e], mx) : m_run[e];
            float pw[8], sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { pw[i] = live ? exp2f(v[i] - m_new) : 0.0f; sum += pw[i]; }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            if (live) {
                if (m_new > m_run[e]) {
                    const float alpha = exp2f(m_run[e] - m_new);
                    l_run[e] = fmaf(l_run[e], alpha, sum);
                    m_run[e] = m_new;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][e * 2] *= alpha; o[j][e * 2 + 1] *= alpha; }
                } else {
                    l_run[e] += sum;
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) pa[nt][e] = pack_h2(pw[nt * 2], pw[nt * 2 + 1]);
        }
        pv_smem_prefetched(sV, pa, gq, t, o);
    }

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = e ? gr1 : gr0;
        if (rr >= R) continue;
        const int m = rr / 3, qh = kvh * 3 + rr % 3;
        const float inv_l = 1.0f / fmaxf(l_run[e], 1e-12f);
        const half* gp = gate ? (gate + size_t(m) * g_stride + qh * 128) : nullptr;
        half* op = out + (size_t(m) * n_q + qh) * 128;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int d = (t * 2 + u) * 16 + j;
                float val = o[j][e * 2 + u] * inv_l;
                if (gp) val *= sigmoid_f32(__half2float(gp[d]));
                op[d] = __float2half(val);
            }
    }
}

__global__ void attn_v2_combine_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const float* __restrict__ attn_sink,
    const half* __restrict__ gate, half* __restrict__ out, int start_pos_arg, const int32_t* __restrict__ pos_ptr,
    int n_q, int n_kv, bool is_swa, int window_size, int n_sub, int g_stride, int row_step, int n_grp,
    bool paired_512
) {
    const int start_pos = pos_ptr ? pos_ptr[0] : start_pos_arg;
    const int G = V2_TILE * n_sub, qh = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
    const int rs = m / V2_MAX_M, s0 = start_pos + rs * V2_MAX_M * row_step;
    part_o  += size_t(rs) * n_grp * n_kv * V2_ROWS * 128;
    part_ml += size_t(rs) * n_grp * n_kv * V2_ROWS * 2;
    const int g0 = (is_swa ? max(0, s0 - window_size + 1) : 0) / G;
    const int p = start_pos + m * row_step, kb = is_swa ? max(0, p - window_size + 1) : 0;
    const int kvh = qh / 3, r = (m % V2_MAX_M) * 3 + qh % 3;
    float mm = attn_sink ? attn_sink[m * n_q + qh] : -INFINITY, l = 1.0f, o = 0.0f;
    const int gl = p / G;

    if (paired_512) {
        const int gl_hi = (p >= V3_SLICE) ? ((p - V3_SLICE) / V3_G) : -1;
        for (int gb = 0; gb <= gl; gb += 4) {
            float m0[4], l0[4], o0[4], m1[4], l1[4], o1[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                m0[u] = m1[u] = -INFINITY; l0[u] = l1[u] = 0.0f; o0[u] = o1[u] = 0.0f;
                const int g = gb + u;
                if (g <= gl) {
                    const size_t idx0 = size_t((2 * g) * n_kv + kvh) * V2_ROWS + r;
                    m0[u] = part_ml[idx0 * 2]; l0[u] = part_ml[idx0 * 2 + 1]; o0[u] = part_o[idx0 * 128 + d];
                    if (g <= gl_hi) {
                        const size_t idx1 = size_t((2 * g + 1) * n_kv + kvh) * V2_ROWS + r;
                        m1[u] = part_ml[idx1 * 2]; l1[u] = part_ml[idx1 * 2 + 1]; o1[u] = part_o[idx1 * 128 + d];
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (l1[u] != 0.0f) {
                    float a, b;
                    v3_merge_ab(m0[u], l0[u], m1[u], l1[u], a, b);
                    o0[u] = v3_mix(o0[u], a, o1[u], b);
                }
                if (l0[u] == 0.0f) continue;
                const float mn = fmaxf(mm, m0[u]);
                const float a = __expf(mm - mn), b = __expf(m0[u] - mn);
                o = o * a + o0[u] * b;
                l = l * a + l0[u] * b;
                mm = mn;
            }
        }
    } else {
        for (int gb = kb / G; gb <= gl; gb += 8) {
            float lgv[8], mgv[8], ogv[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                lgv[u] = mgv[u] = ogv[u] = 0.0f;
                const int g = gb + u;
                if (g <= gl) {
                    const size_t idx = size_t((g - g0) * n_kv + kvh) * V2_ROWS + r;
                    lgv[u] = part_ml[idx * 2 + 1]; mgv[u] = part_ml[idx * 2]; ogv[u] = part_o[idx * 128 + d];
                }
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (lgv[u] == 0.0f) continue;
                const float mn = fmaxf(mm, mgv[u]);
                const float a = __expf(mm - mn), b = __expf(mgv[u] - mn);
                o = o * a + ogv[u] * b;
                l = l * a + lgv[u] * b;
                mm = mn;
            }
        }
    }
    float on = o / l;
    if (gate) on *= sigmoid_f32(__half2float(gate[size_t(m) * g_stride + qh * 128 + d]));
    out[(m * n_q + qh) * 128 + d] = __float2half(on);
}

static void run_attn_v2(const half* qp, int q_stride, const half* kc, const half* vc, const half* rel_p,
    const float* sink_p, const half* gate_p, int g_stride, half* outp, int start_pos_arg, const int32_t* pos_ptr,
    int M, int n_q, int n_kv, int max_slots, bool is_swa, int window_size, int row_step,
    const torch::TensorOptions& opts, cudaStream_t stream) {
    const int n_sub = (!is_swa && max_slots >= 65536) ? 4 : 1, G = V2_TILE * n_sub;
    TORCH_CHECK(max_slots % G == 0, "hybrid_gqa v2: cache slots must be a multiple of ", G);
    const int grid_x = is_swa ? (window_size + V2_MAX_M - 1) / G + 2 : max_slots / G;
    const int n_rs = (M + V2_MAX_M - 1) / V2_MAX_M;
    auto fopt = opts.dtype(torch::kFloat32);
    auto part_o  = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 128}, fopt);
    auto part_ml = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 2}, fopt);
    if (3 * std::min(M, V2_MAX_M) > 16)
        attn_v2_partial_kernel<2><<<dim3(grid_x, n_kv, n_rs), 256, 0, stream>>>(qp, kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, pos_ptr, M, n_q, n_kv, max_slots,
            is_swa, window_size, n_sub, q_stride, row_step);
    else
        attn_v2_partial_kernel<1><<<dim3(grid_x, n_kv, n_rs), 256, 0, stream>>>(qp, kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, pos_ptr, M, n_q, n_kv, max_slots,
            is_swa, window_size, n_sub, q_stride, row_step);
    attn_v2_combine_kernel<<<dim3(n_q, M), 128, 0, stream>>>(part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
        sink_p, gate_p, outp, start_pos_arg, pos_ptr, n_q, n_kv, is_swa, window_size, n_sub, g_stride, row_step, grid_x, false);
}

static void run_attn_v3(const half* qp, int q_stride, const int8_t* kc, const int8_t* vc, const half* rel_p,
    const float* sink_p, const half* gate_p, int g_stride, half* outp, int start_pos_arg, const int32_t* pos_ptr,
    int M, int n_q, int n_kv, int max_slots, int row_step, const torch::TensorOptions& opts, cudaStream_t stream) {
    TORCH_CHECK(max_slots % V3_G == 0, "hybrid_gqa v3: int8 cache slots must be a multiple of ", V3_G);
    if (M > V2_MAX_M && row_step == 1 && pos_ptr == nullptr) {
        SET_SMEM_MAX(attn_v3_prefill_i8tc_k64_kernel);
        const int hi = start_pos_arg + M - 1;
        const int G = (hi >= 65536 && max_slots % 16384 == 0) ? 16384
                    : (hi >= 65536 && max_slots % 2048 == 0)  ? 2048
                    : V3_G;
        const int grid_x = std::min(max_slots / G, hi / G + 1), n_rs = (M + V2_MAX_M - 1) / V2_MAX_M;
        const int n_rb = (3 * M + V3P4_ROWS - 1) / V3P4_ROWS;
        auto fopt = opts.dtype(torch::kFloat32);
        auto qi8  = torch::empty({M, n_q, 128}, opts.dtype(torch::kInt8));
        auto qsc  = torch::empty({M, n_q}, fopt);
        quant_q_int8_kernel<<<dim3(n_q, M), 128, 0, stream>>>(
            qp, qi8.data_ptr<int8_t>(), qsc.data_ptr<float>(), n_q, q_stride);
        auto part_o  = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 128}, fopt);
        auto part_ml = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 2}, fopt);
        attn_v3_prefill_i8tc_k64_kernel<<<dim3(n_kv * n_rb, grid_x), 128, 0, stream>>>(
            qi8.data_ptr<int8_t>(), qsc.data_ptr<float>(), kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, M, n_q, n_kv, G);
        attn_v2_combine_kernel<<<dim3(n_q, M), 128, 0, stream>>>(part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
            sink_p, gate_p, outp, start_pos_arg, nullptr, n_q, n_kv, false, 0, G / V2_TILE, g_stride, 1, grid_x, false);
        return;
    }
    const int grid_x = pos_ptr ? max_slots / V3_G : std::min(max_slots / V3_G, (start_pos_arg + (M - 1) * row_step) / V3_G + 1);
    const int n_rs = (M + V2_MAX_M - 1) / V2_MAX_M;
    auto fopt = opts.dtype(torch::kFloat32);
    if (M <= V2_MAX_M && 3 * M > 16) {
        SET_SMEM_MAX(attn_v3_dec2_512_kernel);
        const int n_sl = 2 * grid_x;
        auto part_o  = torch::empty({int64_t(n_sl) * n_kv * V2_ROWS * 128}, fopt);
        auto part_ml = torch::empty({int64_t(n_sl) * n_kv * V2_ROWS * 2}, fopt);
        attn_v3_dec2_512_kernel<<<dim3(n_kv, n_sl), 64, 0, stream>>>(qp, kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, pos_ptr, M, n_q, n_kv, q_stride, row_step);
        attn_v2_combine_kernel<<<dim3(n_q, M), 128, 0, stream>>>(part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
            sink_p, gate_p, outp, start_pos_arg, pos_ptr, n_q, n_kv, false, 0, V3_G / V2_TILE, g_stride, row_step, n_sl, true);
        return;
    }
    auto part_o  = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 128}, fopt);
    auto part_ml = torch::empty({int64_t(n_rs) * grid_x * n_kv * V2_ROWS * 2}, fopt);
    if (3 * std::min(M, V2_MAX_M) > 16) {
        SET_SMEM_MAX(attn_v3_partial_kernel<2>);
        attn_v3_partial_kernel<2><<<dim3(n_kv * n_rs, grid_x), 128, 0, stream>>>(qp, kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, pos_ptr, M, n_q, n_kv, q_stride, row_step);
    } else {
        attn_v3_partial_kernel<1><<<dim3(n_kv * n_rs, grid_x), 64, 0, stream>>>(qp, kc, vc, rel_p,
            part_o.data_ptr<float>(), part_ml.data_ptr<float>(), start_pos_arg, pos_ptr, M, n_q, n_kv, q_stride, row_step);
    }
    attn_v2_combine_kernel<<<dim3(n_q, M), 128, 0, stream>>>(part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
        sink_p, gate_p, outp, start_pos_arg, pos_ptr, n_q, n_kv, false, 0, V3_G / V2_TILE, g_stride, row_step, grid_x, false);
}

static torch::Tensor _launch_hybrid_gqa_impl(
    torch::Tensor q, c10::optional<torch::Tensor> q_scale,
    torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> gate,
    torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> rel_logits, torch::Tensor attn_sink,
    int start_pos_arg, const int32_t* pos_ptr,
    bool is_swa, int64_t window_size, double qk_clip_thresh, double rms_eps,
    double log_n_floor, double log_alpha
) {
    c10::cuda::CUDAGuard guard(q.device());
    int M = q.size(0), n_q = q.size(1), n_kv = k.size(1), max_slots = k_cache.size(0);
    int group_size = n_q / n_kv;
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == 128, "hybrid_gqa: q heads must be packed (row stride may vary)");
    TORCH_CHECK(k.is_contiguous() && v.is_contiguous(), "hybrid_gqa: k/v must be contiguous");
    const int q_stride = int(q.stride(0));
    int g_stride = 0;
    if (gate.has_value()) {
        TORCH_CHECK(gate->stride(2) == 1 && gate->stride(1) == 128, "hybrid_gqa: gate heads must be packed");
        g_stride = int(gate->stride(0));
    }

    const bool kv8 = k_cache.scalar_type() == torch::kInt8;
    TORCH_CHECK(!kv8 || (!is_swa && k_cache.dim() == 2 && k_cache.size(1) == n_kv * 132 && v_cache.sizes() == k_cache.sizes()
                         && k_cache.is_contiguous() && v_cache.is_contiguous()), "hybrid_gqa: int8 KV is global-only, packed [slots, n_kv*132]");
    qkv_norm_cache_write_kernel<<<dim3(M, n_q + n_kv), 128, 0, stream>>>(
        reinterpret_cast<half*>(q.data_ptr<at::Half>()),
        q_scale.has_value() ? reinterpret_cast<const half*>(q_scale->data_ptr<at::Half>()) : nullptr,
        reinterpret_cast<const half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(v.data_ptr<at::Half>()),
        kv8 ? nullptr : reinterpret_cast<half*>(k_cache.data_ptr<at::Half>()),
        kv8 ? nullptr : reinterpret_cast<half*>(v_cache.data_ptr<at::Half>()),
        start_pos_arg, pos_ptr, M, n_q, n_kv, max_slots, is_swa,
        float(qk_clip_thresh), float(rms_eps), float(log_n_floor), float(log_alpha), q_stride,
        kv8 ? k_cache.data_ptr<int8_t>() : nullptr, kv8 ? v_cache.data_ptr<int8_t>() : nullptr);

    auto out = torch::empty({M, n_q, 128}, q.options());
    const half* gate_p = gate.has_value() ? reinterpret_cast<const half*>(gate->data_ptr<at::Half>()) : nullptr;
    const half* rel_p = rel_logits.has_value() ? reinterpret_cast<const half*>(rel_logits->data_ptr<at::Half>()) : nullptr;
    if (kv8) {
        TORCH_CHECK(group_size == 3 && q_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0, "hybrid_gqa v3: GQA 3, q 16B aligned");
        TORCH_CHECK(M <= V2_MAX_M || pos_ptr == nullptr, "hybrid_gqa v3: M > 8 needs a host start position");
        TORCH_CHECK(!rel_logits.has_value() || (rel_logits->is_contiguous() && rel_logits->numel() == int64_t(M) * n_q * 1024), "hybrid_gqa v3: rel must be [M, n_q, 1024]");
        const half* qp = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
        half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
        const float* sp = attn_sink.data_ptr<float>();
        for (int m0 = 0; m0 < M; m0 += V2_LAUNCH_ROWS)
            run_attn_v3(qp + size_t(m0) * q_stride, q_stride, k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(),
                rel_p ? rel_p + size_t(m0) * n_q * 1024 : nullptr, sp + size_t(m0) * n_q,
                gate_p ? gate_p + size_t(m0) * g_stride : nullptr, g_stride, op + size_t(m0) * n_q * 128,
                start_pos_arg + m0, pos_ptr, std::min(V2_LAUNCH_ROWS, M - m0), n_q, n_kv, max_slots, 1, q.options(), stream);
        return out;
    }
    if (is_swa && group_size == 3 && M > V2_MAX_M && pos_ptr == nullptr) {
        TORCH_CHECK(q_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0, "hybrid_gqa swa prefill: q 16B aligned");
        TORCH_CHECK((max_slots & (max_slots - 1)) == 0, "hybrid_gqa swa prefill: ring size must be power of 2");
        SET_SMEM_MAX(attn_swa_prefill_fp16_kernel);
        const int n_rb = (3 * M + 31) / 32;
        attn_swa_prefill_fp16_kernel<<<n_kv * n_rb, 64, 0, stream>>>(
            reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
            rel_p, attn_sink.data_ptr<float>(), gate_p,
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            start_pos_arg, M, n_q, n_kv, max_slots, int(window_size), q_stride, g_stride);
        return out;
    }
    if (group_size == 3 && (M <= V2_MAX_M || pos_ptr == nullptr)) {
        TORCH_CHECK(q_stride % 8 == 0 && (reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0, "hybrid_gqa v2: q must be 16B aligned");
        TORCH_CHECK(!rel_logits.has_value() || (rel_logits->is_contiguous() && rel_logits->numel() == int64_t(M) * n_q * 1024), "hybrid_gqa v2: rel must be [M, n_q, 1024]");
        const half* qp = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
        half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());
        const float* sp = attn_sink.data_ptr<float>();
        for (int m0 = 0; m0 < M; m0 += V2_LAUNCH_ROWS)
            run_attn_v2(qp + size_t(m0) * q_stride, q_stride,
                reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()), reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
                rel_p ? rel_p + size_t(m0) * n_q * 1024 : nullptr, sp + size_t(m0) * n_q,
                gate_p ? gate_p + size_t(m0) * g_stride : nullptr, g_stride, op + size_t(m0) * n_q * 128,
                start_pos_arg + m0, pos_ptr, std::min(V2_LAUNCH_ROWS, M - m0), n_q, n_kv, max_slots, is_swa, int(window_size), 1, q.options(), stream);
        return out;
    }
    hybrid_gqa_attn_sm75_kernel<<<dim3(n_q, M), 128, 0, stream>>>(
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        gate.has_value() ? reinterpret_cast<const half*>(gate->data_ptr<at::Half>()) : nullptr,
        reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
        rel_logits.has_value() ? reinterpret_cast<const half*>(rel_logits->data_ptr<at::Half>()) : nullptr,
        attn_sink.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        start_pos_arg, pos_ptr, M, n_q, n_kv, group_size, max_slots, is_swa, int(window_size), q_stride, g_stride);
    return out;
}

torch::Tensor launch_hybrid_gqa_attn(
    torch::Tensor q, c10::optional<torch::Tensor> q_scale,
    torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> gate,
    torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> rel_logits, torch::Tensor attn_sink,
    int64_t start_pos, bool is_swa, int64_t window_size,
    double qk_clip_thresh, double rms_eps, double log_n_floor, double log_alpha
) {
    return _launch_hybrid_gqa_impl(
        q, q_scale, k, v, gate, k_cache, v_cache, rel_logits, attn_sink,
        int(start_pos), nullptr, is_swa, window_size, qk_clip_thresh, rms_eps, log_n_floor, log_alpha);
}

torch::Tensor launch_hybrid_gqa_attn_pos_buf(
    torch::Tensor q, c10::optional<torch::Tensor> q_scale,
    torch::Tensor k, torch::Tensor v, c10::optional<torch::Tensor> gate,
    torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> rel_logits, torch::Tensor attn_sink,
    torch::Tensor pos_buf, bool is_swa, int64_t window_size,
    double qk_clip_thresh, double rms_eps, double log_n_floor, double log_alpha
) {
    return _launch_hybrid_gqa_impl(
        q, q_scale, k, v, gate, k_cache, v_cache, rel_logits, attn_sink,
        0, pos_buf.data_ptr<int32_t>(), is_swa, window_size, qk_clip_thresh, rms_eps, log_n_floor, log_alpha);
}

torch::Tensor launch_attn_v2_shared_pos(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                                        torch::Tensor pos_buf, bool is_swa, int64_t window_size) {
    c10::cuda::CUDAGuard guard(q.device());
    const bool kv8 = k_cache.scalar_type() == torch::kInt8;
    const int M = q.size(0), n_q = q.size(1), max_slots = k_cache.size(0);
    const int n_kv = kv8 ? int(k_cache.size(1) / 132) : int(k_cache.size(1));
    TORCH_CHECK(M <= V2_MAX_M && n_q == 3 * n_kv && q.size(2) == 128, "attn_v2_shared_pos: q [M<=8, 3*n_kv, 128]");
    TORCH_CHECK(q.scalar_type() == torch::kHalf && q.stride(2) == 1 && q.stride(1) == 128 && q.stride(0) % 8 == 0
                && (reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0, "attn_v2_shared_pos: q fp16, packed heads, 16B aligned");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && pos_buf.scalar_type() == torch::kInt32, "attn_v2_shared_pos: caches contiguous, pos int32");
    auto out = torch::empty({M, n_q, 128}, q.options());
    if (kv8) {
        TORCH_CHECK(!is_swa && k_cache.dim() == 2 && k_cache.size(1) == n_kv * 132, "attn_v2_shared_pos: int8 cache is global-only, packed");
        run_attn_v3(reinterpret_cast<const half*>(q.data_ptr<at::Half>()), int(q.stride(0)), k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(),
            nullptr, nullptr, nullptr, 0, reinterpret_cast<half*>(out.data_ptr<at::Half>()), 0, pos_buf.data_ptr<int32_t>(),
            M, n_q, n_kv, max_slots, 0, q.options(), at::cuda::getCurrentCUDAStream());
        return out;
    }
    TORCH_CHECK(!is_swa || (max_slots & (max_slots - 1)) == 0, "attn_v2_shared_pos: ring size must be a power of 2");
    run_attn_v2(reinterpret_cast<const half*>(q.data_ptr<at::Half>()), int(q.stride(0)),
        reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>()), reinterpret_cast<const half*>(v_cache.data_ptr<at::Half>()),
        nullptr, nullptr, nullptr, 0, reinterpret_cast<half*>(out.data_ptr<at::Half>()), 0, pos_buf.data_ptr<int32_t>(),
        M, n_q, n_kv, max_slots, is_swa, int(window_size), 0, q.options(), at::cuda::getCurrentCUDAStream());
    return out;
}

} // namespace loopt4
