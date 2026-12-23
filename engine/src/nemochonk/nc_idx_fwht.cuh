// engine/src/nemochonk/nc_idx_fwht.cuh
// Opt-in (--idx-kv int8) DSA Lightning Indexer: normalized FWHT-128 + per-row INT8 for Q and K, plus the
// INT8 vector scorer used for T == 1, unsupported shapes and non-HIP builds.
// Included inside namespace strata::nemochonk in nc_kernels.cu after the BF16/warp helpers.
//
// Score algebra (sq, sk > 0, so they factor out of ReLU; signed w stays per head):
//   score[t,j] = sk[j] * sum_h( w_scale * w[t,h] * sq[t,h] * max(0, sum_d q8[t,h,d] * k8[j,d]) )
#pragma once

// Signed 4x int8 dot with accumulate. gfx103x uses v_dot4_i32_i8; sm_61+ uses dp4a; others are scalar.
__device__ __forceinline__ int32_t nc_idx_dot4(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + (int32_t)pa[0] * pb[0] + (int32_t)pa[1] * pb[1] + (int32_t)pa[2] * pb[2] + (int32_t)pa[3] * pb[3];
#endif
}

// Normalized 128-point Walsh-Hadamard transform held by 32 lanes (lane owns elements 4*lane .. 4*lane+3).
__device__ __forceinline__ void nc_idx_warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1/sqrt(128)
}

// One 32-lane group per 128-wide BF16 row: FWHT in FP32, per-row maxabs, RNE quantize to [-127,127].
// Row r reads src[r*128 ..] and writes dst[(row_off + r)*128 ..] and scales[row_off + r].
__global__ void __launch_bounds__(256)
k_idx_fwht_i8_rows(const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst,
                   float* __restrict__ scales, int row_off, int nrows) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const bool live = r < nrows;  // keep all lanes in the shuffles; dead rows compute on zeros
    float v[4];
    if (live) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + (int64_t)r * 128) + lane);
        const float2 a = nc_bf162_to_f32x2_dev(raw.x);
        const float2 b = nc_bf162_to_f32x2_dev(raw.y);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        v[0] = v[1] = v[2] = v[3] = 0.0f;
    }
    nc_idx_warp_fwht128(v, lane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    const float scale = m * (1.0f / 127.0f);
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-127, min(127, q));
        packed |= (uint32_t)(uint8_t)(int8_t)q << (8 * i);
    }
    if (live) {
        reinterpret_cast<uint32_t*>(dst + (int64_t)(row_off + r) * 128)[lane] = packed;
        if (lane == 0) scales[row_off + r] = scale;
    }
}

void nc_idx_k_cache_append_fwht_i8(const __nv_bfloat16* k_idx, int8_t* dst, float* scales,
                                   int pos_start, int T, int idx_dim, cudaStream_t stream) {
    if (T <= 0 || idx_dim != 128) return;
    k_idx_fwht_i8_rows<<<(T + 7) / 8, 256, 0, stream>>>(k_idx, dst, scales, pos_start, T);
}

void nc_idx_q_fwht_i8(const __nv_bfloat16* q_idx, int8_t* dst, float* scales,
                      int T, int idx_heads, int idx_dim, cudaStream_t stream) {
    const int rows = T * idx_heads;
    if (rows <= 0 || idx_dim != 128) return;
    k_idx_fwht_i8_rows<<<(rows + 7) / 8, 256, 0, stream>>>(q_idx, dst, scales, 0, rows);
}

// INT8 vector scorer: 8 keys per 128-thread block, 16 lanes per key, each lane owns 8 dims (2 words).
// Integer dots are completed before any scale is applied; K is never dequantized element-wise.
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_i8_vec(const int8_t* __restrict__ q_i8, const float* __restrict__ q_scales,
                            const __nv_bfloat16* __restrict__ w_idx,
                            const int8_t* __restrict__ k_i8, const float* __restrict__ k_scales,
                            float* __restrict__ scores,
                            int t_base, int pos_start, int score_stride, int idx_heads, float w_scale) {
    const int t = t_base + blockIdx.y;
    const int q_pos = pos_start + blockIdx.y;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;

    __shared__ uint2 s_q[8][16];
    __shared__ float s_w[8];

    const int8_t* q_tok = q_i8 + (int64_t)t * idx_heads * 128;
    if (tid < idx_heads * 16) {
        s_q[tid >> 4][tid & 15] = __ldg(reinterpret_cast<const uint2*>(q_tok + (int64_t)(tid >> 4) * 128) + (tid & 15));
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_idx[(int64_t)t * idx_heads + tid]) * w_scale *
                   q_scales[(int64_t)t * idx_heads + tid];
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint2 kb = valid ? __ldg(reinterpret_cast<const uint2*>(k_i8 + (int64_t)j * 128) + slane)
                           : make_uint2(0u, 0u);
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint2 qb = s_q[h][slane];
        int32_t dot = nc_idx_dot4((int32_t)qb.x, (int32_t)kb.x, 0);
        dot = nc_idx_dot4((int32_t)qb.y, (int32_t)kb.y, dot);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        total = fmaf(s_w[h], (float)max(0, dot), total);
    }
    if (valid && slane == 0) {
        scores[(int64_t)blockIdx.y * score_stride + j] = __ldg(k_scales + j) * total;
    }
}
