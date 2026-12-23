// engine/src/nemochonk/nc_rdna2_mxfp4.cuh
// Native RDNA2 (gfx1030 / RX 6800 XT, wave32) INT8 sdot4 (v_dot4_i32_i8) MXFP4 MoE Kernels by YellowRoseCx
// Adapted from verified pure-sdot4 64x32 bk128 SK4 256t 8x4 MMQ + 1x GEMV for Strata's 16B-aligned SoA OCP MXFP4.
// Included inside namespace strata::nemochonk in nc_kernels.cu after d_clamped_relu2 / nc_bf16_to_f32_dev / nc_f32_to_bf16_dev.
#pragma once

#if defined(STRATA_USE_HIP)

namespace rdna2_mxfp4 {

__device__ __forceinline__ void lds_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 18
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void sched_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 15
    __builtin_amdgcn_sched_barrier(0);
#endif
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// 3-instruction RDNA2 v_perm_b32 unpack of 4 MXFP4 nibbles -> signed 2*E2M1 int8x4 (range -12..+12)
template <bool IS_HI>
__device__ __forceinline__ int32_t unpack_mxfp4_i8(uint32_t raw) {
    constexpr uint32_t LUT_POS_LO = 0x03020100u;
    constexpr uint32_t LUT_POS_HI = 0x0C080604u;
    constexpr uint32_t LUT_NEG_LO = 0xFDFEFF00u;
    constexpr uint32_t LUT_NEG_HI = 0xF4F8FAFCu;
    const uint32_t nib  = IS_HI ? (raw >> 4) : raw;
    const uint32_t mag  = nib & 0x07070707u;
    const uint32_t pos  = __builtin_amdgcn_perm(LUT_POS_HI, LUT_POS_LO, mag);
    const uint32_t neg  = __builtin_amdgcn_perm(LUT_NEG_HI, LUT_NEG_LO, mag);
    const uint32_t ssel = 0x03020100u | ((nib >> 1) & 0x04040404u);
    return static_cast<int32_t>(__builtin_amdgcn_perm(neg, pos, ssel));
}

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

// Dot 32 OCP MXFP4 nibbles (uint4 q: byte j holds [even 2j | odd 2j+1]) against even/odd packed int8x4 (xlo, xhi)
__device__ __forceinline__ int32_t dot_block_sdot4(const uint4 q, const int4 xlo, const int4 xhi) {
    int32_t s0 = 0, s1 = 0;
    s0 = dp4a_s8(unpack_mxfp4_i8<false>(q.x), xlo.x, s0);
    s1 = dp4a_s8(unpack_mxfp4_i8<false>(q.y), xlo.y, s1);
    s0 = dp4a_s8(unpack_mxfp4_i8<false>(q.z), xlo.z, s0);
    s1 = dp4a_s8(unpack_mxfp4_i8<false>(q.w), xlo.w, s1);
    s0 = dp4a_s8(unpack_mxfp4_i8<true >(q.x), xhi.x, s0);
    s1 = dp4a_s8(unpack_mxfp4_i8<true >(q.y), xhi.y, s1);
    s0 = dp4a_s8(unpack_mxfp4_i8<true >(q.z), xhi.z, s0);
    s1 = dp4a_s8(unpack_mxfp4_i8<true >(q.w), xhi.w, s1);
    return s0 + s1;
}

template <int CTRL>
__device__ __forceinline__ float dpp_shr_add(float x) {
    const int yi = __builtin_amdgcn_update_dpp(0, __float_as_int(x), CTRL, 0xf, 0xf, true);
    return x + __int_as_float(yi);
}

__device__ __forceinline__ float wave32_reduce_sum_dpp(float v) {
    v = dpp_shr_add<0x111>(v);
    v = dpp_shr_add<0x112>(v);
    v = dpp_shr_add<0x114>(v);
    v = dpp_shr_add<0x118>(v);
    const int sw = __builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F);
    return v + __int_as_float(sw);
}

__device__ __forceinline__ void lds_load_i32x4(const int32_t* ptr, int32_t out[4]) {
    const int4 v = *reinterpret_cast<const int4*>(ptr);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

__device__ __forceinline__ void lds_load_f32x4(const float* ptr, float out[4]) {
    const float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <int COL_STRIDE, int KB_STRIDE>
__device__ __forceinline__ void unpack_store_w_i8_interleaved(
    int32_t* dst_w, const uint4 wq, int kb, int r)
{
    dst_w[(0 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<false>(wq.x);
    dst_w[(1 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<true >(wq.x);
    dst_w[(2 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<false>(wq.y);
    dst_w[(3 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<true >(wq.y);
    dst_w[(4 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<false>(wq.z);
    dst_w[(5 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<true >(wq.z);
    dst_w[(6 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<false>(wq.w);
    dst_w[(7 * KB_STRIDE + kb) * COL_STRIDE + r] = unpack_mxfp4_i8<true >(wq.w);
}

// =============================================================================
// Even/Odd Q8_0 Activation Quantizer (32 elems -> 2x int4 [even, odd] + float d)
// Layout inside buf (36 B/block, fits inside nc_act_img_col_bytes = 40 B/block):
//   X_q8 = reinterpret_cast<int4*>(buf)                        [total_blocks * 2]
//   X_d  = reinterpret_cast<float*>(buf + total_blocks * 32)   [total_blocks]
// =============================================================================
__global__ __launch_bounds__(128, 8)
void k_quant_bf16_to_q8_eo(
    const __nv_bfloat16* __restrict__ in,
    int32_t*             __restrict__ out_q8_i32,
    float*               __restrict__ out_d,
    int64_t total_blocks)
{
    __shared__ uint8_t sq[4][32];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk = (int64_t)blockIdx.x * 4 + wid;
    const bool valid = (blk < total_blocks);

    float v = valid ? nc_bf16_to_f32_dev(in[blk * 32 + lane]) : 0.0f;
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d   = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi >  127) qi =  127;
    if (qi < -127) qi = -127;
    sq[wid][lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    lds_barrier();

    if (valid) {
        if (lane < 4) {
            const int b0 = lane * 8;
            const uint32_t w = (uint32_t)sq[wid][b0 + 0]
                             | ((uint32_t)sq[wid][b0 + 2] << 8)
                             | ((uint32_t)sq[wid][b0 + 4] << 16)
                             | ((uint32_t)sq[wid][b0 + 6] << 24);
            out_q8_i32[blk * 8 + lane] = static_cast<int32_t>(w);
        } else if (lane < 8) {
            const int b0 = (lane - 4) * 8;
            const uint32_t w = (uint32_t)sq[wid][b0 + 1]
                             | ((uint32_t)sq[wid][b0 + 3] << 8)
                             | ((uint32_t)sq[wid][b0 + 5] << 16)
                             | ((uint32_t)sq[wid][b0 + 7] << 24);
            out_q8_i32[blk * 8 + lane] = static_cast<int32_t>(w);
        }
        if (lane == 0) out_d[blk] = d;
    }
}

static inline void quant_bf16_to_q8_eo(
    const __nv_bfloat16* in, uint8_t* buf, int64_t n_rows, int K,
    int4*& out_q8, float*& out_d, cudaStream_t stream)
{
    const int64_t total_blocks = n_rows * (int64_t)(K >> 5);
    out_q8 = reinterpret_cast<int4*>(buf);
    out_d  = reinterpret_cast<float*>(buf + total_blocks * 32);
    if (total_blocks <= 0) return;
    const unsigned int grid = (unsigned int)((total_blocks + 3) / 4);
    k_quant_bf16_to_q8_eo<<<grid, 128, 0, stream>>>(in, reinterpret_cast<int32_t*>(out_q8), out_d, total_blocks);
}

// =============================================================================
// Decode T = 1 sdot4 SoA GEMV (batched pointer lists AND 1-token GpuExpertGroup)
// 1 aligned uint4 load + 1 byte scale -> 240+ GB/s on RX 6800 XT!
// =============================================================================
__global__ __launch_bounds__(128, 8)
void k_mxfp4_w1_s4_batched(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const uint8_t* const*  __restrict__ w1_ptrs,
    const uint8_t* const*  __restrict__ s1_ptrs,
    const int32_t*         __restrict__ tok_idx,
    __nv_bfloat16*         __restrict__ inter_out,
    int inter_dim, int nb, float clamp_scale, float inv_clamp)
{
    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int4*  xq = X_q8 + (int64_t)tok * nb * 2;
    const float* xd = X_d  + (int64_t)tok * nb;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (nb << 4));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * nb;

    float acc = 0.0f;
    #pragma nounroll
    for (int b = lane; b < nb; b += 32) {
        const uint4   q = __ldg(wp + b);
        const uint8_t e = __ldg(sp + b);
        acc = fmaf(e8m0_to_fp32_half(e) * xd[b],
                   static_cast<float>(dot_block_sdot4(q, xq[b * 2], xq[b * 2 + 1])), acc);
    }
    acc = wave32_reduce_sum_dpp(acc);
    if (lane == 31) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ __launch_bounds__(128, 8)
void k_mxfp4_w2_s4_batched(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const uint8_t* const*  __restrict__ w2_ptrs,
    const uint8_t* const*  __restrict__ s2_ptrs,
    const int32_t*         __restrict__ tok_idx,
    const float*           __restrict__ weights,
    float*                 __restrict__ latent_accum,
    int latent_dim, int nb)
{
    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int4*  xq = X_q8 + (int64_t)task_i * nb * 2;
    const float* xd = X_d  + (int64_t)task_i * nb;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (nb << 4));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * nb;

    float acc = 0.0f;
    #pragma nounroll
    for (int b = lane; b < nb; b += 32) {
        const uint4   q = __ldg(wp + b);
        const uint8_t e = __ldg(sp + b);
        acc = fmaf(e8m0_to_fp32_half(e) * xd[b],
                   static_cast<float>(dot_block_sdot4(q, xq[b * 2], xq[b * 2 + 1])), acc);
    }
    acc = wave32_reduce_sum_dpp(acc);
    if (lane == 31) {
        const int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

__global__ __launch_bounds__(128, 8)
void k_mxfp4_w1_s4_grp1(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const GpuExpertGroup*  __restrict__ groups,
    const int32_t*         __restrict__ group_tok_ids,
    __nv_bfloat16*         __restrict__ inter_out,
    int inter_dim, int nb, float clamp_scale, float inv_clamp)
{
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= inter_dim || grp.count <= 0) return;

    const int tok = group_tok_ids[grp.tok_offset];
    const int4*  xq = X_q8 + (int64_t)tok * nb * 2;
    const float* xd = X_d  + (int64_t)tok * nb;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (nb << 4));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * nb;

    float acc = 0.0f;
    #pragma nounroll
    for (int b = lane; b < nb; b += 32) {
        const uint4   q = __ldg(wp + b);
        const uint8_t e = __ldg(sp + b);
        acc = fmaf(e8m0_to_fp32_half(e) * xd[b],
                   static_cast<float>(dot_block_sdot4(q, xq[b * 2], xq[b * 2 + 1])), acc);
    }
    acc = wave32_reduce_sum_dpp(acc);
    if (lane == 31) {
        inter_out[(int64_t)grp.tok_offset * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ __launch_bounds__(128, 8)
void k_mxfp4_w2_s4_grp1(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const GpuExpertGroup*  __restrict__ groups,
    const int32_t*         __restrict__ group_tok_ids,
    const float*           __restrict__ group_weights,
    float*                 __restrict__ latent_accum,
    int latent_dim, int nb)
{
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= latent_dim || grp.count <= 0) return;

    const int4*  xq = X_q8 + (int64_t)grp.tok_offset * nb * 2;
    const float* xd = X_d  + (int64_t)grp.tok_offset * nb;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (nb << 4));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * nb;

    float acc = 0.0f;
    #pragma nounroll
    for (int b = lane; b < nb; b += 32) {
        const uint4   q = __ldg(wp + b);
        const uint8_t e = __ldg(sp + b);
        acc = fmaf(e8m0_to_fp32_half(e) * xd[b],
                   static_cast<float>(dot_block_sdot4(q, xq[b * 2], xq[b * 2 + 1])), acc);
    }
    acc = wave32_reduce_sum_dpp(acc);
    if (lane == 31) {
        const int tok = group_tok_ids[grp.tok_offset];
        const float wt = group_weights[grp.tok_offset];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * wt);
    }
}

// =============================================================================
// Grouped Prefill / Verify MMQ: sdot4 64x32 bk128 SK4 256t 8x4 (SoA OCP MXFP4)
// Supports 1 <= grp.count <= 32 tokens per group; 0 VGPR spills on gfx1030!
// =============================================================================
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(6, 8)))
void k_mxfp4_w1_s4_grouped_64x32(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const GpuExpertGroup*  __restrict__ groups,
    const int32_t*         __restrict__ group_tok_ids,
    __nv_bfloat16*         __restrict__ inter_out,
    int M, int nb, float clamp_scale, float inv_clamp)
{
    __shared__ alignas(16) union {
        struct {
            int32_t sW[2][32][72];
            int32_t sX[2][32][36];
        };
        float sRed[3][32][64];
    } smem;
    __shared__ alignas(16) float   sW_d[2][4][72];
    __shared__ alignas(16) float   sX_d[2][4][36];
    __shared__ alignas(16) int32_t s_toks[32];

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (nb <= 0 || cnt <= 0) return;

    const int tid    = threadIdx.x;
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    lds_barrier();

    const int kz     = tid >> 6;
    const int ltid   = tid & 63;
    const int tx     = ltid & 7;
    const int ty     = ltid >> 3;
    const int m_tile = blockIdx.x * 64;
    const int wkb = tid & 3, wm = tid >> 2;
    const int xhalf = tid & 1, xkb = (tid >> 1) & 3, xn = tid >> 3;
    const int mg = m_tile + wm;
    const int tok_xn = (xn < cnt) ? s_toks[xn] : 0;

    const uint8_t* w1_p = grp.w1_packed;
    const uint8_t* w1_s = grp.w1_scale;

    auto issue_loads = [&](int bk_base, uint4& wq, uint8_t& we, int4& nx, float& nxd) {
        const int bw = bk_base + wkb;
        if (bw < nb && mg < M) {
            wq = __ldg(reinterpret_cast<const uint4*>(w1_p + (int64_t)mg * (nb << 4)) + bw);
            we = __ldg(w1_s + (int64_t)mg * nb + bw);
        } else {
            wq = make_uint4(0u, 0u, 0u, 0u);
            we = 0u;
        }
        const int bx = bk_base + xkb;
        if (bx < nb && xn < cnt) {
            const int64_t xi = (int64_t)tok_xn * nb + bx;
            nx  = X_q8[xi * 2 + xhalf];
            nxd = (xhalf == 0) ? X_d[xi] : 0.0f;
        } else {
            nx  = make_int4(0, 0, 0, 0);
            nxd = 0.0f;
        }
    };
    auto store_lds = [&](int dst, int bk_base, const uint4 wq, uint8_t we, const int4 nx, float nxd) {
        const int bw = bk_base + wkb;
        unpack_store_w_i8_interleaved<72, 4>(&smem.sW[dst][0][0], wq, wkb, wm);
        sW_d[dst][wkb][wm] = (bw < nb && mg < M) ? e8m0_to_fp32_half(we) : 0.0f;
        smem.sX[dst][(0 * 2 + xhalf) * 4 + xkb][xn] = nx.x;
        smem.sX[dst][(1 * 2 + xhalf) * 4 + xkb][xn] = nx.y;
        smem.sX[dst][(2 * 2 + xhalf) * 4 + xkb][xn] = nx.z;
        smem.sX[dst][(3 * 2 + xhalf) * 4 + xkb][xn] = nx.w;
        if (xhalf == 0) sX_d[dst][xkb][xn] = nxd;
    };

    uint4 cw; uint8_t ce; int4 cx; float cxd;
    issue_loads(0, cw, ce, cx, cxd);
    store_lds(0, 0, cw, ce, cx, cxd);
    lds_barrier();

    float acc[8][4] = {};
    int buf = 0;
    for (int bk = 0; bk < nb; bk += 4) {
        uint4 nw; uint8_t ne; int4 nx; float nxd;
        const bool has_next = (bk + 4 < nb);
        if (has_next) issue_loads(bk + 4, nw, ne, nx, nxd);
        sched_barrier();

        int32_t sumi[8][4] = {};
        const int32_t* pW0 = &smem.sW[buf][kz][tx * 4];
        const int32_t* pW1 = &smem.sW[buf][kz][tx * 4 + 32];
        const int32_t* pX  = &smem.sX[buf][kz][ty * 4];
        float wd[8], xd[4];
        #pragma unroll 2
        for (int k4 = 0; k4 < 8; ++k4) {
            int32_t wv[8], xv[4];
            lds_load_i32x4(pW0 + k4 * 288, &wv[0]);
            lds_load_i32x4(pW1 + k4 * 288, &wv[4]);
            lds_load_i32x4(pX  + k4 * 144, xv);
            if (k4 == 7) {
                lds_load_f32x4(&sW_d[buf][kz][tx * 4],      &wd[0]);
                lds_load_f32x4(&sW_d[buf][kz][tx * 4 + 32], &wd[4]);
                lds_load_f32x4(&sX_d[buf][kz][ty * 4],       xd);
            }
            #pragma unroll
            for (int rm = 0; rm < 8; ++rm)
                #pragma unroll
                for (int rn = 0; rn < 4; ++rn)
                    sumi[rm][rn] = dp4a_s8(wv[rm], xv[rn], sumi[rm][rn]);
        }
        #pragma unroll
        for (int rm = 0; rm < 8; ++rm)
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn)
                acc[rm][rn] = fmaf(wd[rm] * xd[rn], static_cast<float>(sumi[rm][rn]), acc[rm][rn]);

        if (has_next) {
            store_lds(buf ^ 1, bk + 4, nw, ne, nx, nxd);
            lds_barrier();
            buf ^= 1;
        }
    }

    lds_barrier();
    if (kz >= 1) {
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            *reinterpret_cast<float4*>(&smem.sRed[kz - 1][ty * 4 + rn][tx * 4]) =
                make_float4(acc[0][rn], acc[1][rn], acc[2][rn], acc[3][rn]);
            *reinterpret_cast<float4*>(&smem.sRed[kz - 1][ty * 4 + rn][tx * 4 + 32]) =
                make_float4(acc[4][rn], acc[5][rn], acc[6][rn], acc[7][rn]);
        }
    }
    lds_barrier();
    if (kz == 0) {
        const int gm0 = m_tile + tx * 4;
        const int gm1 = gm0 + 32;
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int gn = ty * 4 + rn;
            if (gn < cnt) {
                const float4 a1 = *reinterpret_cast<const float4*>(&smem.sRed[0][gn][tx * 4]);
                const float4 a2 = *reinterpret_cast<const float4*>(&smem.sRed[1][gn][tx * 4]);
                const float4 a3 = *reinterpret_cast<const float4*>(&smem.sRed[2][gn][tx * 4]);
                const float4 b1 = *reinterpret_cast<const float4*>(&smem.sRed[0][gn][tx * 4 + 32]);
                const float4 b2 = *reinterpret_cast<const float4*>(&smem.sRed[1][gn][tx * 4 + 32]);
                const float4 b3 = *reinterpret_cast<const float4*>(&smem.sRed[2][gn][tx * 4 + 32]);
                __nv_bfloat16* row_out = inter_out + (int64_t)(grp.tok_offset + gn) * M;
                const float v0 = acc[0][rn] + a1.x + a2.x + a3.x;
                const float v1 = acc[1][rn] + a1.y + a2.y + a3.y;
                const float v2 = acc[2][rn] + a1.z + a2.z + a3.z;
                const float v3 = acc[3][rn] + a1.w + a2.w + a3.w;
                const float v4 = acc[4][rn] + b1.x + b2.x + b3.x;
                const float v5 = acc[5][rn] + b1.y + b2.y + b3.y;
                const float v6 = acc[6][rn] + b1.z + b2.z + b3.z;
                const float v7 = acc[7][rn] + b1.w + b2.w + b3.w;
                if (gm0 + 3 < M) {
                    row_out[gm0 + 0] = nc_f32_to_bf16_dev(d_clamped_relu2(v0, clamp_scale, inv_clamp));
                    row_out[gm0 + 1] = nc_f32_to_bf16_dev(d_clamped_relu2(v1, clamp_scale, inv_clamp));
                    row_out[gm0 + 2] = nc_f32_to_bf16_dev(d_clamped_relu2(v2, clamp_scale, inv_clamp));
                    row_out[gm0 + 3] = nc_f32_to_bf16_dev(d_clamped_relu2(v3, clamp_scale, inv_clamp));
                } else {
                    if (gm0 + 0 < M) row_out[gm0 + 0] = nc_f32_to_bf16_dev(d_clamped_relu2(v0, clamp_scale, inv_clamp));
                    if (gm0 + 1 < M) row_out[gm0 + 1] = nc_f32_to_bf16_dev(d_clamped_relu2(v1, clamp_scale, inv_clamp));
                    if (gm0 + 2 < M) row_out[gm0 + 2] = nc_f32_to_bf16_dev(d_clamped_relu2(v2, clamp_scale, inv_clamp));
                }
                if (gm1 + 3 < M) {
                    row_out[gm1 + 0] = nc_f32_to_bf16_dev(d_clamped_relu2(v4, clamp_scale, inv_clamp));
                    row_out[gm1 + 1] = nc_f32_to_bf16_dev(d_clamped_relu2(v5, clamp_scale, inv_clamp));
                    row_out[gm1 + 2] = nc_f32_to_bf16_dev(d_clamped_relu2(v6, clamp_scale, inv_clamp));
                    row_out[gm1 + 3] = nc_f32_to_bf16_dev(d_clamped_relu2(v7, clamp_scale, inv_clamp));
                } else {
                    if (gm1 + 0 < M) row_out[gm1 + 0] = nc_f32_to_bf16_dev(d_clamped_relu2(v4, clamp_scale, inv_clamp));
                    if (gm1 + 1 < M) row_out[gm1 + 1] = nc_f32_to_bf16_dev(d_clamped_relu2(v5, clamp_scale, inv_clamp));
                    if (gm1 + 2 < M) row_out[gm1 + 2] = nc_f32_to_bf16_dev(d_clamped_relu2(v6, clamp_scale, inv_clamp));
                }
            }
        }
    }
}

__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(6, 8)))
void k_mxfp4_w2_s4_grouped_64x32(
    const int4*            __restrict__ X_q8,
    const float*           __restrict__ X_d,
    const GpuExpertGroup*  __restrict__ groups,
    const int32_t*         __restrict__ group_tok_ids,
    const float*           __restrict__ group_weights,
    float*                 __restrict__ latent_accum,
    int M, int nb)
{
    __shared__ alignas(16) union {
        struct {
            int32_t sW[2][32][72];
            int32_t sX[2][32][36];
        };
        float sRed[3][32][64];
    } smem;
    __shared__ alignas(16) float   sW_d[2][4][72];
    __shared__ alignas(16) float   sX_d[2][4][36];
    __shared__ alignas(16) int32_t s_toks[32];
    __shared__ alignas(16) float   s_wts[32];

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (nb <= 0 || cnt <= 0) return;

    const int tid = threadIdx.x;
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    lds_barrier();

    const int kz     = tid >> 6;
    const int ltid   = tid & 63;
    const int tx     = ltid & 7;
    const int ty     = ltid >> 3;
    const int m_tile = blockIdx.x * 64;
    const int wkb = tid & 3, wm = tid >> 2;
    const int xhalf = tid & 1, xkb = (tid >> 1) & 3, xn = tid >> 3;
    const int mg = m_tile + wm;
    const int row_xn = grp.tok_offset + xn;

    const uint8_t* w2_p = grp.w2_packed;
    const uint8_t* w2_s = grp.w2_scale;

    auto issue_loads = [&](int bk_base, uint4& wq, uint8_t& we, int4& nx, float& nxd) {
        const int bw = bk_base + wkb;
        if (bw < nb && mg < M) {
            wq = __ldg(reinterpret_cast<const uint4*>(w2_p + (int64_t)mg * (nb << 4)) + bw);
            we = __ldg(w2_s + (int64_t)mg * nb + bw);
        } else {
            wq = make_uint4(0u, 0u, 0u, 0u);
            we = 0u;
        }
        const int bx = bk_base + xkb;
        if (bx < nb && xn < cnt) {
            const int64_t xi = (int64_t)row_xn * nb + bx;
            nx  = X_q8[xi * 2 + xhalf];
            nxd = (xhalf == 0) ? X_d[xi] : 0.0f;
        } else {
            nx  = make_int4(0, 0, 0, 0);
            nxd = 0.0f;
        }
    };
    auto store_lds = [&](int dst, int bk_base, const uint4 wq, uint8_t we, const int4 nx, float nxd) {
        const int bw = bk_base + wkb;
        unpack_store_w_i8_interleaved<72, 4>(&smem.sW[dst][0][0], wq, wkb, wm);
        sW_d[dst][wkb][wm] = (bw < nb && mg < M) ? e8m0_to_fp32_half(we) : 0.0f;
        smem.sX[dst][(0 * 2 + xhalf) * 4 + xkb][xn] = nx.x;
        smem.sX[dst][(1 * 2 + xhalf) * 4 + xkb][xn] = nx.y;
        smem.sX[dst][(2 * 2 + xhalf) * 4 + xkb][xn] = nx.z;
        smem.sX[dst][(3 * 2 + xhalf) * 4 + xkb][xn] = nx.w;
        if (xhalf == 0) sX_d[dst][xkb][xn] = nxd;
    };

    uint4 cw; uint8_t ce; int4 cx; float cxd;
    issue_loads(0, cw, ce, cx, cxd);
    store_lds(0, 0, cw, ce, cx, cxd);
    lds_barrier();

    float acc[8][4] = {};
    int buf = 0;
    for (int bk = 0; bk < nb; bk += 4) {
        uint4 nw; uint8_t ne; int4 nx; float nxd;
        const bool has_next = (bk + 4 < nb);
        if (has_next) issue_loads(bk + 4, nw, ne, nx, nxd);
        sched_barrier();

        int32_t sumi[8][4] = {};
        const int32_t* pW0 = &smem.sW[buf][kz][tx * 4];
        const int32_t* pW1 = &smem.sW[buf][kz][tx * 4 + 32];
        const int32_t* pX  = &smem.sX[buf][kz][ty * 4];
        float wd[8], xd[4];
        #pragma unroll 2
        for (int k4 = 0; k4 < 8; ++k4) {
            int32_t wv[8], xv[4];
            lds_load_i32x4(pW0 + k4 * 288, &wv[0]);
            lds_load_i32x4(pW1 + k4 * 288, &wv[4]);
            lds_load_i32x4(pX  + k4 * 144, xv);
            if (k4 == 7) {
                lds_load_f32x4(&sW_d[buf][kz][tx * 4],      &wd[0]);
                lds_load_f32x4(&sW_d[buf][kz][tx * 4 + 32], &wd[4]);
                lds_load_f32x4(&sX_d[buf][kz][ty * 4],       xd);
            }
            #pragma unroll
            for (int rm = 0; rm < 8; ++rm)
                #pragma unroll
                for (int rn = 0; rn < 4; ++rn)
                    sumi[rm][rn] = dp4a_s8(wv[rm], xv[rn], sumi[rm][rn]);
        }
        #pragma unroll
        for (int rm = 0; rm < 8; ++rm)
            #pragma unroll
            for (int rn = 0; rn < 4; ++rn)
                acc[rm][rn] = fmaf(wd[rm] * xd[rn], static_cast<float>(sumi[rm][rn]), acc[rm][rn]);

        if (has_next) {
            store_lds(buf ^ 1, bk + 4, nw, ne, nx, nxd);
            lds_barrier();
            buf ^= 1;
        }
    }

    lds_barrier();
    if (kz >= 1) {
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            *reinterpret_cast<float4*>(&smem.sRed[kz - 1][ty * 4 + rn][tx * 4]) =
                make_float4(acc[0][rn], acc[1][rn], acc[2][rn], acc[3][rn]);
            *reinterpret_cast<float4*>(&smem.sRed[kz - 1][ty * 4 + rn][tx * 4 + 32]) =
                make_float4(acc[4][rn], acc[5][rn], acc[6][rn], acc[7][rn]);
        }
    }
    lds_barrier();
    if (kz == 0) {
        const int gm0 = m_tile + tx * 4;
        const int gm1 = gm0 + 32;
        #pragma unroll
        for (int rn = 0; rn < 4; ++rn) {
            const int gn = ty * 4 + rn;
            if (gn < cnt) {
                const float4 a1 = *reinterpret_cast<const float4*>(&smem.sRed[0][gn][tx * 4]);
                const float4 a2 = *reinterpret_cast<const float4*>(&smem.sRed[1][gn][tx * 4]);
                const float4 a3 = *reinterpret_cast<const float4*>(&smem.sRed[2][gn][tx * 4]);
                const float4 b1 = *reinterpret_cast<const float4*>(&smem.sRed[0][gn][tx * 4 + 32]);
                const float4 b2 = *reinterpret_cast<const float4*>(&smem.sRed[1][gn][tx * 4 + 32]);
                const float4 b3 = *reinterpret_cast<const float4*>(&smem.sRed[2][gn][tx * 4 + 32]);
                const int tok = s_toks[gn];
                const float wt = s_wts[gn];
                float* dst = latent_accum + (int64_t)tok * M;
                const float vals[8] = {
                    (acc[0][rn] + a1.x + a2.x + a3.x) * wt,
                    (acc[1][rn] + a1.y + a2.y + a3.y) * wt,
                    (acc[2][rn] + a1.z + a2.z + a3.z) * wt,
                    (acc[3][rn] + a1.w + a2.w + a3.w) * wt,
                    (acc[4][rn] + b1.x + b2.x + b3.x) * wt,
                    (acc[5][rn] + b1.y + b2.y + b3.y) * wt,
                    (acc[6][rn] + b1.z + b2.z + b3.z) * wt,
                    (acc[7][rn] + b1.w + b2.w + b3.w) * wt,
                };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (gm0 + i < M) atomicAdd(dst + gm0 + i, vals[i]);
                    if (gm1 + i < M) atomicAdd(dst + gm1 + i, vals[4 + i]);
                }
            }
        }
    }
}

static inline bool device_supports_rdna2_sdot4() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, dev);
        // RDNA2/3/4 wave32 (gfx1030+, major >= 10, warpSize == 32)
        cached = (prop.warpSize == 32 && prop.major >= 10) ? 1 : 0;
    }
    return cached == 1;
}

} // namespace rdna2_mxfp4

#endif // defined(STRATA_USE_HIP)
