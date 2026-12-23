// engine/src/nemochonk/nc_rdna2_idx.cuh
// Opt-in (--idx-kv int8) RDNA2 (gfx1030, wave32) Q-tiled sdot4 DSA Lightning Indexer scorer for T >= 2
// (prefill tiles and MTP verify). Included after nc_rdna2_mxfp4.cuh inside namespace strata::nemochonk.
//
// CTA = 256 threads (8 x 32-lane groups), 32 keys x up to 32 queries. The K tile is read from global
// memory once and reused by every query and all four heads. Each lane owns one key and keeps four
// integer dots in fixed registers, so no cross-lane reduction and no local arrays are needed.
#pragma once

#if defined(STRATA_USE_HIP)

namespace rdna2_idx {

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
    return rdna2_mxfp4::dp4a_s8(a, b, c);
#else
    return nc_idx_dot4(a, b, c);
#endif
}

constexpr int KT = 32;   // keys per CTA
constexpr int QT = 32;   // queries per CTA
constexpr int QG = 8;    // queries per inner group (one per 32-lane group)
constexpr int KS = 33;   // padded sK stride in words

} // namespace rdna2_idx

__global__ void __launch_bounds__(256)
k_dsa_indexer_scores_sdot4(const int8_t* __restrict__ q_i8, const float* __restrict__ q_scales,
                           const __nv_bfloat16* __restrict__ w_idx,
                           const int8_t* __restrict__ k_i8, const float* __restrict__ k_scales,
                           float* __restrict__ scores,
                           int pos_start, int T, int score_stride, float w_scale) {
    using namespace rdna2_idx;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wq   = tid >> 5;
    const int j0   = blockIdx.x * KT;
    const int t0   = blockIdx.y * QT;
    const int tc   = min(QT, T - t0);
    // Uniform CTA exit: nothing in this tile is causally visible to any query in it.
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int max_kv = pos_start + t0 + tc;  // keys >= max_kv are invisible to this tile

    __shared__ uint32_t sK[KT * KS];
    __shared__ uint32_t sQ[QG * 4 * 32];
    __shared__ float sW[QG * 4];
    __shared__ float sKS[KT];

    {
        const int row = tid >> 3;
        const int chunk = tid & 7;
        const int j = j0 + row;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (j < max_kv) kv = __ldg(reinterpret_cast<const uint4*>(k_i8 + (int64_t)j * 128) + chunk);
        rdna2_mxfp4::sched_barrier();
        uint32_t* dst = sK + row * KS + chunk * 4;
        dst[0] = kv.x; dst[1] = kv.y; dst[2] = kv.z; dst[3] = kv.w;
        if (tid < KT) sKS[tid] = (j0 + tid < max_kv) ? __ldg(k_scales + j0 + tid) : 0.0f;
    }

    const int jk = j0 + lane;
    const uint32_t* krow = sK + lane * KS;

    for (int qg = 0; qg < tc; qg += QG) {  // uniform across the CTA
        const int qr = qg + wq;            // query row in this tile owned by this 32-lane group
        const bool qv = qr < tc;
        {
            const int head = lane >> 3;
            const int chunk = lane & 7;
            uint4 qv4 = make_uint4(0u, 0u, 0u, 0u);
            if (qv) {
                qv4 = __ldg(reinterpret_cast<const uint4*>(q_i8 + ((int64_t)(t0 + qr) * 4 + head) * 128) + chunk);
            }
            rdna2_mxfp4::sched_barrier();
            uint32_t* dst = sQ + (wq * 4 + head) * 32 + chunk * 4;
            dst[0] = qv4.x; dst[1] = qv4.y; dst[2] = qv4.z; dst[3] = qv4.w;
            if (lane < 4) {
                const int64_t qi = (int64_t)(t0 + qr) * 4 + lane;
                sW[wq * 4 + lane] = qv ? nc_bf16_to_f32_dev(w_idx[qi]) * w_scale * q_scales[qi] : 0.0f;
            }
        }
        rdna2_mxfp4::lds_barrier();

        const uint32_t* q0 = sQ + (wq * 4 + 0) * 32;
        const uint32_t* q1 = sQ + (wq * 4 + 1) * 32;
        const uint32_t* q2 = sQ + (wq * 4 + 2) * 32;
        const uint32_t* q3 = sQ + (wq * 4 + 3) * 32;
        int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
        #pragma unroll
        for (int g = 0; g < 32; ++g) {
            const int32_t k = (int32_t)krow[g];
            dot0 = sdot4(k, (int32_t)q0[g], dot0);
            dot1 = sdot4(k, (int32_t)q1[g], dot1);
            dot2 = sdot4(k, (int32_t)q2[g], dot2);
            dot3 = sdot4(k, (int32_t)q3[g], dot3);
        }
        float tot = sW[wq * 4 + 0] * (float)max(0, dot0);
        tot = fmaf(sW[wq * 4 + 1], (float)max(0, dot1), tot);
        tot = fmaf(sW[wq * 4 + 2], (float)max(0, dot2), tot);
        tot = fmaf(sW[wq * 4 + 3], (float)max(0, dot3), tot);
        if (qv && jk <= pos_start + t0 + qr) {
            scores[(int64_t)(t0 + qr) * score_stride + jk] = sKS[lane] * tot;
        }
        rdna2_mxfp4::lds_barrier();  // sQ/sW are rewritten by the next group
    }
}

#endif // defined(STRATA_USE_HIP)

// Top-k selection shared by the INT8 launcher; same kernels and thresholds as nc_dsa_indexer_topk.
static void nc_idx_select_topk(float* score_scratch, int32_t* topk_out, int pos_start, int T, int max_kv,
                               int topk, cudaStream_t stream, uint32_t* topk_scratch) {
    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
    } else {
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(score_scratch, max_kv, topk_out, pos_start, topk);
    }
}

// 0 = auto, 1 = force INT8 vector fallback (testing). Read per call so tests can switch arms in one process.
static int nc_idx_i8_force_mode() {
    const char* e = std::getenv("STRATA_NC_IDX_I8_SCORER");
    return (e && std::strcmp(e, "vec") == 0) ? 1 : 0;
}

void nc_dsa_indexer_topk_fwht_i8(const int8_t* q_i8, const float* q_scales,
                                 const __nv_bfloat16* w_idx,
                                 const int8_t* k_i8, const float* k_scales,
                                 float* score_scratch, int32_t* topk_out,
                                 int pos_start, int T, int idx_heads, int idx_dim, int topk,
                                 cudaStream_t stream, uint32_t* topk_scratch, bool scores_only) {
    if (T <= 0 || idx_dim != 128 || idx_heads <= 0 || idx_heads > 8) return;
    const int max_kv = pos_start + T;
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    bool tiled = false;
#if defined(STRATA_USE_HIP)
    tiled = (T >= 2 && idx_heads == 4 && rdna2_mxfp4::device_supports_rdna2_sdot4() && nc_idx_i8_force_mode() != 1);
    if (tiled) {
        dim3 grid((max_kv + rdna2_idx::KT - 1) / rdna2_idx::KT, (T + rdna2_idx::QT - 1) / rdna2_idx::QT);
        k_dsa_indexer_scores_sdot4<<<grid, 256, 0, stream>>>(
            q_i8, q_scales, w_idx, k_i8, k_scales, score_scratch, pos_start, T, max_kv, w_scale);
    }
#endif
    if (!tiled) {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_i8_vec<<<grid, 128, 0, stream>>>(
            q_i8, q_scales, w_idx, k_i8, k_scales, score_scratch, 0, pos_start, max_kv, idx_heads, w_scale);
    }
    if (scores_only) return;
    nc_idx_select_topk(score_scratch, topk_out, pos_start, T, max_kv, topk, stream, topk_scratch);
}
