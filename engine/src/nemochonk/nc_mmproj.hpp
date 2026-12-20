// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#if defined(__CUDACC__) || defined(__HIPCC__)
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}

__global__ void k_mmproj_deq_q8_0_to_bf16(const uint8_t* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst,
                                          int64_t n_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const int64_t blk = idx >> 5;
    const int j = (int)(idx & 31);
    const uint8_t* bp = src + blk * 34;
    const uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    __half dh;
    memcpy(&dh, &d_bits, 2);
    const float d = __half2float(dh);
    const int8_t q = (int8_t)bp[2 + j];
    dst[idx] = __float2bfloat16(d * (float)q);
}

__global__ void k_mmproj_deq_q8_0_to_f16(const uint8_t* __restrict__ src,
                                         __half* __restrict__ dst,
                                         int64_t n_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const int64_t blk = idx >> 5;
    const int j = (int)(idx & 31);
    const uint8_t* bp = src + blk * 34;
    const uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    __half dh;
    memcpy(&dh, &d_bits, 2);
    const float d = __half2float(dh);
    const int8_t q = (int8_t)bp[2 + j];
    const float v = fminf(fmaxf(d * (float)q, -65504.0f), 65504.0f);
    dst[idx] = __float2half(v);
}

__global__ void k_mmproj_bf16_to_f16(const __nv_bfloat16* __restrict__ src,
                                     __half* __restrict__ dst,
                                     int64_t n_elems, float scale) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const float v = fminf(fmaxf(__bfloat162float(src[idx]) * scale, -65504.0f), 65504.0f);
    dst[idx] = __float2half(v);
}

__global__ void k_mmproj_bf16_to_f16_inplace(uint16_t* __restrict__ buf, int64_t n_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    __nv_bfloat16 b;
    memcpy(&b, buf + idx, 2);
    const float v = fminf(fmaxf(__bfloat162float(b), -65504.0f), 65504.0f);
    __half h = __float2half(v);
    memcpy(buf + idx, &h, 2);
}

__global__ void k_mmproj_f16_to_bf16_inplace(uint16_t* __restrict__ buf, int64_t n_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    __half h;
    memcpy(&h, buf + idx, 2);
    __nv_bfloat16 b = __float2bfloat16(__half2float(h));
    memcpy(buf + idx, &b, 2);
}

__global__ void k_mmproj_rmsnorm_f32_inplace(float* __restrict__ x, const float* __restrict__ w,
                                             int N, int H, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    float* r = x + (int64_t)row * H;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float v = r[c];
        ss += v * v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(s_red[0] / (float)H + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) r[c] = r[c] * inv * w[c];
}

__global__ void k_mmproj_rmsnorm_f32_to_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                             __nv_bfloat16* __restrict__ out, int N, int H, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const float* r = x + (int64_t)row * H;
    __nv_bfloat16* o = out + (int64_t)row * H;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float v = r[c];
        ss += v * v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(s_red[0] / (float)H + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) o[c] = __float2bfloat16(r[c] * inv * w[c]);
}

__global__ void k_mmproj_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int64_t n_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const float v = fminf(fmaxf(src[idx], -65504.0f), 65504.0f);
    dst[idx] = __float2half(v);
}

__global__ void k_mmproj_rope_transpose_tile_bf16_to_f16(const __nv_bfloat16* __restrict__ in,
                                                         const float* __restrict__ rcos,
                                                         const float* __restrict__ rsin,
                                                         __half* __restrict__ out_h,
                                                         int tok0, int rows, int N,
                                                         int n_heads, int hd, int apply_rope) {
    const int half = hd >> 1;
    const int64_t total = (int64_t)rows * n_heads * half;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p = (int)(idx % half);
    const int64_t tmp = idx / half;
    const int h = (int)(tmp % n_heads);
    const int r = (int)(tmp / n_heads);
    const int tok = tok0 + r;
    const int64_t in_off = ((int64_t)r * n_heads + h) * hd + (p << 1);
    const float x0 = __bfloat162float(in[in_off]);
    const float x1 = __bfloat162float(in[in_off + 1]);
    float y0 = x0, y1 = x1;
    if (apply_rope) {
        const int64_t roff = (int64_t)tok * hd + (p << 1);
        const float c = rcos[roff];
        const float s = rsin[roff];
        y0 = x0 * c - x1 * s;
        y1 = x0 * s + x1 * c;
    }
    const int64_t out_off = ((int64_t)h * N + tok) * hd + (p << 1);
    out_h[out_off]     = __float2half(fminf(fmaxf(y0, -65504.0f), 65504.0f));
    out_h[out_off + 1] = __float2half(fminf(fmaxf(y1, -65504.0f), 65504.0f));
}

__global__ void k_mmproj_untranspose_head_tile_f32_to_bf16(const float* __restrict__ oh_tile,
                                                           __nv_bfloat16* __restrict__ out,
                                                           int q0, int qt, int h,
                                                           int n_heads, int hd) {
    const int64_t total = (int64_t)qt * hd;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % hd);
    const int r = (int)(idx / hd);
    const int tok = q0 + r;
    out[((int64_t)tok * n_heads + h) * hd + d] = __float2bfloat16(oh_tile[idx]);
}

__global__ void k_mmproj_add_bf16_to_f32(float* __restrict__ x, const __nv_bfloat16* __restrict__ delta, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += __bfloat162float(delta[i]);
}

__global__ void k_mmproj_add_f32_to_f32(float* __restrict__ x, const float* __restrict__ delta, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += delta[i];
}

__global__ void k_mmproj_silu_mul_bf16(const __nv_bfloat16* __restrict__ gate,
                                       const __nv_bfloat16* __restrict__ up,
                                       __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        out[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
}

__global__ void k_mmproj_silu_mul_inplace_bf16(__nv_bfloat16* __restrict__ gate_inout,
                                               const __nv_bfloat16* __restrict__ up,
                                               int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __bfloat162float(gate_inout[i]);
        const float u = __bfloat162float(up[i]);
        gate_inout[i] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
}

__global__ void k_mmproj_spatial_merge_f32_to_bf16(const float* __restrict__ x,
                                                   __nv_bfloat16* __restrict__ cat,
                                                   int mh, int mw, int nw, int H, int sm) {
    const int sm2 = sm * sm;
    const int merge_in_dim = sm2 * H;
    const int64_t total = (int64_t)mh * mw * merge_in_dim;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t m_idx = idx / merge_in_dim;
    const int k = (int)(idx % merge_in_dim);
    const int my = (int)(m_idx / mw);
    const int mx = (int)(m_idx % mw);
    const int c = k / sm2;
    const int rem = k % sm2;
    const int dy = rem / sm;
    const int dx = rem % sm;
    cat[idx] = __float2bfloat16(x[(int64_t)((my * sm + dy) * nw + (mx * sm + dx)) * H + c]);
}

__global__ void k_mmproj_gelu_inplace_bf16(__nv_bfloat16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    // Fast header-only inspection (~0.05ms): hashes raw image file bytes and computes the exact
    // projected vision token count without decoding pixels or running the ViT encoder.
    bool inspect_image_file(const std::string& path, int& out_tokens, uint64_t& out_hash,
                            std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) { err = "failed to open image file: " + path; return false; }
        std::vector<uint8_t> raw;
        uint8_t buf[65536];
        uint64_t h = 14695981039346656037ULL;
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) {
            for (size_t i = 0; i < n; ++i) {
                h ^= buf[i];
                h *= 1099511628211ULL;
            }
            raw.insert(raw.end(), buf, buf + n);
        }
        std::fclose(fp);
        if (raw.empty()) { err = "empty image file: " + path; return false; }
        int w = 0, h_px = 0, ch = 0;
        if (!stbi_info_from_memory(raw.data(), (int)raw.size(), &w, &h_px, &ch) || w <= 0 || h_px <= 0) {
            err = "failed to inspect image file: " + path;
            return false;
        }
        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        const double ratio = std::max(1.0, (double)std::max(w, h_px) / (double)cfg_.image_size);
        auto align_up = [&](int v_in) {
            int v = std::max(1, (int)std::nearbyint((double)v_in / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(w), dst_h = align_up(h_px);
        const int nw = dst_w / cfg_.patch_size;
        const int nh = dst_h / cfg_.patch_size;
        const int mw = nw / cfg_.spatial_merge_size;
        const int mh = nh / cfg_.spatial_merge_size;
        const int M = mh * mw;
        const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
        out_tokens = has_brk ? (M + std::max(0, mh - 1)) : M;
        const uint64_t gvals[4] = {(uint64_t)w, (uint64_t)h_px, (uint64_t)cfg_.image_size, (uint64_t)out_tokens};
        const uint8_t* gp = reinterpret_cast<const uint8_t*>(gvals);
        for (size_t i = 0; i < sizeof(gvals); ++i) {
            h ^= gp[i];
            h *= 1099511628211ULL;
        }
        out_hash = h;
        return true;
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }
        const auto t_enc0 = std::chrono::steady_clock::now();

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA/HIP device and cuBLAS/hipBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }
        const int sm = cfg_.spatial_merge_size;
        const int mh = nh / sm;
        const int mw = nw / sm;
        const int M = mh * mw;
        const int merge_in_dim = sm * sm * H;
        const int patch_elems = 3 * ps * ps;
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        const size_t max_w_elems = std::max({
            (size_t)H * (size_t)std::max(H, F),
            (size_t)H * (size_t)merge_in_dim,
            (size_t)std::max(H, cfg_.projection_dim) * (size_t)cfg_.projection_dim,
            (size_t)H * (size_t)patch_elems,
        });
        const size_t max_w_bytes = std::max(
            max_w_elems * elem_sz,
            (size_t)H * (size_t)patch_elems * sizeof(float));
        const size_t max_w_raw_bytes = ((max_w_elems + 31u) / 32u) * 34u;

#if defined(__CUDACC__) || defined(__HIPCC__)
        // Fast tiled GPU-resident path (BF16-TC on sm_80+/CDNA/RDNA3+; FP16-TC on RDNA2 gfx10xx).
        // Tiled Q_TILE=256 FP16 attention + tiled FFN keep peak temp VRAM <= ~365 MiB even at max 1540x1540 (N=12100),
        // fitting cleanly inside --vram-reserve-gb 0.5; falls back to low-VRAM streaming path if VRAM is still tight.
        if (use_bf16_tc) {
#if defined(STRATA_USE_HIP)
            const bool use_fp16_gemm = (cc_major == 10);
#else
            const bool use_fp16_gemm = false;
#endif
            const int Q_TILE   = std::min(N, 512);
            const int ROW_TILE = std::min(std::max(N, M), 1024);
            const size_t x_bytes = (size_t)N * H * sizeof(float);
            const size_t hnorm_bytes = std::max({
                (size_t)N * (size_t)H * 2u,
                (size_t)M * (size_t)std::max(merge_in_dim, cfg_.projection_dim) * 2u,
            });
            const size_t work_bytes = std::max({
                (size_t)3 * (size_t)N * (size_t)H * sizeof(__half),      // d_qh + d_kh + d_vh in FP16
                (size_t)N * (size_t)F * 2u,                              // full d_gate_full (same size as 3*N*H when F=3*H!)
                (size_t)N * (size_t)patch_elems * sizeof(float),         // patch_conv input
                (size_t)M * (size_t)std::max(H, cfg_.projection_dim) * 2u,
            });
            const size_t scores_bytes = std::max({
                (size_t)Q_TILE * (size_t)N * sizeof(float),
                (size_t)ROW_TILE * (size_t)F * 2u,                       // also serves as d_up_tile (12 MiB) & d_qkv_tile & d_res_tile!
                (size_t)ROW_TILE * (size_t)H * sizeof(float),
            });
            const size_t scores_f16_bytes = (size_t)Q_TILE * (size_t)N * sizeof(__half);
            const size_t oh_tile_bytes = (size_t)Q_TILE * (size_t)hd * sizeof(float);
            const size_t in_f16_bytes = (size_t)ROW_TILE * (size_t)std::max({H, F, merge_in_dim, cfg_.projection_dim}) * sizeof(__half);
            const size_t rope_bytes = (size_t)N * hd * sizeof(float);

            void* d_w = nullptr;
            uint8_t* d_w_raw = nullptr;
            __half* d_in_f16 = nullptr;
            float* d_x = nullptr;
            __nv_bfloat16* d_hnorm = nullptr;
            void* d_work = nullptr;
            float* d_scores = nullptr;
            __half* d_scores_f16 = nullptr;
            float* d_oh_tile = nullptr;
            float* d_ln = nullptr;
            float* d_rcos = nullptr;
            float* d_rsin = nullptr;
            uint8_t* h_w_pin = nullptr;
            const size_t h_pin_bytes = std::max(max_w_raw_bytes, max_w_bytes);

            auto cleanup_gpu = [&](bool destroy_cublas) {
                if (h_w_pin) cudaFreeHost(h_w_pin);
                if (d_in_f16) cudaFree(d_in_f16);
                if (d_w) cudaFree(d_w);
                if (d_w_raw) cudaFree(d_w_raw);
                if (d_x) cudaFree(d_x);
                if (d_hnorm) cudaFree(d_hnorm);
                if (d_work) cudaFree(d_work);
                if (d_scores) cudaFree(d_scores);
                if (d_scores_f16) cudaFree(d_scores_f16);
                if (d_oh_tile) cudaFree(d_oh_tile);
                if (d_ln) cudaFree(d_ln);
                if (d_rcos) cudaFree(d_rcos);
                if (d_rsin) cudaFree(d_rsin);
                h_w_pin = nullptr; d_in_f16 = nullptr; d_w = nullptr; d_w_raw = nullptr;
                d_x = nullptr; d_hnorm = nullptr; d_work = nullptr; d_scores = nullptr;
                d_scores_f16 = nullptr; d_oh_tile = nullptr; d_ln = nullptr; d_rcos = nullptr; d_rsin = nullptr;
                if (destroy_cublas && cublas) { cublasDestroy(cublas); cublas = nullptr; }
            };

            const bool gpu_alloc_ok =
                cudaMalloc(&d_w, max_w_bytes) == cudaSuccess &&
                cudaMalloc(&d_w_raw, max_w_raw_bytes) == cudaSuccess &&
                (!use_fp16_gemm || cudaMalloc(&d_in_f16, in_f16_bytes) == cudaSuccess) &&
                cudaMalloc(&d_x, x_bytes) == cudaSuccess &&
                cudaMalloc(&d_hnorm, hnorm_bytes) == cudaSuccess &&
                cudaMalloc(&d_work, work_bytes) == cudaSuccess &&
                cudaMalloc(&d_scores, scores_bytes) == cudaSuccess &&
                cudaMalloc(&d_scores_f16, scores_f16_bytes) == cudaSuccess &&
                cudaMalloc(&d_oh_tile, oh_tile_bytes) == cudaSuccess &&
                cudaMalloc(&d_ln, (size_t)H * sizeof(float)) == cudaSuccess &&
                cudaMalloc(&d_rcos, rope_bytes) == cudaSuccess &&
                cudaMalloc(&d_rsin, rope_bytes) == cudaSuccess;

            if (!gpu_alloc_ok) {
                (void)cudaGetLastError();
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const size_t need_b = max_w_bytes + max_w_raw_bytes + (use_fp16_gemm ? in_f16_bytes : 0u) +
                                      x_bytes + hnorm_bytes + work_bytes + scores_bytes + scores_f16_bytes +
                                      oh_tile_bytes + (size_t)H * 4u + 2u * rope_bytes;
                std::fprintf(stderr, "[mmproj] GPU-resident alloc failed (%dx%d N=%d need=%.0f MiB free=%.0f MiB); falling back to low-VRAM path\n",
                             dst_w, dst_h, N, (double)need_b / (1024.0 * 1024.0), (double)fb / (1024.0 * 1024.0));
                cleanup_gpu(false);
            } else {
                // Optional pinned host staging for max-speed PCIe H2D weight streaming (falls back to pageable vector if needed)
                if (cudaMallocHost(&h_w_pin, h_pin_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    h_w_pin = nullptr;
                }
                std::vector<uint8_t> raw_w_fallback;
                std::vector<float> wf;
                std::vector<uint16_t> wb;

                cudaMemcpy(d_rcos, rope_cos.data(), rope_bytes, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rsin, rope_sin.data(), rope_bytes, cudaMemcpyHostToDevice);

                // 1. Patch embedding conv2d on GPU via exact FP32 SGEMM -> d_x [N, H]
                {
                    std::vector<float> patches((size_t)N * patch_elems);
                    for (int py = 0; py < nh; ++py) {
                        for (int px = 0; px < nw; ++px) {
                            float* dst_p = patches.data() + (size_t)(py * nw + px) * patch_elems;
                            for (int c = 0; c < 3; ++c) {
                                for (int ky = 0; ky < ps; ++ky) {
                                    const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                                    std::memcpy(dst_p + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
                                }
                            }
                        }
                    }
                    cudaMemcpy(d_w, patch_embd_.data(), (size_t)H * patch_elems * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_work, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice);
                    float alpha = 1.0f, beta = 0.0f;
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     H, N, patch_elems, &alpha,
                                                     d_w, CUDA_R_32F, patch_elems,
                                                     d_work, CUDA_R_32F, patch_elems, &beta,
                                                     d_x, CUDA_R_32F, H,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        cleanup_gpu(true);
                        err = "mmproj patch_conv cublasGemmEx failed";
                        return false;
                    }
                }
                cudaMemcpy(d_ln, pre_ln_.data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
                k_mmproj_rmsnorm_f32_inplace<<<N, 256>>>(d_x, d_ln, N, H, cfg_.norm_eps);

                auto load_linear_w = [&](const std::string& tname, int in_d, int out_d) -> bool {
                    const size_t w_elems = (size_t)out_d * (size_t)in_d;
                    const GgufTensorInfo* ti = gguf_.find(tname);
                    if (!ti) { err = "missing GGUF tensor: " + tname; return false; }
                    uint8_t* h_stage = h_w_pin;
                    if (ti->qtype == NcQuantType::Q8_0 && (w_elems & 31u) == 0 && ti->nbytes == (w_elems / 32u) * 34u) {
                        if (!h_stage) { raw_w_fallback.resize(ti->nbytes); h_stage = raw_w_fallback.data(); }
                        if (!gguf_.read_tensor(tname, h_stage, ti->nbytes, err)) return false;
                        cudaMemcpy(d_w_raw, h_stage, ti->nbytes, cudaMemcpyHostToDevice);
                        const int64_t blocks = ((int64_t)w_elems + 255) / 256;
                        if (use_fp16_gemm) {
                            k_mmproj_deq_q8_0_to_f16<<<(unsigned int)blocks, 256>>>(
                                d_w_raw, reinterpret_cast<__half*>(d_w), (int64_t)w_elems);
                        } else {
                            k_mmproj_deq_q8_0_to_bf16<<<(unsigned int)blocks, 256>>>(
                                d_w_raw, reinterpret_cast<__nv_bfloat16*>(d_w), (int64_t)w_elems);
                        }
                    } else if (ti->qtype == NcQuantType::BF16 && ti->nbytes == w_elems * 2u) {
                        if (!h_stage) { raw_w_fallback.resize(ti->nbytes); h_stage = raw_w_fallback.data(); }
                        if (!gguf_.read_tensor(tname, h_stage, ti->nbytes, err)) return false;
                        cudaMemcpy(d_w, h_stage, ti->nbytes, cudaMemcpyHostToDevice);
                        if (use_fp16_gemm) {
                            const int64_t blocks = ((int64_t)w_elems + 255) / 256;
                            k_mmproj_bf16_to_f16_inplace<<<(unsigned int)blocks, 256>>>(
                                reinterpret_cast<uint16_t*>(d_w), (int64_t)w_elems);
                        }
                    } else {
                        if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
                        if (wf.size() != w_elems) { err = "mmproj linear dim mismatch for " + tname; return false; }
                        wb.resize(w_elems);
                        for (size_t i = 0; i < w_elems; ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                        cudaMemcpy(d_w, wb.data(), w_elems * 2u, cudaMemcpyHostToDevice);
                        if (use_fp16_gemm) {
                            const int64_t blocks = ((int64_t)w_elems + 255) / 256;
                            k_mmproj_bf16_to_f16_inplace<<<(unsigned int)blocks, 256>>>(
                                reinterpret_cast<uint16_t*>(d_w), (int64_t)w_elems);
                        }
                    }
                    return true;
                };

                auto run_loaded_linear = [&](const std::string& tname, const __nv_bfloat16* d_in, int rows,
                                             int in_d, int out_d, __nv_bfloat16* d_out,
                                             float in_scale = 1.0f, float* d_out_f32 = nullptr) -> bool {
                    float alpha = use_fp16_gemm ? (1.0f / in_scale) : 1.0f;
                    float beta = 0.0f;
                    for (int r0 = 0; r0 < rows; r0 += ROW_TILE) {
                        const int rt = std::min(ROW_TILE, rows - r0);
                        const __nv_bfloat16* in_p = d_in + (size_t)r0 * in_d;
                        __nv_bfloat16* out_b = d_out ? (d_out + (size_t)r0 * out_d) : nullptr;
                        float* out_f = d_out_f32 ? (d_out_f32 + (size_t)r0 * out_d) : nullptr;
                        cublasStatus_t st;
                        if (use_fp16_gemm) {
                            const int64_t in_elems  = (int64_t)rt * in_d;
                            const int64_t out_elems = (int64_t)rt * out_d;
                            k_mmproj_bf16_to_f16<<<(unsigned int)((in_elems + 255) / 256), 256>>>(in_p, d_in_f16, in_elems, in_scale);
                            if (out_f != nullptr) {
                                st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                  out_d, rt, in_d, &alpha,
                                                  d_w, CUDA_R_16F, in_d,
                                                  d_in_f16, CUDA_R_16F, in_d, &beta,
                                                  out_f, CUDA_R_32F, out_d,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            } else {
                                st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                  out_d, rt, in_d, &alpha,
                                                  d_w, CUDA_R_16F, in_d,
                                                  d_in_f16, CUDA_R_16F, in_d, &beta,
                                                  out_b, CUDA_R_16F, out_d,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                                if (st == CUBLAS_STATUS_SUCCESS) {
                                    k_mmproj_f16_to_bf16_inplace<<<(unsigned int)((out_elems + 255) / 256), 256>>>(
                                        reinterpret_cast<uint16_t*>(out_b), out_elems);
                                }
                            }
                        } else {
                            if (out_f != nullptr) {
                                st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                  out_d, rt, in_d, &alpha,
                                                  d_w, CUDA_R_16BF, in_d,
                                                  in_p, CUDA_R_16BF, in_d, &beta,
                                                  out_f, CUDA_R_32F, out_d,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            } else {
                                st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                  out_d, rt, in_d, &alpha,
                                                  d_w, CUDA_R_16BF, in_d,
                                                  in_p, CUDA_R_16BF, in_d, &beta,
                                                  out_b, CUDA_R_16BF, out_d,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            }
                        }
                        if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed on " + tname; return false; }
                    }
                    return true;
                };

                auto gpu_linear_dev = [&](const std::string& tname, const __nv_bfloat16* d_in, int rows, int in_d, int out_d,
                                          __nv_bfloat16* d_out, float in_scale = 1.0f, float* d_out_f32 = nullptr) -> bool {
                    if (!load_linear_w(tname, in_d, out_d)) return false;
                    return run_loaded_linear(tname, d_in, rows, in_d, out_d, d_out, in_scale, d_out_f32);
                };

                __half* d_qh = reinterpret_cast<__half*>(d_work);
                __half* d_kh = d_qh + (size_t)N * H;
                __half* d_vh = d_kh + (size_t)N * H;
                __nv_bfloat16* d_qkv_tile = reinterpret_cast<__nv_bfloat16*>(d_scores); // free during Q/K/V and attn_out!
                __nv_bfloat16* d_up_tile  = reinterpret_cast<__nv_bfloat16*>(d_scores); // ROW_TILE * F * 2 bytes (free during FFN!)
                float* d_res_tile = d_scores;                                          // ROW_TILE * H * 4 bytes

                __nv_bfloat16* d_gate_full = reinterpret_cast<__nv_bfloat16*>(d_work); // N * F * 2 bytes (aliases d_qh/kh/vh!)

                const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);

                auto project_qkv_tiled = [&](const std::string& tname, __half* dst_h, int apply_rope) -> bool {
                    if (!load_linear_w(tname, H, H)) return false;
                    for (int r0 = 0; r0 < N; r0 += ROW_TILE) {
                        const int rt = std::min(ROW_TILE, N - r0);
                        if (!run_loaded_linear(tname, d_hnorm + (size_t)r0 * H, rt, H, H, d_qkv_tile)) return false;
                        const unsigned int bp = (unsigned int)(((int64_t)rt * n_heads * (hd >> 1) + 255) / 256);
                        k_mmproj_rope_transpose_tile_bf16_to_f16<<<bp, 256>>>(
                            d_qkv_tile, d_rcos, d_rsin, dst_h, r0, rt, N, n_heads, hd, apply_rope);
                    }
                    return true;
                };

                bool ok = true;
                for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
                    const std::string bp = "v.blk." + std::to_string(bi);
                    cudaMemcpy(d_ln, ln1_[(size_t)bi].data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
                    k_mmproj_rmsnorm_f32_to_bf16<<<N, 256>>>(d_x, d_ln, d_hnorm, N, H, cfg_.norm_eps);

                    // Q, K, V -> 2D RoPE + transpose -> FP16 [n_heads, N, hd] (weight loaded once, zero extra full buffer!)
                    ok = project_qkv_tiled(bp + ".attn_q.weight", d_qh, 1) &&
                         project_qkv_tiled(bp + ".attn_k.weight", d_kh, 1) &&
                         project_qkv_tiled(bp + ".attn_v.weight", d_vh, 0);
                    if (!ok) break;

                    // Tiled bidirectional multi-head attention (Q_TILE=256, FP16xFP16->FP32 -> directly untransposed into d_hnorm!)
                    float alpha = 1.0f, beta = 0.0f;
                    for (int h = 0; h < n_heads; ++h) {
                        const size_t hoff = (size_t)h * N * hd;
                        const __half* kh = d_kh + hoff;
                        const __half* vh = d_vh + hoff;
                        for (int q0 = 0; q0 < N; q0 += Q_TILE) {
                            const int qt = std::min(Q_TILE, N - q0);
                            const __half* qh = d_qh + hoff + (size_t)q0 * hd;
                            cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                             N, qt, hd, &alpha,
                                                             kh, CUDA_R_16F, hd,
                                                             qh, CUDA_R_16F, hd, &beta,
                                                             d_scores, CUDA_R_32F, N,
                                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj attn QK cublasGemmEx failed"; ok = false; break; }
                            k_mmproj_softmax_rows<<<qt, 256>>>(d_scores, N, inv_sqrt_d);
                            k_mmproj_f32_to_f16<<<(unsigned int)(((int64_t)qt * N + 255) / 256), 256>>>(
                                d_scores, d_scores_f16, (int64_t)qt * N);
                            st = cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                              hd, qt, N, &alpha,
                                              vh, CUDA_R_16F, hd,
                                              d_scores_f16, CUDA_R_16F, N, &beta,
                                              d_oh_tile, CUDA_R_32F, hd,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj attn PV cublasGemmEx failed"; ok = false; break; }
                            k_mmproj_untranspose_head_tile_f32_to_bf16<<<(unsigned int)(((int64_t)qt * hd + 255) / 256), 256>>>(
                                d_oh_tile, d_hnorm, q0, qt, h, n_heads, hd);
                        }
                        if (!ok) break;
                    }
                    if (!ok) break;

                    // attn_out -> FP32 tile -> residual add into d_x (weight loaded once!)
                    if (!load_linear_w(bp + ".attn_out.weight", H, H)) { ok = false; break; }
                    for (int r0 = 0; r0 < N; r0 += ROW_TILE) {
                        const int rt = std::min(ROW_TILE, N - r0);
                        if (!run_loaded_linear(bp + ".attn_out.weight", d_hnorm + (size_t)r0 * H, rt, H, H, nullptr, 1.0f, d_res_tile)) {
                            ok = false; break;
                        }
                        k_mmproj_add_f32_to_f32<<<(unsigned int)(((int64_t)rt * H + 255) / 256), 256>>>(
                            d_x + (size_t)r0 * H, d_res_tile, (int64_t)rt * H);
                    }
                    if (!ok) break;

                    // Zero-redundancy tiled FFN (each weight loaded ONCE per block!):
                    //   1) ffn_gate (all N rows -> d_gate_full [N, F])
                    //   2) ffn_up   (ROW_TILE -> d_up_tile -> in-place SiLU(gate)*up into d_gate_full)
                    //   3) ffn_down (ROW_TILE -> scaled 1/64 FP16->FP32 into d_res_tile -> residual add into d_x)
                    cudaMemcpy(d_ln, ln2_[(size_t)bi].data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
                    k_mmproj_rmsnorm_f32_to_bf16<<<N, 256>>>(d_x, d_ln, d_hnorm, N, H, cfg_.norm_eps);

                    if (!gpu_linear_dev(bp + ".ffn_gate.weight", d_hnorm, N, H, F, d_gate_full)) { ok = false; break; }

                    if (!load_linear_w(bp + ".ffn_up.weight", H, F)) { ok = false; break; }
                    for (int r0 = 0; r0 < N; r0 += ROW_TILE) {
                        const int rt = std::min(ROW_TILE, N - r0);
                        if (!run_loaded_linear(bp + ".ffn_up.weight", d_hnorm + (size_t)r0 * H, rt, H, F, d_up_tile)) {
                            ok = false; break;
                        }
                        k_mmproj_silu_mul_inplace_bf16<<<(unsigned int)(((int64_t)rt * F + 255) / 256), 256>>>(
                            d_gate_full + (size_t)r0 * F, d_up_tile, (int64_t)rt * F);
                    }
                    if (!ok) break;

                    if (!load_linear_w(bp + ".ffn_down.weight", F, H)) { ok = false; break; }
                    for (int r0 = 0; r0 < N; r0 += ROW_TILE) {
                        const int rt = std::min(ROW_TILE, N - r0);
                        if (!run_loaded_linear(bp + ".ffn_down.weight", d_gate_full + (size_t)r0 * F, rt, F, H,
                                               nullptr, 1.0f / 64.0f, d_res_tile)) {
                            ok = false; break;
                        }
                        k_mmproj_add_f32_to_f32<<<(unsigned int)(((int64_t)rt * H + 255) / 256), 256>>>(
                            d_x + (size_t)r0 * H, d_res_tile, (int64_t)rt * H);
                    }
                }

                if (ok) {
                    cudaMemcpy(d_ln, mm_input_norm_.data(), (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
                    k_mmproj_rmsnorm_f32_inplace<<<N, 256>>>(d_x, d_ln, N, H, cfg_.norm_eps);
                    const unsigned int blk_merge = (unsigned int)(((int64_t)M * merge_in_dim + 255) / 256);
                    k_mmproj_spatial_merge_f32_to_bf16<<<blk_merge, 256>>>(d_x, d_hnorm, mh, mw, nw, H, sm);

                    __nv_bfloat16* d_merged = reinterpret_cast<__nv_bfloat16*>(d_work);
                    ok = gpu_linear_dev("mm.patch_merger.weight", d_hnorm, M, merge_in_dim, H, d_merged);
                    if (ok) ok = gpu_linear_dev("mm.1.weight", d_merged, M, H, cfg_.projection_dim, d_hnorm);
                    if (ok) {
                        const unsigned int blk_p1 = (unsigned int)(((int64_t)M * cfg_.projection_dim + 255) / 256);
                        k_mmproj_gelu_inplace_bf16<<<blk_p1, 256>>>(d_hnorm, (int64_t)M * cfg_.projection_dim);
                        ok = gpu_linear_dev("mm.2.weight", d_hnorm, M, cfg_.projection_dim, cfg_.projection_dim, d_merged);
                    }
                    if (ok) {
                        std::vector<uint16_t> p2_bf16((size_t)M * cfg_.projection_dim);
                        cudaMemcpy(p2_bf16.data(), d_merged, p2_bf16.size() * 2u, cudaMemcpyDeviceToHost);

                        const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                        std::vector<uint16_t> brk_bf16;
                        if (has_brk) {
                            brk_bf16.resize((size_t)cfg_.projection_dim);
                            for (int d = 0; d < cfg_.projection_dim; ++d) brk_bf16[(size_t)d] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                        out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                        out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                        size_t wpos = 0;
                        for (int my = 0; my < mh; ++my) {
                            std::memcpy(&out_bf16[wpos], &p2_bf16[(size_t)(my * mw) * cfg_.projection_dim],
                                        (size_t)mw * cfg_.projection_dim * 2u);
                            wpos += (size_t)mw * cfg_.projection_dim;
                            if (has_brk && my + 1 < mh) {
                                std::memcpy(&out_bf16[wpos], brk_bf16.data(), (size_t)cfg_.projection_dim * 2u);
                                wpos += (size_t)cfg_.projection_dim;
                            }
                        }
                        double sum2 = 0.0; int nans = 0;
                        for (uint16_t b : p2_bf16) {
                            uint32_t u = (uint32_t)b << 16;
                            float v_i; std::memcpy(&v_i, &u, 4);
                            if (!std::isfinite(v_i)) nans++;
                            else sum2 += (double)v_i * v_i;
                        }
                        const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();
                        std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens in %.2fs (rms=%.4f, nans=%d)\n",
                                     dst_w, dst_h, nw, nh, out_tokens, enc_s, std::sqrt(sum2 / std::max<size_t>(1, p2_bf16.size())), nans);
                    }
                }
                cleanup_gpu(true);
                return ok;
            }
        }
#endif

        const size_t max_act_bytes = std::max({
            (size_t)N * (size_t)std::max(H, F) * elem_sz,
            (size_t)M * (size_t)std::max(merge_in_dim, cfg_.projection_dim) * elem_sz,
            (size_t)N * (size_t)std::max(H, patch_elems) * sizeof(float),
        });
        void* d_w = nullptr;
        uint8_t* d_w_raw = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_bytes) != cudaSuccess ||
            cudaMalloc(&d_w_raw, max_w_raw_bytes) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_bytes) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_bytes) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_w_raw) cudaFree(d_w_raw);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        // Patch embedding conv2d on GPU via exact FP32 SGEMM: [N, patch_elems] @ [H, patch_elems]^T -> [N, H]
        std::vector<float> x((size_t)N * H, 0.0f);
        {
            std::vector<float> patches((size_t)N * patch_elems);
            for (int py = 0; py < nh; ++py) {
                for (int px = 0; px < nw; ++px) {
                    float* dst_p = patches.data() + (size_t)(py * nw + px) * patch_elems;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            std::memcpy(dst_p + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
                        }
                    }
                }
            }
            cudaMemcpy(d_w, patch_embd_.data(), (size_t)H * patch_elems * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_a, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice);
            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                             H, N, patch_elems, &alpha,
                                             d_w, CUDA_R_32F, patch_elems,
                                             d_a, CUDA_R_32F, patch_elems, &beta,
                                             d_b, CUDA_R_32F, H,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                cudaFree(d_w); cudaFree(d_w_raw); cudaFree(d_a); cudaFree(d_b);
                cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_oh); cudaFree(d_scores);
                cublasDestroy(cublas);
                err = "mmproj patch_conv cublasGemmEx failed";
                return false;
            }
            cudaMemcpy(x.data(), d_b, x.size() * sizeof(float), cudaMemcpyDeviceToHost);
        }
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        const int n_cpu = std::min(12, std::max(1, (int)std::thread::hardware_concurrency()));
        auto par_for = [&](size_t count, auto&& fn) {
            if (n_cpu <= 1 || count < 131072u) {
                fn((size_t)0, count);
                return;
            }
            const int nt = (int)std::min<size_t>((size_t)n_cpu, (count + 65535u) / 65536u);
            std::vector<std::thread> ths;
            ths.reserve((size_t)nt);
            for (int ti = 0; ti < nt; ++ti) {
                const size_t i0 = (count * (size_t)ti) / (size_t)nt;
                const size_t i1 = (count * (size_t)(ti + 1)) / (size_t)nt;
                ths.emplace_back([&, i0, i1]() { fn(i0, i1); });
            }
            for (auto& th : ths) th.join();
        };

        // Reusable host staging buffers (avoid 200+ repeated multi-MB mmap/munmap page-fault cycles per image)
        std::vector<uint8_t> raw_w;
        std::vector<float> wf;
        std::vector<uint16_t> wb, ab, bb;

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            const size_t w_elems = (size_t)out_d * (size_t)in_d;
            const GgufTensorInfo* ti = gguf_.find(tname);
            if (!ti) { err = "missing GGUF tensor: " + tname; return false; }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
#if defined(__CUDACC__) || defined(__HIPCC__)
                if (ti->qtype == NcQuantType::Q8_0 && (w_elems & 31u) == 0 && ti->nbytes == (w_elems / 32u) * 34u) {
                    raw_w.resize(ti->nbytes);
                    if (!gguf_.read_tensor(tname, raw_w.data(), ti->nbytes, err)) return false;
                    cudaMemcpy(d_w_raw, raw_w.data(), ti->nbytes, cudaMemcpyHostToDevice);
                    const int64_t blocks = ((int64_t)w_elems + 255) / 256;
                    k_mmproj_deq_q8_0_to_bf16<<<(unsigned int)blocks, 256>>>(
                        d_w_raw, reinterpret_cast<__nv_bfloat16*>(d_w), (int64_t)w_elems);
                } else
#endif
                if (ti->qtype == NcQuantType::BF16 && ti->nbytes == w_elems * 2u) {
                    raw_w.resize(ti->nbytes);
                    if (!gguf_.read_tensor(tname, raw_w.data(), ti->nbytes, err)) return false;
                    cudaMemcpy(d_w, raw_w.data(), ti->nbytes, cudaMemcpyHostToDevice);
                } else {
                    if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
                    if (wf.size() != w_elems) {
                        err = "mmproj linear dim mismatch for " + tname;
                        return false;
                    }
                    wb.resize(w_elems);
                    for (size_t i = 0; i < w_elems; ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                    cudaMemcpy(d_w, wb.data(), w_elems * 2u, cudaMemcpyHostToDevice);
                }
                const size_t a_elems = (size_t)rows * (size_t)in_d;
                const size_t b_elems = (size_t)rows * (size_t)out_d;
                ab.resize(a_elems);
                bb.resize(b_elems);
                par_for(a_elems, [&](size_t i0, size_t i1) {
                    for (size_t i = i0; i < i1; ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                });
                cudaMemcpy(d_a, ab.data(), a_elems * 2u, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpy(bb.data(), d_b, b_elems * 2u, cudaMemcpyDeviceToHost);
                out.resize(b_elems);
                par_for(b_elems, [&](size_t i0, size_t i1) {
                    for (size_t i = i0; i < i1; ++i) {
                        uint32_t u = (uint32_t)bb[i] << 16;
                        std::memcpy(&out[i], &u, 4);
                    }
                });
            } else {
                if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
                if (wf.size() != w_elems) {
                    err = "mmproj linear dim mismatch for " + tname;
                    return false;
                }
                cudaMemcpy(d_w, wf.data(), w_elems * 4u, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4u, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpy(out.data(), d_b, out.size() * 4u, cudaMemcpyDeviceToHost);
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA/HIP softmax)
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                }
            }
            cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const size_t hoff = (size_t)h * N * hd;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, N, hd, &alpha,
                             d_kh + hoff, CUDA_R_32F, hd,
                             d_qh + hoff, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#if defined(__CUDACC__) || defined(__HIPCC__)
                k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
#else
                std::vector<float> h_sc((size_t)N * N);
                cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < N; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, N, N, &alpha,
                             d_vh + hoff, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh + hoff, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            par_for(ff_in.size(), [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    float g = gate[i];
                    ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
            });
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            std::vector<float> cat_all((size_t)M * merge_in_dim);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* cat = cat_all.data() + (size_t)(my * mw + mx) * merge_in_dim;
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                }
            }
            std::vector<float> merged;
            ok = gpu_linear("mm.patch_merger.weight", cat_all, M, merge_in_dim, H, merged);

            std::vector<float> p1, p2;
            if (ok) {
                ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            }
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens in %.2fs (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, enc_s, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        cudaFree(d_w);
        cudaFree(d_w_raw);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

private:
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
