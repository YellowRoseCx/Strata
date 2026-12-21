// engine/src/nemochonk/nc_kv_disk.hpp - Opt-in Linux io_uring + O_DIRECT sparse K/V disk store for DSA layers.
//
// Stores quantized/BF16/FP16 K+V rows packed into 4 KiB sectors inside an immediately-unlinked file in
// `--kv-disk-dir` (zero OS page cache pollution -> VmSwap stays 0 kB; zero orphan files even on crash).
//   - BF16 / FP16 (kv_row_b = 512 B, K+V = 1024 B): 4 tokens / 4 KiB page (100% dense)
//   - Q8_0        (kv_row_b = 272 B, K+V =  544 B): 7 tokens / 4 KiB page (93.0% dense)
//   - Q4_0        (kv_row_b = 144 B, K+V =  288 B): 14 tokens / 4 KiB page (98.4% dense)
#pragma once

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

class NcKvDiskStore {
public:
    static constexpr size_t kPageBytes      = 4096;
    static constexpr size_t kWriteBufPages  = 512;   // 2 MiB aligned sequential write buffer
    static constexpr size_t kReadBatchPages = 2048;  // 8 MiB aligned batched io_uring read buffer
    static constexpr size_t kRamCacheMiB    = 256;   // Fixed 256 MiB host-RAM 4 KiB page cache (zero OS cache / swap)
    static constexpr size_t kRamCacheWays   = 4;     // 4-way set-associative true LRU
    static constexpr size_t kRamCachePages  = (kRamCacheMiB << 20) / kPageBytes;   // 65,536 pages
    static constexpr size_t kRamCacheSets   = kRamCachePages / kRamCacheWays;      // 16,384 sets
    static constexpr uint64_t kInvalidTag   = ~uint64_t(0);
    static constexpr uint32_t kRingEntries  = 256;
    static constexpr size_t kMaxInFlight    = 128;

    NcKvDiskStore() = default;
    ~NcKvDiskStore() { close(); }

    NcKvDiskStore(const NcKvDiskStore&) = delete;
    NcKvDiskStore& operator=(const NcKvDiskStore&) = delete;

    bool open(const std::string& dir, int n_layers, int max_ctx, size_t kv_row_bytes, std::string& err) {
        close();
        if (dir.empty() || n_layers <= 0 || max_ctx <= 0 || kv_row_bytes == 0) {
            err = "NcKvDiskStore: invalid open parameters";
            return false;
        }
        const size_t tok_bytes = kv_row_bytes * 2u;
        if (tok_bytes > kPageBytes) {
            err = "NcKvDiskStore: token K+V size exceeds 4 KiB sector";
            return false;
        }

        kv_row_b_        = kv_row_bytes;
        tok_bytes_       = tok_bytes;
        toks_per_page_   = (int)(kPageBytes / tok_bytes);
        n_layers_        = n_layers;
        max_ctx_         = max_ctx;
        pages_per_layer_ = (max_ctx + toks_per_page_ - 1) / toks_per_page_;
        dir_             = dir;

        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            err = "NcKvDiskStore: failed to create directory '" + dir + "': " + ec.message();
            return false;
        }

#if defined(__linux__)
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "nc_kv_%ld_%p.bin", (long)getpid(), (void*)this);
        const std::string fpath = (std::filesystem::path(dir) / name_buf).string();

        direct_io_ = true;
        fd_ = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600);
        if (fd_ < 0) {
            direct_io_ = false;
            fd_ = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
            if (fd_ < 0) {
                err = "NcKvDiskStore: open('" + fpath + "') failed: " + std::strerror(errno);
                return false;
            }
            std::fprintf(stderr, "[nc] WARNING: O_DIRECT unavailable in %s; falling back to buffered I/O\n",
                         dir.c_str());
        }
        // Unlink immediately so the OS reclaims 100% of disk blocks on exit or crash (zero orphan files).
        (void)::unlink(fpath.c_str());

        if (!alloc_aligned(write_buf_, kWriteBufPages * kPageBytes) ||
            !alloc_aligned(read_buf_, kReadBatchPages * kPageBytes)) {
            err = "NcKvDiskStore: posix_memalign failed for I/O staging buffers";
            close();
            return false;
        }
        // Fixed 256 MiB host-RAM 4 KiB page cache for hot sparse KV pages (strictly capped; zero OS page cache).
        if (alloc_aligned(ram_cache_buf_, kRamCachePages * kPageBytes)) {
            cache_sets_.resize(kRamCacheSets);
            cache_clear();
        } else {
            ram_cache_buf_ = nullptr;
            cache_sets_.clear();
        }

        layers_.resize((size_t)n_layers_);
        for (int l = 0; l < n_layers_; ++l) {
            if (!alloc_aligned(layers_[(size_t)l].tail_page, kPageBytes)) {
                err = "NcKvDiskStore: posix_memalign failed for layer tail page";
                close();
                return false;
            }
            std::memset(layers_[(size_t)l].tail_page, 0, kPageBytes);
            layers_[(size_t)l].tail_page_idx = -1;
            layers_[(size_t)l].tail_dirty = false;
            layers_[(size_t)l].page_on_disk.assign((size_t)((pages_per_layer_ + 7) / 8), 0u);
        }

        init_io_uring();
        reqs_.reserve(16384);
        uniq_pages_.reserve(16384);
        return true;
#else
        err = "NcKvDiskStore: --kv-disk-dir requires Linux";
        return false;
#endif
    }

    void close() {
#if defined(__linux__)
        destroy_io_uring();
        for (auto& l : layers_) {
            if (l.tail_page) { std::free(l.tail_page); l.tail_page = nullptr; }
            l.page_on_disk.clear();
            l.tail_page_idx = -1;
            l.tail_dirty = false;
        }
        layers_.clear();
        if (write_buf_)     { std::free(write_buf_);     write_buf_     = nullptr; }
        if (read_buf_)      { std::free(read_buf_);      read_buf_      = nullptr; }
        if (ram_cache_buf_) { std::free(ram_cache_buf_); ram_cache_buf_ = nullptr; }
        cache_sets_.clear();
        if (fd_ >= 0)       { ::close(fd_); fd_ = -1; }
#endif
        n_layers_ = 0;
        max_ctx_ = 0;
        pages_per_layer_ = 0;
    }

    void reset_all() {
        for (auto& l : layers_) {
            l.tail_page_idx = -1;
            l.tail_dirty = false;
            std::fill(l.page_on_disk.begin(), l.page_on_disk.end(), 0u);
        }
        cache_clear();
    }

    bool is_open() const {
#if defined(__linux__)
        return fd_ >= 0;
#else
        return false;
#endif
    }
    bool direct_io() const { return direct_io_; }
    bool using_io_uring() const { return ring_ready_; }
    size_t ram_cache_mib() const { return ram_cache_buf_ ? kRamCacheMiB : 0; }
    int toks_per_page() const { return toks_per_page_; }
    int n_layers() const { return n_layers_; }
    int max_ctx() const { return max_ctx_; }
    size_t kv_row_bytes() const { return kv_row_b_; }
    const std::string& dir() const { return dir_; }

    // Append `T` K/V rows starting at `pos_start` for `layer`.
    // `src_k` and `src_v` each hold `T * kv_row_b_` contiguous bytes.
    bool append(int layer, int pos_start, int T,
                const uint8_t* src_k, const uint8_t* src_v,
                uint64_t* out_pages_written, double* out_write_ms,
                std::string& err) {
        if (T <= 0) return true;
#if defined(__linux__)
        if (fd_ < 0 || layer < 0 || layer >= n_layers_ || pos_start < 0 || pos_start + T > max_ctx_) {
            err = "NcKvDiskStore::append: out of range";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t pages_written = 0;
        auto& L = layers_[(size_t)layer];

        int cur_t = 0;
        int cur_pos = pos_start;

        // 1. Handle leading partial page (slot > 0) or continuing an already-open tail_page.
        {
            const int p0 = cur_pos / toks_per_page_;
            const int s0 = cur_pos % toks_per_page_;
            if (s0 > 0 || (p0 == L.tail_page_idx && T < toks_per_page_)) {
                if (p0 != L.tail_page_idx) {
                    if (!flush_tail_page(layer, L, pages_written, err)) return false;
                    if (s0 > 0 && page_is_on_disk(L, p0)) {
                        if (const uint8_t* cached = cache_lookup(layer, (uint32_t)p0)) {
                            std::memcpy(L.tail_page, cached, kPageBytes);
                        } else if (!pread_page_aligned(layer, p0, L.tail_page, err)) {
                            return false;
                        }
                    } else {
                        std::memset(L.tail_page, 0, kPageBytes);
                    }
                    L.tail_page_idx = p0;
                    L.tail_dirty = false;
                }
                const int take = std::min(T - cur_t, toks_per_page_ - s0);
                for (int i = 0; i < take; ++i) {
                    pack_tok(L.tail_page, s0 + i,
                             src_k + (size_t)(cur_t + i) * kv_row_b_,
                             src_v + (size_t)(cur_t + i) * kv_row_b_);
                }
                L.tail_dirty = true;
                cache_invalidate(layer, (uint32_t)p0);
                cur_t += take;
                cur_pos += take;
                // If more tokens follow (moving to p0 + 1), flush p0 now so middle pages stay clean.
                if (cur_t < T) {
                    if (!flush_tail_page(layer, L, pages_written, err)) return false;
                }
            }
        }

        // 2. Bulk-write full aligned middle pages (cur_pos % toks_per_page_ == 0).
        while (T - cur_t >= toks_per_page_) {
            const int p_start = cur_pos / toks_per_page_;
            const int full_pages = (T - cur_t) / toks_per_page_;
            const int batch = std::min<int>(full_pages, (int)kWriteBufPages);

            // If tail_page belongs to a different page and is dirty, flush it first;
            // if it overlaps [p_start, p_start + batch), drop it because we are overwriting it cleanly.
            if (L.tail_page_idx >= 0) {
                if (L.tail_page_idx >= p_start && L.tail_page_idx < p_start + batch) {
                    L.tail_page_idx = -1;
                    L.tail_dirty = false;
                } else if (L.tail_dirty) {
                    if (!flush_tail_page(layer, L, pages_written, err)) return false;
                }
            }

            const size_t total_bytes = (size_t)batch * kPageBytes;
            if ((size_t)toks_per_page_ * tok_bytes_ < kPageBytes) {
                // Zero only the trailing padding bytes of each page when Q8_0/Q4_0 doesn't fill 4096 B.
                const size_t used = (size_t)toks_per_page_ * tok_bytes_;
                for (int bp = 0; bp < batch; ++bp) {
                    std::memset(write_buf_ + (size_t)bp * kPageBytes + used, 0, kPageBytes - used);
                }
            }
            for (int bp = 0; bp < batch; ++bp) {
                uint8_t* dst = write_buf_ + (size_t)bp * kPageBytes;
                for (int s = 0; s < toks_per_page_; ++s) {
                    pack_tok(dst, s,
                             src_k + (size_t)cur_t * kv_row_b_,
                             src_v + (size_t)cur_t * kv_row_b_);
                    cur_t++;
                }
            }
            const uint64_t off = page_file_off(layer, p_start);
            if (!pwrite_all(write_buf_, total_bytes, off, err)) return false;
            for (int bp = 0; bp < batch; ++bp) {
                mark_page_on_disk(L, p_start + bp);
                cache_invalidate(layer, (uint32_t)(p_start + bp));
            }
            pages_written += (uint64_t)batch;
            cur_pos += batch * toks_per_page_;
        }

        // 3. Handle trailing partial page (< toks_per_page_ tokens starting at slot 0).
        if (cur_t < T) {
            const int p_tail = cur_pos / toks_per_page_;
            const int rem = T - cur_t;
            if (p_tail != L.tail_page_idx) {
                if (!flush_tail_page(layer, L, pages_written, err)) return false;
                std::memset(L.tail_page, 0, kPageBytes);
                L.tail_page_idx = p_tail;
            } else {
                std::memset(L.tail_page, 0, kPageBytes);
            }
            for (int s = 0; s < rem; ++s) {
                pack_tok(L.tail_page, s,
                         src_k + (size_t)(cur_t + s) * kv_row_b_,
                         src_v + (size_t)(cur_t + s) * kv_row_b_);
            }
            L.tail_dirty = true;
            cache_invalidate(layer, (uint32_t)p_tail);
        }

        if (out_pages_written) *out_pages_written += pages_written;
        if (out_write_ms && pages_written > 0) {
            *out_write_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return true;
#else
        (void)layer; (void)pos_start; (void)src_k; (void)src_v; (void)out_pages_written; (void)out_write_ms;
        err = "NcKvDiskStore::append: unsupported platform";
        return false;
#endif
    }

    // Gather `n_toks` sparse token IDs into contiguous K and V output arrays (`dst_k`, `dst_v`, each `n_toks * kv_row_b_`).
    // Checks the fixed 256 MiB 4 KiB host-RAM page cache first, then deduplicates and reads missed pages via batched io_uring + O_DIRECT.
    bool gather_tokens(int layer,
                       const int32_t* tok_ids, int n_toks,
                       uint8_t* dst_k, uint8_t* dst_v,
                       uint64_t* out_pages_read, double* out_read_ms,
                       std::string& err,
                       uint64_t* out_ram_hits = nullptr) {
        if (n_toks <= 0) return true;
#if defined(__linux__)
        if (fd_ < 0 || layer < 0 || layer >= n_layers_) {
            err = "NcKvDiskStore::gather_tokens: invalid layer";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto& L = layers_[(size_t)layer];

        reqs_.clear();
        int last_hit_p = -1;
        const uint8_t* last_hit_ptr = nullptr;
        uint64_t ram_hits = 0;
        for (int i = 0; i < n_toks; ++i) {
            const int tok = tok_ids[i];
            const int p = tok / toks_per_page_;
            const int s = tok % toks_per_page_;
            if (p == L.tail_page_idx) {
                unpack_tok(L.tail_page, s,
                           dst_k + (size_t)i * kv_row_b_,
                           dst_v + (size_t)i * kv_row_b_);
                ram_hits++;
            } else if (p == last_hit_p && last_hit_ptr) {
                unpack_tok(last_hit_ptr, s,
                           dst_k + (size_t)i * kv_row_b_,
                           dst_v + (size_t)i * kv_row_b_);
                ram_hits++;
            } else if (const uint8_t* cached = cache_lookup(layer, (uint32_t)p)) {
                last_hit_p = p;
                last_hit_ptr = cached;
                unpack_tok(cached, s,
                           dst_k + (size_t)i * kv_row_b_,
                           dst_v + (size_t)i * kv_row_b_);
                ram_hits++;
            } else {
                // Pack (page, slot, dst_idx): page in bits [24..63], slot in [16..23], dst_idx in [0..15]
                const uint64_t key = ((uint64_t)(uint32_t)p << 24)
                                   | ((uint64_t)(uint32_t)s << 16)
                                   | (uint64_t)(uint32_t)i;
                reqs_.push_back(key);
            }
        }
        if (out_ram_hits) *out_ram_hits += ram_hits;
        if (reqs_.empty()) {
            if (out_read_ms) {
                *out_read_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }
            return true;
        }

        std::sort(reqs_.begin(), reqs_.end());
        uniq_pages_.clear();
        {
            uint32_t cur_p = (uint32_t)(reqs_[0] >> 24);
            uint32_t beg = 0;
            for (uint32_t r = 1; r < (uint32_t)reqs_.size(); ++r) {
                const uint32_t p = (uint32_t)(reqs_[r] >> 24);
                if (p != cur_p) {
                    uniq_pages_.push_back({cur_p, beg, r});
                    cur_p = p;
                    beg = r;
                }
            }
            uniq_pages_.push_back({cur_p, beg, (uint32_t)reqs_.size()});
        }

        const size_t total_pages = uniq_pages_.size();
        for (size_t batch_off = 0; batch_off < total_pages; batch_off += kReadBatchPages) {
            const size_t batch_n = std::min(kReadBatchPages, total_pages - batch_off);
            if (!read_pages_batch(layer, batch_off, batch_n, err)) return false;

            for (size_t bi = 0; bi < batch_n; ++bi) {
                const uint8_t* page_ptr = read_buf_ + bi * kPageBytes;
                const auto& up = uniq_pages_[batch_off + bi];
                cache_insert(layer, up.page, page_ptr);
                for (uint32_t r = up.req_begin; r < up.req_end; ++r) {
                    const uint64_t key = reqs_[r];
                    const int s = (int)((key >> 16) & 0xFFu);
                    const size_t dst_idx = (size_t)(key & 0xFFFFu);
                    unpack_tok(page_ptr, s,
                               dst_k + dst_idx * kv_row_b_,
                               dst_v + dst_idx * kv_row_b_);
                }
            }
        }

        if (out_pages_read) *out_pages_read += (uint64_t)total_pages;
        if (out_read_ms) {
            *out_read_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return true;
#else
        (void)layer; (void)tok_ids; (void)dst_k; (void)dst_v; (void)out_pages_read; (void)out_read_ms; (void)out_ram_hits;
        err = "NcKvDiskStore::gather_tokens: unsupported platform";
        return false;
#endif
    }

    // Sequential range read for SAVE session (`dst_k` and/or `dst_v` may be null if only one is needed).
    bool read_range(int layer, int pos_start, int count, uint8_t* dst_k, uint8_t* dst_v, std::string& err) {
        if (count <= 0) return true;
#if defined(__linux__)
        if (fd_ < 0 || layer < 0 || layer >= n_layers_ || pos_start < 0 || pos_start + count > max_ctx_) {
            err = "NcKvDiskStore::read_range: out of range";
            return false;
        }
        const auto& L = layers_[(size_t)layer];
        const int p_first = pos_start / toks_per_page_;
        const int p_last  = (pos_start + count - 1) / toks_per_page_;

        int p = p_first;
        while (p <= p_last) {
            if (p == L.tail_page_idx) {
                const int tok_lo = std::max(pos_start, p * toks_per_page_);
                const int tok_hi = std::min(pos_start + count, (p + 1) * toks_per_page_);
                for (int tok = tok_lo; tok < tok_hi; ++tok) {
                    const int s = tok - p * toks_per_page_;
                    const size_t out_i = (size_t)(tok - pos_start);
                    unpack_tok_opt(L.tail_page, s,
                                   dst_k ? (dst_k + out_i * kv_row_b_) : nullptr,
                                   dst_v ? (dst_v + out_i * kv_row_b_) : nullptr);
                }
                p++;
                continue;
            }
            int run_end = p;
            while (run_end <= p_last && run_end != L.tail_page_idx &&
                   (run_end - p) < (int)kReadBatchPages) {
                run_end++;
            }
            const int n_pages = run_end - p;
            const size_t nbytes = (size_t)n_pages * kPageBytes;
            if (!pread_all(read_buf_, nbytes, page_file_off(layer, p), err)) return false;
            for (int bp = 0; bp < n_pages; ++bp) {
                const int pg = p + bp;
                const uint8_t* page_ptr = read_buf_ + (size_t)bp * kPageBytes;
                const int tok_lo = std::max(pos_start, pg * toks_per_page_);
                const int tok_hi = std::min(pos_start + count, (pg + 1) * toks_per_page_);
                for (int tok = tok_lo; tok < tok_hi; ++tok) {
                    const int s = tok - pg * toks_per_page_;
                    const size_t out_i = (size_t)(tok - pos_start);
                    unpack_tok_opt(page_ptr, s,
                                   dst_k ? (dst_k + out_i * kv_row_b_) : nullptr,
                                   dst_v ? (dst_v + out_i * kv_row_b_) : nullptr);
                }
            }
            p = run_end;
        }
        return true;
#else
        (void)layer; (void)pos_start; (void)dst_k; (void)dst_v;
        err = "NcKvDiskStore::read_range: unsupported platform";
        return false;
#endif
    }

private:
    struct LayerState {
        uint8_t* tail_page = nullptr;
        int32_t tail_page_idx = -1;
        bool tail_dirty = false;
        std::vector<uint8_t> page_on_disk;
    };

    struct UniqPage {
        uint32_t page;
        uint32_t req_begin;
        uint32_t req_end;
    };

    struct CacheSet {
        uint64_t tag[kRamCacheWays];
        uint8_t  rank[kRamCacheWays];  // permutation of 0..3 (0 = MRU, 3 = LRU)
    };

    static inline uint64_t cache_key(int layer, uint32_t page) {
        return ((uint64_t)(uint32_t)layer << 32) | (uint64_t)page;
    }

    static inline size_t cache_set_idx(int layer, uint32_t page) {
        uint64_t h = ((uint64_t)(uint32_t)layer * 0x9E3779B97F4A7C15ull) ^ (uint64_t)page;
        h ^= h >> 16;
        h *= 0x85EBCA6B85EBCA6Bull;
        h ^= h >> 13;
        return (size_t)(h & (kRamCacheSets - 1u));
    }

    static inline void cache_promote(CacheSet& cs, size_t w) {
        const uint8_t old_r = cs.rank[w];
        if (old_r == 0) return;
        for (size_t j = 0; j < kRamCacheWays; ++j) {
            if (cs.rank[j] < old_r) cs.rank[j]++;
        }
        cs.rank[w] = 0;
    }

    void cache_clear() {
        for (auto& cs : cache_sets_) {
            for (size_t w = 0; w < kRamCacheWays; ++w) {
                cs.tag[w] = kInvalidTag;
                cs.rank[w] = (uint8_t)w;
            }
        }
    }

    inline const uint8_t* cache_lookup(int layer, uint32_t page) {
        if (!ram_cache_buf_ || cache_sets_.empty()) return nullptr;
        const size_t si = cache_set_idx(layer, page);
        const uint64_t key = cache_key(layer, page);
        CacheSet& cs = cache_sets_[si];
        for (size_t w = 0; w < kRamCacheWays; ++w) {
            if (cs.tag[w] == key) {
                cache_promote(cs, w);
                return ram_cache_buf_ + ((si * kRamCacheWays + w) * kPageBytes);
            }
        }
        return nullptr;
    }

    inline void cache_insert(int layer, uint32_t page, const uint8_t* page_data) {
        if (!ram_cache_buf_ || cache_sets_.empty()) return;
        const size_t si = cache_set_idx(layer, page);
        const uint64_t key = cache_key(layer, page);
        CacheSet& cs = cache_sets_[si];
        size_t victim = 0;
        bool found = false;
        for (size_t w = 0; w < kRamCacheWays; ++w) {
            if (cs.tag[w] == key) { victim = w; found = true; break; }
        }
        if (!found) {
            for (size_t w = 0; w < kRamCacheWays; ++w) {
                if (cs.tag[w] == kInvalidTag) { victim = w; found = true; break; }
            }
        }
        if (!found) {
            for (size_t w = 0; w < kRamCacheWays; ++w) {
                if (cs.rank[w] == kRamCacheWays - 1u) { victim = w; break; }
            }
        }
        cs.tag[victim] = key;
        std::memcpy(ram_cache_buf_ + ((si * kRamCacheWays + victim) * kPageBytes), page_data, kPageBytes);
        cache_promote(cs, victim);
    }

    inline void cache_invalidate(int layer, uint32_t page) {
        if (!ram_cache_buf_ || cache_sets_.empty()) return;
        const size_t si = cache_set_idx(layer, page);
        const uint64_t key = cache_key(layer, page);
        CacheSet& cs = cache_sets_[si];
        for (size_t w = 0; w < kRamCacheWays; ++w) {
            if (cs.tag[w] == key) {
                cs.tag[w] = kInvalidTag;
                return;
            }
        }
    }

    inline void cache_update_if_present(int layer, uint32_t page, const uint8_t* page_data) {
        if (!ram_cache_buf_ || cache_sets_.empty()) return;
        const size_t si = cache_set_idx(layer, page);
        const uint64_t key = cache_key(layer, page);
        CacheSet& cs = cache_sets_[si];
        for (size_t w = 0; w < kRamCacheWays; ++w) {
            if (cs.tag[w] == key) {
                std::memcpy(ram_cache_buf_ + ((si * kRamCacheWays + w) * kPageBytes), page_data, kPageBytes);
                cache_promote(cs, w);
                return;
            }
        }
    }

    inline uint64_t page_file_off(int layer, int page_idx) const {
        return ((uint64_t)layer * (uint64_t)pages_per_layer_ + (uint64_t)page_idx) * kPageBytes;
    }

    inline bool page_is_on_disk(const LayerState& L, int p) const {
        return (L.page_on_disk[(size_t)(p >> 3)] & (uint8_t)(1u << (p & 7))) != 0;
    }

    inline void mark_page_on_disk(LayerState& L, int p) {
        L.page_on_disk[(size_t)(p >> 3)] |= (uint8_t)(1u << (p & 7));
    }

    inline void pack_tok(uint8_t* page, int slot, const uint8_t* k, const uint8_t* v) const {
        uint8_t* base = page + (size_t)slot * tok_bytes_;
        std::memcpy(base, k, kv_row_b_);
        std::memcpy(base + kv_row_b_, v, kv_row_b_);
    }

    inline void unpack_tok(const uint8_t* page, int slot, uint8_t* k, uint8_t* v) const {
        const uint8_t* base = page + (size_t)slot * tok_bytes_;
        std::memcpy(k, base, kv_row_b_);
        std::memcpy(v, base + kv_row_b_, kv_row_b_);
    }

    inline void unpack_tok_opt(const uint8_t* page, int slot, uint8_t* k, uint8_t* v) const {
        const uint8_t* base = page + (size_t)slot * tok_bytes_;
        if (k) std::memcpy(k, base, kv_row_b_);
        if (v) std::memcpy(v, base + kv_row_b_, kv_row_b_);
    }

#if defined(__linux__)
    static bool alloc_aligned(uint8_t*& ptr, size_t bytes) {
        void* p = nullptr;
        if (posix_memalign(&p, kPageBytes, bytes) != 0 || !p) {
            ptr = nullptr;
            return false;
        }
        ptr = static_cast<uint8_t*>(p);
        return true;
    }

    bool pwrite_all(const uint8_t* buf, size_t len, uint64_t off, std::string& err) {
        size_t done = 0;
        while (done < len) {
            ssize_t rc = ::pwrite(fd_, buf + done, len - done, (off_t)(off + done));
            if (rc < 0) {
                if (errno == EINTR) continue;
                err = std::string("NcKvDiskStore: pwrite failed: ") + std::strerror(errno);
                return false;
            }
            if (rc == 0) {
                err = "NcKvDiskStore: short pwrite (0 bytes)";
                return false;
            }
            done += (size_t)rc;
        }
        return true;
    }

    bool pread_all(uint8_t* buf, size_t len, uint64_t off, std::string& err) {
        size_t done = 0;
        while (done < len) {
            ssize_t rc = ::pread(fd_, buf + done, len - done, (off_t)(off + done));
            if (rc < 0) {
                if (errno == EINTR) continue;
                err = std::string("NcKvDiskStore: pread failed: ") + std::strerror(errno);
                return false;
            }
            if (rc == 0) {
                std::memset(buf + done, 0, len - done);
                break;
            }
            done += (size_t)rc;
        }
        return true;
    }

    bool pread_page_aligned(int layer, int page_idx, uint8_t* dst, std::string& err) {
        return pread_all(dst, kPageBytes, page_file_off(layer, page_idx), err);
    }

    bool flush_tail_page(int layer, LayerState& L, uint64_t& pages_written, std::string& err) {
        if (L.tail_page_idx < 0 || !L.tail_dirty) return true;
        if (!pwrite_all(L.tail_page, kPageBytes, page_file_off(layer, L.tail_page_idx), err)) {
            return false;
        }
        mark_page_on_disk(L, L.tail_page_idx);
        cache_update_if_present(layer, (uint32_t)L.tail_page_idx, L.tail_page);
        L.tail_dirty = false;
        pages_written++;
        return true;
    }

    void init_io_uring() {
        ring_ready_ = false;
        struct io_uring_params params;
        std::memset(&params, 0, sizeof(params));
        long rfd = syscall(__NR_io_uring_setup, kRingEntries, &params);
        if (rfd < 0) return;
        ring_fd_ = (int)rfd;

        size_t sq_sz = (size_t)params.sq_off.array + (size_t)params.sq_entries * sizeof(uint32_t);
        size_t cq_sz = (size_t)params.cq_off.cqes  + (size_t)params.cq_entries * sizeof(struct io_uring_cqe);
        single_mmap_ = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single_mmap_) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            cq_sz = sq_sz;
        }
        sq_ring_sz_ = sq_sz;
        cq_ring_sz_ = cq_sz;

        sq_ring_ptr_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE,
                              MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ptr_ == MAP_FAILED) { sq_ring_ptr_ = nullptr; destroy_io_uring(); return; }

        if (single_mmap_) {
            cq_ring_ptr_ = sq_ring_ptr_;
        } else {
            cq_ring_ptr_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ptr_ == MAP_FAILED) { cq_ring_ptr_ = nullptr; destroy_io_uring(); return; }
        }

        sqes_sz_ = (size_t)params.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_map = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                               MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) { destroy_io_uring(); return; }
        sqes_ = static_cast<struct io_uring_sqe*>(sqe_map);

        uint8_t* sqb = static_cast<uint8_t*>(sq_ring_ptr_);
        uint8_t* cqb = static_cast<uint8_t*>(cq_ring_ptr_);
        sq_head_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
        sq_tail_  = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
        sq_mask_  = *reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
        sq_array_ = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);
        sq_entries_ = params.sq_entries;

        cq_head_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
        cq_tail_  = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
        cq_mask_  = *reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
        cqes_     = reinterpret_cast<struct io_uring_cqe*>(cqb + params.cq_off.cqes);
        ring_ready_ = true;
    }

    void destroy_io_uring() {
        if (sqes_) { ::munmap(sqes_, sqes_sz_); sqes_ = nullptr; sqes_sz_ = 0; }
        if (cq_ring_ptr_ && !single_mmap_) { ::munmap(cq_ring_ptr_, cq_ring_sz_); }
        cq_ring_ptr_ = nullptr;
        if (sq_ring_ptr_) { ::munmap(sq_ring_ptr_, sq_ring_sz_); sq_ring_ptr_ = nullptr; }
        sq_ring_sz_ = cq_ring_sz_ = 0;
        if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
        sq_head_ = sq_tail_ = sq_array_ = cq_head_ = cq_tail_ = nullptr;
        cqes_ = nullptr;
        sq_mask_ = cq_mask_ = sq_entries_ = 0;
        single_mmap_ = false;
        ring_ready_ = false;
    }

    bool read_pages_batch(int layer, size_t batch_off, size_t batch_n, std::string& err) {
        if (!ring_ready_) {
            for (size_t bi = 0; bi < batch_n; ++bi) {
                const int pg = (int)uniq_pages_[batch_off + bi].page;
                if (!pread_all(read_buf_ + bi * kPageBytes, kPageBytes, page_file_off(layer, pg), err)) {
                    return false;
                }
            }
            return true;
        }

        size_t submitted = 0;
        size_t completed = 0;
        size_t in_flight = 0;
        while (completed < batch_n) {
            size_t to_submit = 0;
            uint32_t sq_tail = *sq_tail_;
            const uint32_t sq_head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            while (submitted < batch_n && in_flight < kMaxInFlight && (sq_tail - sq_head) < sq_entries_) {
                const uint32_t idx = sq_tail & sq_mask_;
                struct io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                const int pg = (int)uniq_pages_[batch_off + submitted].page;
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = fd_;
                sqe.off       = page_file_off(layer, pg);
                sqe.addr      = reinterpret_cast<uint64_t>(read_buf_ + submitted * kPageBytes);
                sqe.len       = static_cast<uint32_t>(kPageBytes);
                sqe.user_data = static_cast<uint64_t>(submitted);
                sq_array_[idx] = idx;
                sq_tail++;
                submitted++;
                in_flight++;
                to_submit++;
            }
            if (to_submit > 0) {
                __atomic_store_n(sq_tail_, sq_tail, __ATOMIC_RELEASE);
            }

            const uint32_t min_wait = (submitted < batch_n)
                ? (uint32_t)std::min<size_t>(in_flight, 32u)
                : (uint32_t)in_flight;
            size_t rem_submit = to_submit;
            while (rem_submit > 0 || min_wait > 0) {
                const unsigned flags = (min_wait > 0) ? IORING_ENTER_GETEVENTS : 0u;
                const long rc = syscall(__NR_io_uring_enter, ring_fd_, (unsigned)rem_submit,
                                        min_wait, flags, nullptr, 0);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    err = std::string("NcKvDiskStore: io_uring_enter failed: ") + std::strerror(errno);
                    return false;
                }
                if ((size_t)rc < rem_submit) {
                    rem_submit -= (size_t)rc;
                } else {
                    rem_submit = 0;
                    break;
                }
            }

            uint32_t cq_head = *cq_head_;
            const uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            while (cq_head != cq_tail) {
                const struct io_uring_cqe& cqe = cqes_[cq_head & cq_mask_];
                if (cqe.res < 0) {
                    err = std::string("NcKvDiskStore: io_uring read error: ") + std::strerror(-cqe.res);
                    __atomic_store_n(cq_head_, cq_tail, __ATOMIC_RELEASE);
                    return false;
                }
                if ((size_t)cqe.res < kPageBytes) {
                    uint8_t* p = read_buf_ + (size_t)cqe.user_data * kPageBytes;
                    std::memset(p + cqe.res, 0, kPageBytes - (size_t)cqe.res);
                }
                cq_head++;
                completed++;
                in_flight--;
            }
            __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
        }
        return true;
    }

    int fd_ = -1;
    int ring_fd_ = -1;
    void* sq_ring_ptr_ = nullptr;
    void* cq_ring_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    size_t cq_ring_sz_ = 0;
    bool single_mmap_ = false;
    struct io_uring_sqe* sqes_ = nullptr;
    size_t sqes_sz_ = 0;
    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_array_ = nullptr;
    uint32_t sq_mask_ = 0;
    uint32_t sq_entries_ = 0;
    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t cq_mask_ = 0;
    struct io_uring_cqe* cqes_ = nullptr;
#endif

    std::string dir_;
    bool direct_io_ = false;
    bool ring_ready_ = false;
    int n_layers_ = 0;
    int max_ctx_ = 0;
    int toks_per_page_ = 4;
    int pages_per_layer_ = 0;
    size_t kv_row_b_ = 512;
    size_t tok_bytes_ = 1024;
    uint8_t* write_buf_ = nullptr;
    uint8_t* read_buf_ = nullptr;
    uint8_t* ram_cache_buf_ = nullptr;
    std::vector<CacheSet> cache_sets_;
    std::vector<LayerState> layers_;
    std::vector<uint64_t> reqs_;
    std::vector<UniqPage> uniq_pages_;
};

}  // namespace strata::nemochonk
