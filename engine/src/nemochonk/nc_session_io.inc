// nc_session_io.inc - Disk session SAVE / RESTORE for NcEngine (strata-nemochonk-pr: GGUF + Safetensors, multi-GPU, bf16/q8_0/q4_0 KV).
// Included inside `namespace strata::nemochonk` at the bottom of nc_engine.cu.
//
// Binary layout ("NCES0001", version 1):
//   [0..511]     NcEngineSessionHeader (512 bytes)
//   [tokens]     int32_t active_tokens[ntok]
//   [mtp_tokens] int32_t mtp_kv_tokens[mtp_pos]   (only if (flags & 1) && mtp_pos > 0)
//   [dsa kv]     for dsa_idx in 0..n_dsa-1: k_cache[ntok*kv_row_bytes], v_cache[ntok*kv_row_bytes], idx_k_cache[ntok*idx_row_bytes]
//   [mtp kv]     if (flags & 1) && mtp_pos > 0: mtp.k_cache[mtp_pos*kv_row_bytes], mtp.v_cache[mtp_pos*kv_row_bytes], mtp.idx_k_cache[mtp_pos*idx_row_bytes]
// Version 2 (--idx-kv int8 only; flags bit 1, reserved0 = NcIdxKvType::FWHT_INT8, idx_row_bytes = 132): each idx_k_cache
//   payload is replaced by idx_k_i8[n*128] followed by idx_k_scale[n*4]. Version 1 stays BF16 and byte-identical.
//   [ckpts]      n_ckpts entries sorted ascending by pos (last entry always has pos == ntok):
//                  uint32_t ck_pos, uint32_t ck_mtp_pos
//                  for gdp_idx in 0..n_gdp-1: q_conv, k_conv, v_conv, ssm
//                  uint16_t saved_last_h[dim]

namespace {

struct NcEngineSessionHeader {
    char     magic[8];            // "NCES0001"
    uint32_t version;             // 1
    uint32_t flags;               // bit 0: MTP KV + mtp_kv_tokens saved
    uint64_t model_hash;          // FNV-1a of model_dir + config dims + kv_type
    uint32_t ntok;                // cur_pos_
    uint32_t mtp_pos;             // impl_->mtp.pos when (flags & 1), else 0
    uint32_t n_dsa;               // cfg_.num_dsa_layers
    uint32_t n_gdp;               // cfg_.num_gdp_layers
    uint32_t n_ckpts;             // >= 1
    uint32_t kv_type;             // static_cast<uint32_t>(opts_.kv_type)
    uint32_t kv_row_bytes;        // nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type)
    uint32_t idx_row_bytes;       // cfg_.dsa_head_dim * 2
    uint32_t dim;                 // cfg_.dim
    uint32_t reserved0;
    uint64_t ckpt_gdp_bytes;      // n_gdp * (q_bytes + k_bytes + v_bytes + s_bytes)
    uint64_t total_payload_bytes; // exact bytes after this 512-byte header
    uint8_t  reserved[512 - 80];
};
static_assert(sizeof(NcEngineSessionHeader) == 512, "NcEngineSessionHeader must be 512 bytes");

struct NcScopedStage {
    static constexpr size_t kBytes = 4u << 20;  // 4 MiB bounce buffer, freed immediately on return
    uint8_t* ptr = nullptr;
    bool pinned = false;
    std::vector<uint8_t> fallback;

    uint8_t* get() {
        if (ptr) return ptr;
        void* p = nullptr;
        if (cudaMallocHost(&p, kBytes) == cudaSuccess && p) {
            ptr = static_cast<uint8_t*>(p);
            pinned = true;
            return ptr;
        }
        (void)cudaGetLastError();
        fallback.resize(kBytes);
        ptr = fallback.data();
        pinned = false;
        return ptr;
    }

    ~NcScopedStage() {
        if (pinned && ptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            pinned = false;
        }
    }
};

static inline uint64_t nc_fnv1a(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t nc_session_model_hash(const NcConfig& cfg, const NcEngineOpts& opts, bool is_gguf) {
    uint64_t h = 14695981039346656037ull;
    if (!opts.model_dir.empty()) {
        h = nc_fnv1a(h, opts.model_dir.data(), opts.model_dir.size());
    }
    if (!cfg.hybrid_layer_pattern.empty()) {
        h = nc_fnv1a(h, cfg.hybrid_layer_pattern.data(), cfg.hybrid_layer_pattern.size());
    }
    const uint64_t vals[] = {
        (uint64_t)cfg.dim,
        (uint64_t)cfg.n_sublayers,
        (uint64_t)cfg.hidden_dim,
        (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.head_dim,
        (uint64_t)cfg.dsa_head_dim,
        (uint64_t)cfg.num_gdp_layers,
        (uint64_t)cfg.num_dsa_layers,
        (uint64_t)cfg.num_moe_layers,
        (uint64_t)cfg.num_experts,
        (uint64_t)cfg.gdp_q_dim(),
        (uint64_t)cfg.gdp_k_dim(),
        (uint64_t)cfg.gdp_v_dim(),
        (uint64_t)cfg.gdp_n_v_heads,
        (uint64_t)cfg.gdp_v_head_dim,
        (uint64_t)cfg.gdp_qk_head_dim,
        (uint64_t)opts.kv_type,
        (uint64_t)(is_gguf ? 1 : 0),
    };
    h = nc_fnv1a(h, vals, sizeof(vals));
    if (opts.idx_kv_type == NcIdxKvType::FWHT_INT8) {
        // INT8-only format tag; the BF16 hash is unchanged so version-1 sessions keep restoring.
        static const char kTag[] = "idx-kv:fwht128-int8";
        h = nc_fnv1a(h, kTag, sizeof(kTag) - 1);
    }
    return h;
}

static inline const char* nc_write_err_kind(const std::filesystem::path& p, uint64_t need_bytes) {
    std::error_code ec;
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    const auto sp = std::filesystem::space(dir, ec);
    if (!ec && sp.available < need_bytes) return "storage";
    return "io";
}

static inline void nc_maybe_progress(uint64_t done, uint64_t total, uint64_t& last_rep) {
    if (total < (32ull << 20)) return;
    if (done > total) done = total;
    if (done >= last_rep + (16ull << 20) && done < total) {
        std::printf("SESSION %llu %llu\n", (unsigned long long)done, (unsigned long long)total);
        std::fflush(stdout);
        last_rep = done;
    }
}

// Direct (O_DIRECT) 4 KiB-aligned buffered session I/O on Linux so multi-GiB .session saves/restores
// bypass Linux page cache (preventing 13-17 s dirty-writeback stalls against 44 GiB pinned host RAM).
// Automatically falls back to buffered fd I/O + POSIX_FADV_DONTNEED on filesystems without O_DIRECT.
struct NcSessionWriter {
    static constexpr size_t kAlign = 4096;
    static constexpr size_t kBufBytes = 4u << 20;  // 4 MiB aligned staging buffer
#if defined(__linux__)
    int fd = -1;
    bool direct = false;
    uint8_t* buf = nullptr;
    size_t used = 0;
    uint64_t flushed_off = 0;
    uint64_t total_written = 0;

    ~NcSessionWriter() { abort_close(); }

    bool open(const std::string& path) {
        abort_close();
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, kBufBytes) != 0 || !p) return false;
        buf = static_cast<uint8_t*>(p);
        used = 0;
        flushed_off = 0;
        total_written = 0;
        direct = true;
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM)) {
            direct = false;
            fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) {
            std::free(buf);
            buf = nullptr;
            return false;
        }
        return true;
    }

    bool flush_raw(size_t nbytes) {
        size_t off = 0;
        while (off < nbytes) {
            const ssize_t w = ::write(fd, buf + off, nbytes - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += (size_t)w;
        }
        if (!direct && nbytes > 0) {
            (void)sync_file_range(fd, (off64_t)flushed_off, (off64_t)nbytes, SYNC_FILE_RANGE_WRITE);
            (void)posix_fadvise(fd, (off_t)flushed_off, (off_t)nbytes, POSIX_FADV_DONTNEED);
        }
        flushed_off += nbytes;
        return true;
    }

    bool write(const void* src, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        while (n > 0) {
            const size_t take = std::min(n, kBufBytes - used);
            std::memcpy(buf + used, p, take);
            used += take;
            p += take;
            n -= take;
            total_written += take;
            if (used == kBufBytes) {
                if (!flush_raw(kBufBytes)) return false;
                used = 0;
            }
        }
        return true;
    }

    bool finish() {
        if (fd < 0) return false;
        bool ok = true;
        if (used > 0) {
            if (direct) {
                const size_t aligned = (used + kAlign - 1u) & ~(kAlign - 1u);
                if (aligned > used) std::memset(buf + used, 0, aligned - used);
                ok = flush_raw(aligned);
                if (ok && ::ftruncate(fd, (off_t)total_written) != 0) ok = false;
            } else {
                ok = flush_raw(used);
            }
            used = 0;
        }
        if (!direct && total_written > 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
        const int rc = ::close(fd);
        fd = -1;
        std::free(buf);
        buf = nullptr;
        return ok && (rc == 0);
    }

    void abort_close() {
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (buf) { std::free(buf); buf = nullptr; }
        used = 0;
        flushed_off = 0;
        total_written = 0;
    }
#else
    std::FILE* fp = nullptr;
    ~NcSessionWriter() { abort_close(); }
    bool open(const std::string& path) {
        abort_close();
        fp = std::fopen(path.c_str(), "wb");
        return fp != nullptr;
    }
    bool write(const void* src, size_t n) {
        return n == 0 || (fp && std::fwrite(src, 1, n, fp) == n);
    }
    bool finish() {
        if (!fp) return false;
        const bool ok = (std::fflush(fp) == 0);
        const bool cok = (std::fclose(fp) == 0);
        fp = nullptr;
        return ok && cok;
    }
    void abort_close() {
        if (fp) { std::fclose(fp); fp = nullptr; }
    }
#endif
};

struct NcSessionReader {
    static constexpr size_t kAlign = 4096;
    static constexpr size_t kBufBytes = (4u << 20) + kAlign;  // 4 MiB + 4 KiB so unaligned 4 MiB reads fit in 1 pread
#if defined(__linux__)
    int fd = -1;
    bool direct = false;
    uint8_t* buf = nullptr;
    uint64_t file_size = 0;
    uint64_t pos = 0;
    uint64_t win_off = 0;
    size_t win_len = 0;

    ~NcSessionReader() { close(); }

    bool open(const std::string& path, uint64_t fsize) {
        close();
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, kBufBytes) != 0 || !p) return false;
        buf = static_cast<uint8_t*>(p);
        file_size = fsize;
        pos = 0;
        win_off = 0;
        win_len = 0;
        direct = true;
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM)) {
            direct = false;
            fd = ::open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) {
            std::free(buf);
            buf = nullptr;
            return false;
        }
        return true;
    }

    bool fill_window() {
        if (pos >= file_size) return false;
        const uint64_t aligned_off = pos & ~uint64_t(kAlign - 1u);
        const uint64_t rem = file_size - aligned_off;
        const size_t target = (size_t)std::min<uint64_t>(rem, kBufBytes);
        size_t want = direct ? ((target + kAlign - 1u) & ~(kAlign - 1u)) : target;
        if (want > kBufBytes) want = kBufBytes;
        size_t got = 0;
        while (got < target) {
            const ssize_t r = ::pread(fd, buf + got, want - got, (off_t)(aligned_off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) break;
            got += (size_t)r;
        }
        if (got == 0) return false;
        win_off = aligned_off;
        win_len = std::min(got, target);
        return (pos >= win_off && pos < win_off + win_len);
    }

    bool read(void* dst, size_t n) {
        if (n == 0) return true;
        if (pos > file_size || n > file_size - pos) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos < win_off || pos >= win_off + win_len) {
                if (!fill_window()) return false;
            }
            const size_t off_in_win = (size_t)(pos - win_off);
            const size_t take = std::min(n, win_len - off_in_win);
            std::memcpy(p, buf + off_in_win, take);
            p += take;
            pos += take;
            n -= take;
        }
        return true;
    }

    bool seek_abs(int64_t off) {
        if (off < 0 || (uint64_t)off > file_size) return false;
        pos = (uint64_t)off;
        return true;
    }

    bool seek_cur(int64_t delta) {
        return seek_abs((int64_t)pos + delta);
    }

    int64_t tell() const { return (int64_t)pos; }

    void close() {
        if (fd >= 0) {
            if (!direct) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
            fd = -1;
        }
        if (buf) { std::free(buf); buf = nullptr; }
        win_off = 0;
        win_len = 0;
        pos = 0;
        file_size = 0;
    }
#else
    std::FILE* fp = nullptr;
    ~NcSessionReader() { close(); }
    bool open(const std::string& path, uint64_t) {
        close();
        fp = std::fopen(path.c_str(), "rb");
        return fp != nullptr;
    }
    bool read(void* dst, size_t n) {
        return n == 0 || (fp && std::fread(dst, 1, n, fp) == n);
    }
    bool seek_abs(int64_t off) {
#if defined(_WIN32)
        return fp && _fseeki64(fp, off, SEEK_SET) == 0;
#else
        return fp && fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
    }
    bool seek_cur(int64_t delta) {
#if defined(_WIN32)
        return fp && _fseeki64(fp, delta, SEEK_CUR) == 0;
#else
        return fp && fseeko(fp, static_cast<off_t>(delta), SEEK_CUR) == 0;
#endif
    }
    int64_t tell() const {
#if defined(_WIN32)
        return fp ? static_cast<int64_t>(_ftelli64(fp)) : -1;
#else
        return fp ? static_cast<int64_t>(ftello(fp)) : -1;
#endif
    }
    void close() { if (fp) { std::fclose(fp); fp = nullptr; } }
#endif
};

static bool nc_write_all(NcSessionWriter& wf, const void* src, size_t n, uint64_t& done, uint64_t total, uint64_t& last_rep) {
    if (n == 0) return true;
    if (!wf.write(src, n)) return false;
    done += n;
    nc_maybe_progress(done, total, last_rep);
    return true;
}

static bool nc_read_all(NcSessionReader& rf, void* dst, size_t n, uint64_t& done, uint64_t total, uint64_t& last_rep) {
    if (n == 0) return true;
    if (!rf.read(dst, n)) return false;
    done += n;
    nc_maybe_progress(done, total, last_rep);
    return true;
}

static bool nc_dev_to_file(int dev_id, cudaStream_t stream, const void* d_src, size_t nbytes,
                           NcSessionWriter& wf, NcScopedStage& stage, uint64_t& done, uint64_t total,
                           uint64_t& last_rep, std::string& err, bool& is_cuda_err) {
    is_cuda_err = false;
    if (nbytes == 0) return true;
    cudaError_t ce = cudaSetDevice(dev_id);
    if (ce != cudaSuccess) { is_cuda_err = true; err = cudaGetErrorString(ce); return false; }
    uint8_t* buf = stage.get();
    const uint8_t* dp = static_cast<const uint8_t*>(d_src);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(NcScopedStage::kBytes, nbytes - off);
        ce = cudaMemcpyAsync(buf, dp + off, chunk, cudaMemcpyDeviceToHost, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            is_cuda_err = true;
            err = std::string("gpu_d2h_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!nc_write_all(wf, buf, chunk, done, total, last_rep)) {
            err = "file_write_failed";
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool nc_file_to_dev(int dev_id, cudaStream_t stream, NcSessionReader& rf, void* d_dst, size_t nbytes,
                           NcScopedStage& stage, uint64_t& done, uint64_t total, uint64_t& last_rep,
                           std::string& err) {
    if (nbytes == 0) return true;
    cudaError_t ce = cudaSetDevice(dev_id);
    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }
    uint8_t* buf = stage.get();
    uint8_t* dp = static_cast<uint8_t*>(d_dst);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(NcScopedStage::kBytes, nbytes - off);
        if (!nc_read_all(rf, buf, chunk, done, total, last_rep)) {
            err = "file_read_failed";
            return false;
        }
        ce = cudaMemcpyAsync(dp + off, buf, chunk, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("gpu_h2d_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool nc_kv_disk_to_file(NcKvDiskStore& disk, int layer, bool is_v, int ntok, size_t kv_row_b,
                               NcSessionWriter& wf, NcScopedStage& stage, uint64_t& done, uint64_t total,
                               uint64_t& last_rep, std::string& err) {
    if (ntok <= 0) return true;
    uint8_t* buf = stage.get();
    const int chunk_toks = std::max(1, (int)(NcScopedStage::kBytes / kv_row_b));
    for (int pos0 = 0; pos0 < ntok; pos0 += chunk_toks) {
        const int cnt = std::min(chunk_toks, ntok - pos0);
        if (!disk.read_range(layer, pos0, cnt, is_v ? nullptr : buf, is_v ? buf : nullptr, err)) {
            return false;
        }
        if (!nc_write_all(wf, buf, (size_t)cnt * kv_row_b, done, total, last_rep)) {
            err = "file_write_failed";
            return false;
        }
    }
    return true;
}

static bool nc_file_to_kv_disk(NcKvDiskStore& disk, int dev_id, cudaStream_t stream, DsaCache& dc,
                               int ntok, size_t kv_row_b, NcSessionReader& rf, uint64_t& done, uint64_t total,
                               uint64_t& last_rep, std::string& err) {
    if (ntok <= 0) return true;
    const int64_t k_off = rf.tell();
    const int64_t kv_bytes = (int64_t)ntok * (int64_t)kv_row_b;
    const int64_t v_off = k_off + kv_bytes;
    const int64_t end_off = v_off + kv_bytes;
    if (k_off < 0) { err = "ftell_failed"; return false; }

    const int chunk_toks = std::min(ntok, 4096);
    std::vector<uint8_t> k_buf((size_t)chunk_toks * kv_row_b);
    std::vector<uint8_t> v_buf((size_t)chunk_toks * kv_row_b);
    std::fill(dc.gpu_slot_tok.begin(), dc.gpu_slot_tok.end(), -1);
    const int ring_lo = (dc.gpu_kv_cap > 0) ? std::max(0, ntok - dc.gpu_kv_cap) : ntok;

    cudaError_t ce = cudaSetDevice(dev_id);
    if (ce != cudaSuccess) { err = cudaGetErrorString(ce); return false; }

    for (int pos0 = 0; pos0 < ntok; pos0 += chunk_toks) {
        const int cnt = std::min(chunk_toks, ntok - pos0);
        const size_t bytes = (size_t)cnt * kv_row_b;
        if (!rf.seek_abs(k_off + (int64_t)pos0 * (int64_t)kv_row_b) ||
            !nc_read_all(rf, k_buf.data(), bytes, done, total, last_rep)) {
            err = "file_read_failed";
            return false;
        }
        if (!rf.seek_abs(v_off + (int64_t)pos0 * (int64_t)kv_row_b) ||
            !nc_read_all(rf, v_buf.data(), bytes, done, total, last_rep)) {
            err = "file_read_failed";
            return false;
        }
        if (!disk.append(dc.disk_layer_id, pos0, cnt, k_buf.data(), v_buf.data(), nullptr, nullptr, err)) {
            return false;
        }
        if (dc.gpu_kv_cap > 0 && pos0 + cnt > ring_lo) {
            const int u0 = std::max(pos0, ring_lo);
            const int u_cnt = (pos0 + cnt) - u0;
            const int src_off = u0 - pos0;
            const int slot0 = u0 % dc.gpu_kv_cap;
            const int first = std::min(u_cnt, dc.gpu_kv_cap - slot0);
            const int second = u_cnt - first;
            uint8_t* kc = static_cast<uint8_t*>(dc.k_cache);
            uint8_t* vc = static_cast<uint8_t*>(dc.v_cache);
            ce = cudaMemcpyAsync(kc + (size_t)slot0 * kv_row_b, k_buf.data() + (size_t)src_off * kv_row_b,
                                 (size_t)first * kv_row_b, cudaMemcpyHostToDevice, stream);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(vc + (size_t)slot0 * kv_row_b, v_buf.data() + (size_t)src_off * kv_row_b,
                                     (size_t)first * kv_row_b, cudaMemcpyHostToDevice, stream);
            if (ce == cudaSuccess && second > 0) {
                ce = cudaMemcpyAsync(kc, k_buf.data() + (size_t)(src_off + first) * kv_row_b,
                                     (size_t)second * kv_row_b, cudaMemcpyHostToDevice, stream);
                if (ce == cudaSuccess)
                    ce = cudaMemcpyAsync(vc, v_buf.data() + (size_t)(src_off + first) * kv_row_b,
                                         (size_t)second * kv_row_b, cudaMemcpyHostToDevice, stream);
            }
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
            if (ce != cudaSuccess) { err = std::string("gpu_h2d_failed: ") + cudaGetErrorString(ce); return false; }
            for (int j = 0; j < u_cnt; ++j) {
                dc.gpu_slot_tok[(size_t)((u0 + j) % dc.gpu_kv_cap)] = u0 + j;
            }
        }
    }
    dc.gpu_high_water = ntok;
    if (!rf.seek_abs(end_off)) { err = "seek_kv_end_failed"; return false; }
    return true;
}

}  // namespace

NcEngine::SessionResult NcEngine::save_session(const std::string& path) {
    NcEngine::SessionResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const char* kind, const std::string& msg) -> NcEngine::SessionResult {
        res.ok = false;
        res.err_kind = kind;
        res.err_msg = msg;
        return res;
    };

    if (!impl_ || impl_->gpus.empty()) return fail("invalid", "engine_not_loaded");
    if (path.empty()) return fail("invalid", "empty_path");
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return fail("invalid", "no_live_session");
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return fail("invalid", "kv_tracker_mismatch");
    for (int i = 0; i < cur_pos_; ++i) {
        const int tok = active_tokens_[(size_t)i];
        if (tok == -1) return fail("invalid", "untracked_kv_slot");
        if (impl_->prefix_kv.kv_tokens[(size_t)i] != tok) return fail("invalid", "kv_tracker_mismatch");
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const uint64_t ckpt_gdp_bytes = (uint64_t)cfg_.num_gdp_layers * (uint64_t)(q_bytes + k_bytes + v_bytes + s_bytes);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const bool idx_i8 = (opts_.idx_kv_type == NcIdxKvType::FWHT_INT8);
    const size_t idx_row_b = idx_i8 ? nc_idx_session_row_bytes(cfg_.dsa_head_dim, opts_.idx_kv_type)
                                    : (size_t)cfg_.dsa_head_dim * 2;

    // Build canonical dsa_idx -> gpu_slot map.
    std::vector<int> dsa_gpu((size_t)cfg_.num_dsa_layers, -1);
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer == MixerKind::DSA_MQA && bw.spec.dsa_idx >= 0 && bw.spec.dsa_idx < cfg_.num_dsa_layers) {
            dsa_gpu[(size_t)bw.spec.dsa_idx] = bw.gpu_slot;
        }
    }
    for (int slot : dsa_gpu) {
        if (slot < 0) return fail("invalid", "dsa_layer_map_incomplete");
    }

    // Ensure a checkpoint at exact cur_pos_ exists (save into local temporary if not already in impl_->checkpoints).
    const bool save_mtp = impl_->mtp.loaded && impl_->mtp.pos > 0 && impl_->mtp.pos <= opts_.max_ctx &&
                          (int)impl_->prefix_kv.mtp_kv_tokens.size() >= impl_->mtp.pos;
    const uint32_t mtp_pos = save_mtp ? (uint32_t)impl_->mtp.pos : 0u;

    std::vector<const Impl::PrefixCheckpoint*> save_cks;
    for (const auto& cp : impl_->checkpoints) {
        if (cp.pos <= 0 || cp.pos > cur_pos_) continue;
        if ((int)cp.gdp.size() != cfg_.num_gdp_layers || (int)cp.saved_last_h.size() != cfg_.dim) continue;
        if (!impl_->prefix_kv.checkpoint_valid(cp, impl_->mtp.loaded)) continue;
        if (save_mtp && cp.mtp_pos > (int)mtp_pos) continue;
        save_cks.push_back(&cp);
    }
    std::sort(save_cks.begin(), save_cks.end(), [](const auto* a, const auto* b) { return a->pos < b->pos; });
    std::vector<const Impl::PrefixCheckpoint*> uniq_cks;
    for (const auto* cp : save_cks) {
        if (uniq_cks.empty() || uniq_cks.back()->pos != cp->pos) uniq_cks.push_back(cp);
        else uniq_cks.back() = cp;
    }

    Impl::PrefixCheckpoint live_cp;
    if (uniq_cks.empty() || uniq_cks.back()->pos != cur_pos_) {
        live_cp.pos = cur_pos_;
        live_cp.mtp_pos = (int)mtp_pos;
        live_cp.tokens = active_tokens_;
        live_cp.gdp.resize((size_t)cfg_.num_gdp_layers);
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = impl_->gpus[(size_t)bw.gpu_slot];
            cudaError_t ce = cudaSetDevice(g.dev_id);
            if (ce != cudaSuccess) return fail("io", cudaGetErrorString(ce));
            const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            auto& snap = live_cp.gdp[(size_t)bw.spec.gdp_idx];
            snap.q_conv.resize(q_bytes);
            snap.k_conv.resize(k_bytes);
            snap.v_conv.resize(v_bytes);
            snap.ssm.resize(s_bytes);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(snap.ssm.data(), gs.ssm, s_bytes, cudaMemcpyDeviceToHost, g.stream);
            if (ce != cudaSuccess) return fail("io", cudaGetErrorString(ce));
        }
        auto& gl = impl_->gpus.back();
        cudaError_t ce = cudaSetDevice(gl.dev_id);
        live_cp.saved_last_h.resize((size_t)cfg_.dim);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(live_cp.saved_last_h.data(), gl.d_saved_last_h,
                                 (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream);
        }
        if (ce != cudaSuccess) return fail("io", cudaGetErrorString(ce));
        for (auto& g : impl_->gpus) {
            ce = cudaSetDevice(g.dev_id);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(g.stream);
            if (ce != cudaSuccess) return fail("io", cudaGetErrorString(ce));
        }
        uniq_cks.push_back(&live_cp);
    }

    // Thin checkpoints to at most 8 spread entries on disk (always keeping pinned roots + pre-reply prompt-end
    // n-2 + reply-end n-1) so .session files stay compact (<=192 MiB GDP state) and survive [THINK] stripping.
    constexpr size_t kMaxDiskCkpts = 8;
    while (uniq_cks.size() > kMaxDiskCkpts) {
        size_t victim = uniq_cks.size();
        int best_span = INT32_MAX;
        const size_t n = uniq_cks.size();
        const size_t tail_guard = (n >= 2) ? (n - 2) : 0;
        for (size_t i = 0; i < tail_guard; ++i) {
            if (uniq_cks[i]->pinned) continue;
            const int left_pos  = (i > 0) ? uniq_cks[i - 1]->pos : 0;
            const int right_pos = uniq_cks[i + 1]->pos;
            if (right_pos - left_pos < best_span) {
                best_span = right_pos - left_pos;
                victim = i;
            }
        }
        if (victim == uniq_cks.size()) victim = (tail_guard > 0) ? (tail_guard - 1) : 0;
        uniq_cks.erase(uniq_cks.begin() + (std::ptrdiff_t)victim);
    }

    const uint32_t ntok = (uint32_t)cur_pos_;
    const uint64_t kv_tok_bytes = (uint64_t)kv_row_b * 2 + (uint64_t)idx_row_b;
    const uint64_t ckpt_entry_bytes = 8ull + ckpt_gdp_bytes + (uint64_t)cfg_.dim * 2;
    uint64_t payload_bytes = (uint64_t)ntok * sizeof(int32_t);
    if (save_mtp) payload_bytes += (uint64_t)mtp_pos * sizeof(int32_t);
    payload_bytes += (uint64_t)cfg_.num_dsa_layers * (uint64_t)ntok * kv_tok_bytes;
    if (save_mtp) payload_bytes += (uint64_t)mtp_pos * kv_tok_bytes;
    payload_bytes += (uint64_t)uniq_cks.size() * ckpt_entry_bytes;

    NcEngineSessionHeader hdr{};
    std::memcpy(hdr.magic, "NCES0001", 8);
    hdr.version = idx_i8 ? 2u : 1u;
    hdr.flags = (save_mtp ? 1u : 0u) | (idx_i8 ? 2u : 0u);
    hdr.model_hash = nc_session_model_hash(cfg_, opts_, impl_->is_gguf);
    hdr.ntok = ntok;
    hdr.mtp_pos = mtp_pos;
    hdr.n_dsa = (uint32_t)cfg_.num_dsa_layers;
    hdr.n_gdp = (uint32_t)cfg_.num_gdp_layers;
    hdr.n_ckpts = (uint32_t)uniq_cks.size();
    hdr.kv_type = static_cast<uint32_t>(opts_.kv_type);
    hdr.kv_row_bytes = (uint32_t)kv_row_b;
    hdr.idx_row_bytes = (uint32_t)idx_row_b;
    hdr.dim = (uint32_t)cfg_.dim;
    hdr.reserved0 = idx_i8 ? static_cast<uint32_t>(opts_.idx_kv_type) : 0u;
    hdr.ckpt_gdp_bytes = ckpt_gdp_bytes;
    hdr.total_payload_bytes = payload_bytes;

    const std::filesystem::path dst_path(path);
    const std::filesystem::path tmp_path(path + ".tmp");
    {
        std::error_code ec;
        if (dst_path.has_parent_path() && !dst_path.parent_path().empty()) {
            std::filesystem::create_directories(dst_path.parent_path(), ec);
        }
    }

    const uint64_t total_bytes = sizeof(NcEngineSessionHeader) + payload_bytes;
    if (idx_i8) {
        // Ensure both independent elastic INT8 K and scale VMM ranges are mapped before device copies.
        const int need_tok = save_mtp ? std::max((int)ntok, (int)mtp_pos) : (int)ntok;
        std::string map_err;
        if (!impl_->ensure_kv_mapped(need_tok, cfg_, opts_, stats_, map_err)) {
            return fail("memory", map_err.empty() ? "elastic_kv_oom" : map_err);
        }
    }
    NcSessionWriter wf;
    if (!wf.open(tmp_path.string())) return fail(nc_write_err_kind(dst_path, total_bytes), "open_tmp_failed");

    uint64_t done = 0, last_rep = 0;
    auto fail_write = [&](const char* kind, const std::string& msg) -> NcEngine::SessionResult {
        wf.abort_close();
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return fail(kind, msg);
    };

    if (!nc_write_all(wf, &hdr, sizeof(hdr), done, total_bytes, last_rep)) {
        return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_header_failed");
    }

    std::vector<int32_t> tok32(ntok);
    for (uint32_t i = 0; i < ntok; ++i) tok32[i] = (int32_t)active_tokens_[i];
    if (!nc_write_all(wf, tok32.data(), tok32.size() * sizeof(int32_t), done, total_bytes, last_rep)) {
        return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_tokens_failed");
    }

    if (save_mtp) {
        std::vector<int32_t> mtok32(mtp_pos);
        for (uint32_t i = 0; i < mtp_pos; ++i) mtok32[i] = (int32_t)impl_->prefix_kv.mtp_kv_tokens[i];
        if (!nc_write_all(wf, mtok32.data(), mtok32.size() * sizeof(int32_t), done, total_bytes, last_rep)) {
            return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_mtp_tokens_failed");
        }
    }

    NcScopedStage stage;
    std::string io_err;
    bool cuda_err = false;
    // Indexer-K payload: BF16 = idx_k_cache[n*256]; INT8 = idx_k_i8[n*128] then idx_k_scale[n*4] (two device copies).
    auto save_idx = [&](GpuCtx& sg, const DsaCache& sc, uint32_t n) -> bool {
        if (!idx_i8) {
            return nc_dev_to_file(sg.dev_id, sg.stream, sc.idx_k_cache, (size_t)n * idx_row_b, wf, stage, done, total_bytes, last_rep, io_err, cuda_err);
        }
        return nc_dev_to_file(sg.dev_id, sg.stream, sc.idx_k_i8, (size_t)n * cfg_.dsa_head_dim, wf, stage, done, total_bytes, last_rep, io_err, cuda_err) &&
               nc_dev_to_file(sg.dev_id, sg.stream, sc.idx_k_scale, (size_t)n * sizeof(float), wf, stage, done, total_bytes, last_rep, io_err, cuda_err);
    };
    const size_t kv_bytes = (size_t)ntok * kv_row_b;
    for (int d = 0; d < cfg_.num_dsa_layers; ++d) {
        auto& g = impl_->gpus[(size_t)dsa_gpu[(size_t)d]];
        const auto& dc = impl_->dsa_caches[(size_t)d];
        const bool disk_kv = (dc.disk_layer_id >= 0 && impl_->kv_disk && impl_->kv_disk->is_open());
        if (disk_kv) {
            if (!nc_kv_disk_to_file(*impl_->kv_disk, dc.disk_layer_id, false, (int)ntok, kv_row_b, wf, stage, done, total_bytes, last_rep, io_err) ||
                !nc_kv_disk_to_file(*impl_->kv_disk, dc.disk_layer_id, true,  (int)ntok, kv_row_b, wf, stage, done, total_bytes, last_rep, io_err) ||
                !save_idx(g, dc, ntok)) {
                return fail_write(cuda_err ? "io" : nc_write_err_kind(dst_path, total_bytes - done), io_err);
            }
        } else if (!nc_dev_to_file(g.dev_id, g.stream, dc.k_cache, kv_bytes, wf, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
                   !nc_dev_to_file(g.dev_id, g.stream, dc.v_cache, kv_bytes, wf, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
                   !save_idx(g, dc, ntok)) {
            return fail_write(cuda_err ? "io" : nc_write_err_kind(dst_path, total_bytes - done), io_err);
        }
    }

    if (save_mtp) {
        auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
        const auto& mc = impl_->mtp.cache;
        const size_t mkv_bytes = (size_t)mtp_pos * kv_row_b;
        const bool disk_kv = (mc.disk_layer_id >= 0 && impl_->kv_disk && impl_->kv_disk->is_open());
        if (disk_kv) {
            if (!nc_kv_disk_to_file(*impl_->kv_disk, mc.disk_layer_id, false, (int)mtp_pos, kv_row_b, wf, stage, done, total_bytes, last_rep, io_err) ||
                !nc_kv_disk_to_file(*impl_->kv_disk, mc.disk_layer_id, true,  (int)mtp_pos, kv_row_b, wf, stage, done, total_bytes, last_rep, io_err) ||
                !save_idx(gm, mc, mtp_pos)) {
                return fail_write(cuda_err ? "io" : nc_write_err_kind(dst_path, total_bytes - done), io_err);
            }
        } else if (!nc_dev_to_file(gm.dev_id, gm.stream, mc.k_cache, mkv_bytes, wf, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
                   !nc_dev_to_file(gm.dev_id, gm.stream, mc.v_cache, mkv_bytes, wf, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
                   !save_idx(gm, mc, mtp_pos)) {
            return fail_write(cuda_err ? "io" : nc_write_err_kind(dst_path, total_bytes - done), io_err);
        }
    }

    for (const auto* cp : uniq_cks) {
        const uint32_t ck_meta[2] = {(uint32_t)cp->pos, save_mtp ? (uint32_t)std::max(0, cp->mtp_pos) : 0u};
        if (!nc_write_all(wf, ck_meta, sizeof(ck_meta), done, total_bytes, last_rep)) {
            return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_ckpt_meta_failed");
        }
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            const auto& snap = cp->gdp[(size_t)gi];
            if (snap.q_conv.size() != q_bytes || snap.k_conv.size() != k_bytes ||
                snap.v_conv.size() != v_bytes || snap.ssm.size() != s_bytes) {
                return fail_write("io", "ckpt_gdp_size_mismatch");
            }
            if (!nc_write_all(wf, snap.q_conv.data(), q_bytes, done, total_bytes, last_rep) ||
                !nc_write_all(wf, snap.k_conv.data(), k_bytes, done, total_bytes, last_rep) ||
                !nc_write_all(wf, snap.v_conv.data(), v_bytes, done, total_bytes, last_rep) ||
                !nc_write_all(wf, snap.ssm.data(), s_bytes, done, total_bytes, last_rep)) {
                return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_ckpt_gdp_failed");
            }
        }
        if (!nc_write_all(wf, cp->saved_last_h.data(), (size_t)cfg_.dim * 2, done, total_bytes, last_rep)) {
            return fail_write(nc_write_err_kind(dst_path, total_bytes - done), "write_ckpt_lasth_failed");
        }
    }

    const bool finish_ok = wf.finish();
    if (!finish_ok || done != total_bytes) {
        return fail_write(nc_write_err_kind(dst_path, 4096), "flush_or_close_failed");
    }

    std::error_code ec;
#if defined(_WIN32)
    std::filesystem::remove(dst_path, ec);
    ec.clear();
#endif
    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp_path, ec2);
        return fail("io", std::string("rename_failed: ") + ec.message());
    }

    res.ok = true;
    res.tokens = (int)ntok;
    res.n_ckpts = (int)uniq_cks.size();
    res.bytes = total_bytes;
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!std::isfinite(res.ms) || res.ms < 0.0) res.ms = 0.0;
    return res;
}

NcEngine::SessionResult NcEngine::restore_session(const std::string& path) {
    NcEngine::SessionResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto fail = [&](const char* kind, const std::string& msg) -> NcEngine::SessionResult {
        res.ok = false;
        res.err_kind = kind;
        res.err_msg = msg;
        return res;
    };

    if (!impl_ || impl_->gpus.empty()) return fail("invalid", "engine_not_loaded");
    if (path.empty()) return fail("invalid", "empty_path");

    const std::filesystem::path src_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec)) return fail("invalid", "file_not_found");
    const uint64_t file_size = std::filesystem::file_size(src_path, ec);
    if (ec || file_size < sizeof(NcEngineSessionHeader)) return fail("invalid", "file_truncated");

    NcSessionReader rf;
    if (!rf.open(src_path.string(), file_size)) return fail("io", "open_failed");
    auto close_only = [&]() { rf.close(); };

    uint64_t done = 0, last_rep = 0;
    NcEngineSessionHeader hdr{};
    if (!nc_read_all(rf, &hdr, sizeof(hdr), done, file_size, last_rep)) {
        close_only();
        return fail("io", "read_header_failed");
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const uint64_t ckpt_gdp_bytes = (uint64_t)cfg_.num_gdp_layers * (uint64_t)(q_bytes + k_bytes + v_bytes + s_bytes);
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts_.kv_type);
    const bool idx_i8 = (opts_.idx_kv_type == NcIdxKvType::FWHT_INT8);
    const size_t idx_row_b = idx_i8 ? nc_idx_session_row_bytes(cfg_.dsa_head_dim, opts_.idx_kv_type)
                                    : (size_t)cfg_.dsa_head_dim * 2;
    const uint64_t cur_hash = nc_session_model_hash(cfg_, opts_, impl_->is_gguf);

    if (std::memcmp(hdr.magic, "NCES0001", 8) != 0 || hdr.version != (idx_i8 ? 2u : 1u)) {
        close_only();
        return fail("invalid", "bad_magic_or_version");
    }
    if (idx_i8 && ((hdr.flags & 2u) == 0 || hdr.reserved0 != static_cast<uint32_t>(NcIdxKvType::FWHT_INT8))) {
        close_only();
        return fail("invalid", "model_or_kv_mismatch");
    }
    if (hdr.model_hash != cur_hash ||
        hdr.n_dsa != (uint32_t)cfg_.num_dsa_layers ||
        hdr.n_gdp != (uint32_t)cfg_.num_gdp_layers ||
        hdr.kv_type != static_cast<uint32_t>(opts_.kv_type) ||
        hdr.kv_row_bytes != (uint32_t)kv_row_b ||
        hdr.idx_row_bytes != (uint32_t)idx_row_b ||
        hdr.dim != (uint32_t)cfg_.dim ||
        hdr.ckpt_gdp_bytes != ckpt_gdp_bytes) {
        close_only();
        return fail("invalid", "model_or_kv_mismatch");
    }
    if (hdr.ntok == 0 || hdr.n_ckpts == 0) {
        close_only();
        return fail("invalid", "empty_session");
    }
    if ((int)hdr.ntok > opts_.max_ctx) {
        close_only();
        return fail("memory", "session_exceeds_ctx");
    }
    const bool file_has_mtp = (hdr.flags & 1u) != 0 && hdr.mtp_pos > 0;
    const uint64_t kv_tok_bytes = (uint64_t)hdr.kv_row_bytes * 2 + (uint64_t)hdr.idx_row_bytes;
    const uint64_t ckpt_entry_bytes = 8ull + ckpt_gdp_bytes + (uint64_t)cfg_.dim * 2;
    const uint64_t expected_payload =
        (uint64_t)hdr.ntok * sizeof(int32_t) +
        (file_has_mtp ? (uint64_t)hdr.mtp_pos * sizeof(int32_t) : 0ull) +
        (uint64_t)cfg_.num_dsa_layers * (uint64_t)hdr.ntok * kv_tok_bytes +
        (file_has_mtp ? (uint64_t)hdr.mtp_pos * kv_tok_bytes : 0ull) +
        (uint64_t)hdr.n_ckpts * ckpt_entry_bytes;
    if (hdr.total_payload_bytes != expected_payload ||
        sizeof(NcEngineSessionHeader) + expected_payload != file_size) {
        close_only();
        return fail("invalid", "file_size_mismatch");
    }

    // Read & validate token IDs BEFORE touching GPU state.
    std::vector<int32_t> tok32(hdr.ntok);
    if (!nc_read_all(rf, tok32.data(), tok32.size() * sizeof(int32_t), done, file_size, last_rep)) {
        close_only();
        return fail("io", "read_tokens_failed");
    }
    std::vector<int> live_tokens(hdr.ntok);
    for (uint32_t i = 0; i < hdr.ntok; ++i) {
        if (tok32[i] == -1 || tok32[i] >= cfg_.vocab_size) {
            close_only();
            return fail("invalid", "bad_token_id");
        }
        live_tokens[i] = (int)tok32[i];
    }

    const bool restore_mtp = file_has_mtp && impl_->mtp.loaded && (int)hdr.mtp_pos <= opts_.max_ctx;
    std::vector<int> mtp_tokens;
    if (file_has_mtp) {
        if (restore_mtp) {
            std::vector<int32_t> mtok32(hdr.mtp_pos);
            if (!nc_read_all(rf, mtok32.data(), mtok32.size() * sizeof(int32_t), done, file_size, last_rep)) {
                close_only();
                return fail("io", "read_mtp_tokens_failed");
            }
            mtp_tokens.resize(hdr.mtp_pos);
            for (uint32_t i = 0; i < hdr.mtp_pos; ++i) mtp_tokens[i] = (int)mtok32[i];
        } else {
            const uint64_t skip = (uint64_t)hdr.mtp_pos * sizeof(int32_t);
            if (!rf.seek_cur((int64_t)skip)) {
                close_only();
                return fail("io", "seek_mtp_tokens_failed");
            }
            done += skip;
        }
    }

    std::vector<int> dsa_gpu((size_t)cfg_.num_dsa_layers, -1);
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer == MixerKind::DSA_MQA && bw.spec.dsa_idx >= 0 && bw.spec.dsa_idx < cfg_.num_dsa_layers) {
            dsa_gpu[(size_t)bw.spec.dsa_idx] = bw.gpu_slot;
        }
    }
    for (int slot : dsa_gpu) {
        if (slot < 0) { close_only(); return fail("invalid", "dsa_layer_map_incomplete"); }
    }

    // Ensure elastic VMM KV memory BEFORE overwriting GPU KV.
    const int need_tok = restore_mtp ? std::max((int)hdr.ntok, (int)hdr.mtp_pos) : (int)hdr.ntok;
    std::string map_err;
    if (!impl_->ensure_kv_mapped(need_tok, cfg_, opts_, stats_, map_err)) {
        close_only();
        return fail("memory", map_err.empty() ? "elastic_kv_oom" : map_err);
    }

    // Past this point we overwrite GPU KV; clean-reset on any failure so the engine remains in step.
    auto abort_dirty = [&](const char* kind, const std::string& msg) -> NcEngine::SessionResult {
        close_only();
        reset_state();
        impl_->prefix_kv.clear();
        impl_->checkpoints.clear();
        return fail(kind, msg);
    };

    NcScopedStage stage;
    std::string io_err;
    auto restore_idx = [&](GpuCtx& rg, DsaCache& rc, uint32_t n) -> bool {
        if (!idx_i8) {
            return nc_file_to_dev(rg.dev_id, rg.stream, rf, rc.idx_k_cache, (size_t)n * idx_row_b, stage, done, file_size, last_rep, io_err);
        }
        return nc_file_to_dev(rg.dev_id, rg.stream, rf, rc.idx_k_i8, (size_t)n * cfg_.dsa_head_dim, stage, done, file_size, last_rep, io_err) &&
               nc_file_to_dev(rg.dev_id, rg.stream, rf, rc.idx_k_scale, (size_t)n * sizeof(float), stage, done, file_size, last_rep, io_err);
    };
    const size_t kv_bytes = (size_t)hdr.ntok * kv_row_b;
    for (int d = 0; d < cfg_.num_dsa_layers; ++d) {
        auto& g = impl_->gpus[(size_t)dsa_gpu[(size_t)d]];
        auto& dc = impl_->dsa_caches[(size_t)d];
        const bool disk_kv = (dc.disk_layer_id >= 0 && impl_->kv_disk && impl_->kv_disk->is_open());
        if (disk_kv) {
            if (!nc_file_to_kv_disk(*impl_->kv_disk, g.dev_id, g.stream, dc, (int)hdr.ntok, kv_row_b, rf, done, file_size, last_rep, io_err) ||
                !restore_idx(g, dc, hdr.ntok)) {
                return abort_dirty("io", io_err);
            }
        } else if (!nc_file_to_dev(g.dev_id, g.stream, rf, dc.k_cache, kv_bytes, stage, done, file_size, last_rep, io_err) ||
                   !nc_file_to_dev(g.dev_id, g.stream, rf, dc.v_cache, kv_bytes, stage, done, file_size, last_rep, io_err) ||
                   !restore_idx(g, dc, hdr.ntok)) {
            return abort_dirty("io", io_err);
        }
    }

    if (file_has_mtp) {
        if (restore_mtp) {
            auto& gm = impl_->gpus[(size_t)impl_->mtp.gpu_slot];
            auto& mc = impl_->mtp.cache;
            const size_t mkv_bytes = (size_t)hdr.mtp_pos * kv_row_b;
            const bool disk_kv = (mc.disk_layer_id >= 0 && impl_->kv_disk && impl_->kv_disk->is_open());
            if (disk_kv) {
                if (!nc_file_to_kv_disk(*impl_->kv_disk, gm.dev_id, gm.stream, mc, (int)hdr.mtp_pos, kv_row_b, rf, done, file_size, last_rep, io_err) ||
                    !restore_idx(gm, mc, hdr.mtp_pos)) {
                    return abort_dirty("io", io_err);
                }
            } else if (!nc_file_to_dev(gm.dev_id, gm.stream, rf, mc.k_cache, mkv_bytes, stage, done, file_size, last_rep, io_err) ||
                       !nc_file_to_dev(gm.dev_id, gm.stream, rf, mc.v_cache, mkv_bytes, stage, done, file_size, last_rep, io_err) ||
                       !restore_idx(gm, mc, hdr.mtp_pos)) {
                return abort_dirty("io", io_err);
            }
        } else {
            const uint64_t skip = (uint64_t)hdr.mtp_pos * kv_tok_bytes;
            if (!rf.seek_cur((int64_t)skip)) return abort_dirty("io", "seek_mtp_kv_failed");
            done += skip;
        }
    }

    const uint32_t keep_cap = (uint32_t)Impl::kMaxCheckpoints;
    auto should_keep = [&](uint32_t idx) -> bool {
        if (hdr.n_ckpts <= keep_cap) return true;
        if (keep_cap <= 1) return idx + 1 == hdr.n_ckpts;
        if (idx == 0) return true;
        return idx >= hdr.n_ckpts - (keep_cap - 1);
    };

    std::vector<Impl::PrefixCheckpoint> cks_new;
    cks_new.reserve(std::min(hdr.n_ckpts, keep_cap));
    uint32_t prev_pos = 0;
    for (uint32_t ci = 0; ci < hdr.n_ckpts; ++ci) {
        uint32_t ck_meta[2] = {0, 0};
        if (!nc_read_all(rf, ck_meta, sizeof(ck_meta), done, file_size, last_rep)) {
            return abort_dirty("io", "read_ckpt_meta_failed");
        }
        const uint32_t ck_pos = ck_meta[0];
        const uint32_t ck_mtp = ck_meta[1];
        if (ck_pos == 0 || ck_pos > hdr.ntok || ck_pos <= prev_pos) {
            return abort_dirty("invalid", "corrupt_ckpt_order");
        }
        if (restore_mtp && ck_mtp > hdr.mtp_pos) {
            return abort_dirty("invalid", "corrupt_ckpt_mtp_pos");
        }
        prev_pos = ck_pos;
        if (!should_keep(ci)) {
            const uint64_t skip = ckpt_gdp_bytes + (uint64_t)cfg_.dim * 2;
            if (!rf.seek_cur((int64_t)skip)) return abort_dirty("io", "seek_ckpt_failed");
            done += skip;
            continue;
        }

        Impl::PrefixCheckpoint cp;
        cp.pos = (int)ck_pos;
        cp.mtp_pos = restore_mtp ? (int)ck_mtp : 0;
        cp.tokens.assign(live_tokens.begin(), live_tokens.begin() + ck_pos);
        if (restore_mtp && cp.mtp_pos > 0) {
            cp.mtp_tokens.assign(mtp_tokens.begin(), mtp_tokens.begin() + cp.mtp_pos);
        }
        cp.gdp.resize((size_t)cfg_.num_gdp_layers);
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            auto& snap = cp.gdp[(size_t)gi];
            snap.q_conv.resize(q_bytes);
            snap.k_conv.resize(k_bytes);
            snap.v_conv.resize(v_bytes);
            snap.ssm.resize(s_bytes);
            if (!nc_read_all(rf, snap.q_conv.data(), q_bytes, done, file_size, last_rep) ||
                !nc_read_all(rf, snap.k_conv.data(), k_bytes, done, file_size, last_rep) ||
                !nc_read_all(rf, snap.v_conv.data(), v_bytes, done, file_size, last_rep) ||
                !nc_read_all(rf, snap.ssm.data(), s_bytes, done, file_size, last_rep)) {
                return abort_dirty("io", "read_ckpt_gdp_failed");
            }
        }
        cp.saved_last_h.resize((size_t)cfg_.dim);
        if (!nc_read_all(rf, cp.saved_last_h.data(), (size_t)cfg_.dim * 2, done, file_size, last_rep)) {
            return abort_dirty("io", "read_ckpt_lasth_failed");
        }
        // Re-pin Tekken v15 system/tools/settings root checkpoints after RESTORE so spread eviction keeps them.
        if (ck_pos >= 16 && ck_pos < hdr.ntok) {
            const int last_tok = live_tokens[ck_pos - 1];
            if (last_tok == 18 || last_tok == 6 || last_tok == 37) cp.pinned = true;
        }
        cks_new.push_back(std::move(cp));
    }

    const int64_t end_pos = rf.tell();
    close_only();
    if (cks_new.empty() || cks_new.back().pos != (int)hdr.ntok || end_pos != (int64_t)file_size) {
        return abort_dirty("invalid", "ckpt_tail_mismatch");
    }

    // Upload the final checkpoint's GDP states + saved_last_h so GPU state is live at hdr.ntok.
    const auto& tail = cks_new.back();
    for (const auto& bw : impl_->blocks) {
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaError_t ce = cudaSetDevice(g.dev_id);
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = tail.gdp[(size_t)bw.spec.gdp_idx];
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(gs.ssm, snap.ssm.data(), s_bytes, cudaMemcpyHostToDevice, g.stream);
        if (ce != cudaSuccess) return abort_dirty("io", cudaGetErrorString(ce));
    }
    auto& gl = impl_->gpus.back();
    {
        cudaError_t ce = cudaSetDevice(gl.dev_id);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(gl.d_saved_last_h, tail.saved_last_h.data(),
                                 (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream);
        }
        if (ce != cudaSuccess) return abort_dirty("io", cudaGetErrorString(ce));
    }
    for (auto& g : impl_->gpus) {
        cudaError_t ce = cudaSetDevice(g.dev_id);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(g.stream);
        if (ce != cudaSuccess) return abort_dirty("io", cudaGetErrorString(ce));
    }

    cur_pos_ = (int)hdr.ntok;
    active_tokens_ = live_tokens;
    impl_->prefix_kv.kv_tokens = std::move(live_tokens);
    if (restore_mtp) {
        impl_->mtp.pos = (int)hdr.mtp_pos;
        impl_->prefix_kv.mtp_kv_tokens = std::move(mtp_tokens);
    } else {
        if (impl_->mtp.loaded) impl_->mtp.pos = 0;
        impl_->prefix_kv.mtp_kv_tokens.clear();
    }
    impl_->checkpoints = std::move(cks_new);
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;

    res.ok = true;
    res.tokens = (int)hdr.ntok;
    res.n_ckpts = (int)impl_->checkpoints.size();
    res.bytes = file_size;
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!std::isfinite(res.ms) || res.ms < 0.0) res.ms = 0.0;
    return res;
}
