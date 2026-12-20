// ncx_session_io.inc - Disk session SAVE / RESTORE for the ncx (.strata v3.1 pack) NemoChonk runtime.
// Included by ncx_serve.inc inside ncx_main.cu's anonymous namespace (after Engine, NcxCkpt, ncx_ckpt_layer_bytes, ncx_lcp, now_s).
//
// Wire protocol (Strata server.py StrataEngine._session_file):
//   in : SAVE <path>    | RESTORE <path>
//   out: SESSION <done> <total>                  (optional progress heartbeat)
//        SAVED <tokens> <bytes> <ms>             | RESTORED <tokens> <bytes> <ms>
//        SERR <invalid|storage|memory|io> 0 <reason>
//
// Binary layout ("NCXS0001", version 1):
//   [0..511]     NcxSessionHeader (512 bytes)
//   [tokens]     int32_t live[ntok]
//   [dsa kv]     for each DSA layer (l.mixer == 2): kc[ntok*ATT_HD*2], vc[ntok*ATT_HD*2], ikc[ntok*IDX_HD*2]
//   [mtp kv]     if (flags & 1) && mpos > 0: mtp.kc[mpos*ATT_HD*2], mtp.vc[mpos*ATT_HD*2], mtp.ikc[mpos*IDX_HD*2]
//   [ckpts]      n_ckpts entries sorted ascending by ck_ntok (last entry always has ck_ntok == ntok):
//                  uint32_t ck_ntok, uint32_t ck_flags (bit0 = has hprev[H*2])
//                  uint8_t  blob[ckpt_blob_bytes]
//                  uint16_t hprev[H] (only if ck_flags & 1)

struct NcxSessionHeader {
    char     magic[8];            // "NCXS0001"
    uint32_t version;             // 1
    uint32_t flags;               // bit 0: MTP KV saved
    uint64_t model_hash;          // FNV-1a of pack identity + model dims
    uint32_t ntok;                // live token count (== e.pos)
    uint32_t n_dsa;               // count of DSA layers (l.mixer == 2)
    uint32_t n_gdp;               // count of GDP layers (l.mixer == 1)
    uint32_t n_ckpts;             // >= 1
    uint32_t mpos;                // MTP KV position when (flags & 1), else 0
    uint32_t att_hd;              // ATT_HD (256)
    uint32_t idx_hd;              // IDX_HD (128)
    uint32_t h_dim;               // H (3072)
    uint64_t ckpt_blob_bytes;     // ncx_ckpt_layer_bytes() * n_gdp
    uint64_t total_payload_bytes; // exact bytes following this 512-byte header
    uint8_t  reserved[512 - 72];
};
static_assert(sizeof(NcxSessionHeader) == 512, "NcxSessionHeader must be 512 bytes");

struct NcxSessionStage {
    static constexpr size_t kBytes = 4u << 20;  // 4 MiB pinned host bounce buffer (zero RAM bloat)
    uint8_t* ptr = nullptr;
    bool pinned = false;
    std::vector<uint8_t> fallback;

    uint8_t* ensure() {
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

    ~NcxSessionStage() {
        if (pinned && ptr) {
            (void)cudaFreeHost(ptr);
            ptr = nullptr;
            pinned = false;
        }
    }
};

static inline int ncx_fseek64(std::FILE* fp, int64_t off, int origin) {
#if defined(_WIN32)
    return _fseeki64(fp, off, origin);
#else
    return fseeko(fp, static_cast<off_t>(off), origin);
#endif
}

static inline int64_t ncx_ftell64(std::FILE* fp) {
#if defined(_WIN32)
    return static_cast<int64_t>(_ftelli64(fp));
#else
    return static_cast<int64_t>(ftello(fp));
#endif
}

static inline std::string ncx_clean_reason(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c == '\r' || c == '\n' || c == '\0') out.push_back(' ');
        else out.push_back(c);
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.empty()) out = "error";
    return out;
}

static inline void ncx_print_serr(const char* kind, const std::string& reason) {
    const std::string clean = ncx_clean_reason(reason);
    std::printf("SERR %s 0 %s\n", kind, clean.c_str());
    std::fflush(stdout);
}

static inline uint64_t ncx_fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t ncx_session_model_hash(const Engine& e, uint32_t n_dsa, uint32_t n_gdp) {
    uint64_t h = 14695981039346656037ull;
    if (!e.pack.manifest_text.empty()) {
        h = ncx_fnv1a_bytes(h, e.pack.manifest_text.data(), e.pack.manifest_text.size());
    }
    const uint64_t vals[] = {
        e.pack.size,
        (uint64_t)e.pack.profile,
        (uint64_t)n_dsa,
        (uint64_t)n_gdp,
        (uint64_t)H,
        (uint64_t)VOCAB,
        (uint64_t)ATT_HD,
        (uint64_t)IDX_HD,
        (uint64_t)ncx_ckpt_layer_bytes(),
    };
    return ncx_fnv1a_bytes(h, vals, sizeof(vals));
}

static inline void ncx_maybe_progress(uint64_t done, uint64_t total, uint64_t& last_reported) {
    if (total < (32ull << 20)) return;
    if (done > total) done = total;
    if (done >= last_reported + (16ull << 20) && done < total) {
        std::printf("SESSION %llu %llu\n", (unsigned long long)done, (unsigned long long)total);
        std::fflush(stdout);
        last_reported = done;
    }
}

static inline const char* ncx_write_err_kind(const std::filesystem::path& p, uint64_t need_bytes) {
    std::error_code ec;
    const std::filesystem::path dir = p.has_parent_path() ? p.parent_path() : std::filesystem::path(".");
    const auto sp = std::filesystem::space(dir, ec);
    if (!ec && sp.available < need_bytes) return "storage";
    return "io";
}

static bool ncx_write_all(std::FILE* fp, const void* src, size_t n, uint64_t& done, uint64_t total, uint64_t& last_rep) {
    if (n == 0) return true;
    if (std::fwrite(src, 1, n, fp) != n) return false;
    done += n;
    ncx_maybe_progress(done, total, last_rep);
    return true;
}

static bool ncx_read_all(std::FILE* fp, void* dst, size_t n, uint64_t& done, uint64_t total, uint64_t& last_rep) {
    if (n == 0) return true;
    if (std::fread(dst, 1, n, fp) != n) return false;
    done += n;
    ncx_maybe_progress(done, total, last_rep);
    return true;
}

static bool ncx_dev_to_file(const void* d_src, size_t nbytes, std::FILE* fp, cudaStream_t st,
                            NcxSessionStage& stage, uint64_t& done, uint64_t total, uint64_t& last_rep,
                            std::string& err, bool& is_cuda_err) {
    is_cuda_err = false;
    if (nbytes == 0) return true;
    uint8_t* buf = stage.ensure();
    const uint8_t* dp = static_cast<const uint8_t*>(d_src);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(NcxSessionStage::kBytes, nbytes - off);
        cudaError_t ce = cudaMemcpyAsync(buf, dp + off, chunk, cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
            is_cuda_err = true;
            err = std::string("gpu_d2h_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!ncx_write_all(fp, buf, chunk, done, total, last_rep)) {
            err = "file_write_failed";
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool ncx_file_to_dev(std::FILE* fp, void* d_dst, size_t nbytes, cudaStream_t st,
                            NcxSessionStage& stage, uint64_t& done, uint64_t total, uint64_t& last_rep,
                            std::string& err) {
    if (nbytes == 0) return true;
    uint8_t* buf = stage.ensure();
    uint8_t* dp = static_cast<uint8_t*>(d_dst);
    size_t off = 0;
    while (off < nbytes) {
        const size_t chunk = std::min(NcxSessionStage::kBytes, nbytes - off);
        if (!ncx_read_all(fp, buf, chunk, done, total, last_rep)) {
            err = "file_read_failed";
            return false;
        }
        cudaError_t ce = cudaMemcpyAsync(dp + off, buf, chunk, cudaMemcpyHostToDevice, st);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
            err = std::string("gpu_h2d_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool ncx_ckpt_save_safe(Engine& e, NcxCkpt& c, size_t expected_blob_bytes, std::string& err) {
    c.blob.resize(expected_blob_bytes);
    size_t off = 0;
    const size_t lb = ncx_ckpt_layer_bytes();
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + lb > c.blob.size()) { err = "gdp_layer_count_mismatch"; return false; }
        uint8_t* b = c.blob.data() + off;
        cudaError_t ce = cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st);
        if (ce != cudaSuccess) {
            err = std::string("gdp_d2h_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += lb;
    }
    c.mtp_ok = e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0 && e.mtp.h_prev != nullptr;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        cudaError_t ce = cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st);
        if (ce != cudaSuccess) {
            err = std::string("mtp_hprev_d2h_failed: ") + cudaGetErrorString(ce);
            return false;
        }
    } else {
        c.hprev.clear();
    }
    cudaError_t ce = cudaStreamSynchronize(e.st);
    if (ce != cudaSuccess) {
        err = std::string("stream_sync_failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

static bool ncx_ckpt_restore_safe(Engine& e, const NcxCkpt& c, bool restore_mtp, std::string& err) {
    size_t off = 0;
    const size_t lb = ncx_ckpt_layer_bytes();
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + lb > c.blob.size()) { err = "gdp_blob_truncated"; return false; }
        const uint8_t* b = c.blob.data() + off;
        cudaError_t ce = cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st);
        if (ce != cudaSuccess) {
            err = std::string("gdp_h2d_failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += lb;
    }
    if (restore_mtp && e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H && e.mtp.h_prev) {
        cudaError_t ce = cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st);
        if (ce != cudaSuccess) {
            err = std::string("mtp_hprev_h2d_failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    cudaError_t ce = cudaStreamSynchronize(e.st);
    if (ce != cudaSuccess) {
        err = std::string("stream_sync_failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

static void ncx_handle_save(Engine& e, const std::string& path, const std::vector<int>& live,
                            const std::vector<NcxCkpt>& cks, bool cur_img, NcxSessionStage& stage) {
    const double t0 = now_s();
    if (path.empty()) { ncx_print_serr("invalid", "empty_path"); return; }
    if (cur_img) { ncx_print_serr("invalid", "image_session_not_supported"); return; }
    if (e.pos <= 0 || live.size() != (size_t)e.pos) { ncx_print_serr("invalid", "no_live_session"); return; }

    uint32_t n_dsa = 0, n_gdp = 0;
    for (const auto& l : e.L) {
        if (l.mixer == 2) ++n_dsa;
        else if (l.mixer == 1) ++n_gdp;
    }
    if (n_dsa == 0 || n_gdp == 0) { ncx_print_serr("invalid", "engine_layers_not_ready"); return; }
    const uint64_t ckpt_blob_bytes = (uint64_t)ncx_ckpt_layer_bytes() * (uint64_t)n_gdp;

    // Gather all valid checkpoints matching the live sequence, sorted ascending by length.
    std::vector<const NcxCkpt*> save_cks;
    save_cks.reserve(cks.size() + 1);
    for (const auto& c : cks) {
        if (c.toks.empty() || c.toks.size() > (size_t)e.pos) continue;
        if (c.blob.size() != ckpt_blob_bytes) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) != c.toks.size()) continue;
        save_cks.push_back(&c);
    }
    std::sort(save_cks.begin(), save_cks.end(), [](const NcxCkpt* a, const NcxCkpt* b) {
        if (a->toks.size() != b->toks.size()) return a->toks.size() < b->toks.size();
        return a->used > b->used;
    });
    std::vector<const NcxCkpt*> uniq_cks;
    uniq_cks.reserve(save_cks.size() + 1);
    for (const NcxCkpt* c : save_cks) {
        if (uniq_cks.empty() || uniq_cks.back()->toks.size() != c->toks.size()) uniq_cks.push_back(c);
    }

    // Ensure the final checkpoint covers exact e.pos so RESTORE always leaves GPU GDP state live at e.pos.
    NcxCkpt live_ck;
    if (uniq_cks.empty() || uniq_cks.back()->toks.size() != (size_t)e.pos) {
        live_ck.toks = live;
        std::string cerr;
        if (!ncx_ckpt_save_safe(e, live_ck, (size_t)ckpt_blob_bytes, cerr)) {
            ncx_print_serr("io", cerr);
            return;
        }
        uniq_cks.push_back(&live_ck);
    }

    const bool save_mtp = e.mtp.loaded && e.mtp.mpos > 0 && e.mtp.mpos <= e.max_ctx &&
                          e.mtp.l.dsa.kc && e.mtp.l.dsa.vc && e.mtp.l.dsa.ikc;
    const uint32_t mpos = save_mtp ? (uint32_t)e.mtp.mpos : 0u;
    const uint32_t ntok = (uint32_t)e.pos;
    const uint64_t kv_tok_bytes = (uint64_t)ATT_HD * 2 + (uint64_t)ATT_HD * 2 + (uint64_t)IDX_HD * 2;

    uint64_t payload_bytes = (uint64_t)ntok * sizeof(int32_t);
    payload_bytes += (uint64_t)n_dsa * (uint64_t)ntok * kv_tok_bytes;
    if (save_mtp) payload_bytes += (uint64_t)mpos * kv_tok_bytes;
    auto ck_has_hprev = [&](const NcxCkpt* c) -> bool {
        return save_mtp && c->mtp_ok && c->hprev.size() == (size_t)H &&
               c->toks.size() >= 1 && (c->toks.size() - 1) <= (size_t)mpos;
    };
    for (const NcxCkpt* c : uniq_cks) {
        payload_bytes += 8ull + ckpt_blob_bytes;
        if (ck_has_hprev(c)) payload_bytes += (uint64_t)H * 2;
    }

    NcxSessionHeader hdr{};
    std::memcpy(hdr.magic, "NCXS0001", 8);
    hdr.version = 1;
    hdr.flags = save_mtp ? 1u : 0u;
    hdr.model_hash = ncx_session_model_hash(e, n_dsa, n_gdp);
    hdr.ntok = ntok;
    hdr.n_dsa = n_dsa;
    hdr.n_gdp = n_gdp;
    hdr.n_ckpts = (uint32_t)uniq_cks.size();
    hdr.mpos = mpos;
    hdr.att_hd = (uint32_t)ATT_HD;
    hdr.idx_hd = (uint32_t)IDX_HD;
    hdr.h_dim = (uint32_t)H;
    hdr.ckpt_blob_bytes = ckpt_blob_bytes;
    hdr.total_payload_bytes = payload_bytes;

    const std::filesystem::path dst_path(path);
    const std::filesystem::path tmp_path(path + ".tmp");
    {
        std::error_code ec;
        if (dst_path.has_parent_path() && !dst_path.parent_path().empty()) {
            std::filesystem::create_directories(dst_path.parent_path(), ec);
        }
    }

    const uint64_t total_bytes = sizeof(NcxSessionHeader) + payload_bytes;
    std::FILE* fp = std::fopen(tmp_path.string().c_str(), "wb");
    if (!fp) {
        ncx_print_serr(ncx_write_err_kind(dst_path, total_bytes), "open_tmp_failed");
        return;
    }

    uint64_t done = 0, last_rep = 0;
    auto fail_write = [&](const char* kind, const std::string& msg) {
        if (fp) { std::fclose(fp); fp = nullptr; }
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        ncx_print_serr(kind, msg);
    };

    if (!ncx_write_all(fp, &hdr, sizeof(hdr), done, total_bytes, last_rep)) {
        fail_write(ncx_write_err_kind(dst_path, total_bytes - done), "write_header_failed");
        return;
    }

    // Write live token IDs as int32_t.
    std::vector<int32_t> tok32(ntok);
    for (uint32_t i = 0; i < ntok; ++i) tok32[i] = (int32_t)live[i];
    if (!ncx_write_all(fp, tok32.data(), tok32.size() * sizeof(int32_t), done, total_bytes, last_rep)) {
        fail_write(ncx_write_err_kind(dst_path, total_bytes - done), "write_tokens_failed");
        return;
    }

    // Stream trunk DSA KV caches from GPU via 4 MiB pinned bounce buffer.
    std::string io_err;
    bool cuda_err = false;
    const size_t kc_bytes = (size_t)ntok * (size_t)ATT_HD * 2;
    const size_t vc_bytes = (size_t)ntok * (size_t)ATT_HD * 2;
    const size_t ikc_bytes = (size_t)ntok * (size_t)IDX_HD * 2;
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        if (!ncx_dev_to_file(l.dsa.kc, kc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
            !ncx_dev_to_file(l.dsa.vc, vc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
            !ncx_dev_to_file(l.dsa.ikc, ikc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err)) {
            fail_write(cuda_err ? "io" : ncx_write_err_kind(dst_path, total_bytes - done), io_err);
            return;
        }
    }

    // Optional MTP DSA KV caches.
    if (save_mtp) {
        const size_t mkc_bytes = (size_t)mpos * (size_t)ATT_HD * 2;
        const size_t mvc_bytes = (size_t)mpos * (size_t)ATT_HD * 2;
        const size_t mikc_bytes = (size_t)mpos * (size_t)IDX_HD * 2;
        if (!ncx_dev_to_file(e.mtp.l.dsa.kc, mkc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
            !ncx_dev_to_file(e.mtp.l.dsa.vc, mvc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err) ||
            !ncx_dev_to_file(e.mtp.l.dsa.ikc, mikc_bytes, fp, e.st, stage, done, total_bytes, last_rep, io_err, cuda_err)) {
            fail_write(cuda_err ? "io" : ncx_write_err_kind(dst_path, total_bytes - done), io_err);
            return;
        }
    }

    // GDP checkpoints.
    for (const NcxCkpt* c : uniq_cks) {
        const bool hp = ck_has_hprev(c);
        const uint32_t ck_meta[2] = {(uint32_t)c->toks.size(), hp ? 1u : 0u};
        if (!ncx_write_all(fp, ck_meta, sizeof(ck_meta), done, total_bytes, last_rep) ||
            !ncx_write_all(fp, c->blob.data(), (size_t)ckpt_blob_bytes, done, total_bytes, last_rep) ||
            (hp && !ncx_write_all(fp, c->hprev.data(), (size_t)H * 2, done, total_bytes, last_rep))) {
            fail_write(ncx_write_err_kind(dst_path, total_bytes - done), "write_ckpt_failed");
            return;
        }
    }

    const bool flush_ok = (std::fflush(fp) == 0);
    const bool close_ok = (std::fclose(fp) == 0);
    fp = nullptr;
    if (!flush_ok || !close_ok || done != total_bytes) {
        fail_write(ncx_write_err_kind(dst_path, 4096), "flush_or_close_failed");
        return;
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
        ncx_print_serr("io", std::string("rename_failed: ") + ec.message());
        return;
    }

    double ms = (now_s() - t0) * 1000.0;
    if (!std::isfinite(ms) || ms < 0.0) ms = 0.0;
    std::printf("SAVED %u %llu %.2f\n", ntok, (unsigned long long)total_bytes, ms);
    std::fflush(stdout);
}

static void ncx_handle_restore(Engine& e, const std::string& path, std::vector<int>& live,
                               std::vector<NcxCkpt>& cks, bool& cur_img, uint64_t& clock,
                               int max_ckpts, NcxSessionStage& stage) {
    const double t0 = now_s();
    if (path.empty()) { ncx_print_serr("invalid", "empty_path"); return; }

    const std::filesystem::path src_path(path);
    std::error_code ec;
    if (!std::filesystem::exists(src_path, ec)) {
        ncx_print_serr("invalid", "file_not_found");
        return;
    }
    const uint64_t file_size = std::filesystem::file_size(src_path, ec);
    if (ec || file_size < sizeof(NcxSessionHeader)) {
        ncx_print_serr("invalid", "file_truncated");
        return;
    }

    std::FILE* fp = std::fopen(src_path.string().c_str(), "rb");
    if (!fp) {
        ncx_print_serr("io", "open_failed");
        return;
    }

    auto close_only = [&]() {
        if (fp) { std::fclose(fp); fp = nullptr; }
    };

    uint64_t done = 0, last_rep = 0;
    NcxSessionHeader hdr{};
    if (!ncx_read_all(fp, &hdr, sizeof(hdr), done, file_size, last_rep)) {
        close_only();
        ncx_print_serr("io", "read_header_failed");
        return;
    }

    uint32_t n_dsa = 0, n_gdp = 0;
    for (const auto& l : e.L) {
        if (l.mixer == 2) ++n_dsa;
        else if (l.mixer == 1) ++n_gdp;
    }
    const uint64_t ckpt_blob_bytes = (uint64_t)ncx_ckpt_layer_bytes() * (uint64_t)n_gdp;
    const uint64_t cur_hash = ncx_session_model_hash(e, n_dsa, n_gdp);

    if (std::memcmp(hdr.magic, "NCXS0001", 8) != 0 || hdr.version != 1) {
        close_only();
        ncx_print_serr("invalid", "bad_magic_or_version");
        return;
    }
    if (hdr.model_hash != cur_hash || hdr.n_dsa != n_dsa || hdr.n_gdp != n_gdp ||
        hdr.att_hd != (uint32_t)ATT_HD || hdr.idx_hd != (uint32_t)IDX_HD ||
        hdr.h_dim != (uint32_t)H || hdr.ckpt_blob_bytes != ckpt_blob_bytes) {
        close_only();
        ncx_print_serr("invalid", "model_mismatch");
        return;
    }
    if (hdr.ntok == 0 || hdr.n_ckpts == 0) {
        close_only();
        ncx_print_serr("invalid", "empty_session");
        return;
    }
    if ((int)hdr.ntok > e.max_ctx) {
        close_only();
        ncx_print_serr("memory", "session_exceeds_ctx");
        return;
    }
    if (sizeof(NcxSessionHeader) + hdr.total_payload_bytes != file_size) {
        close_only();
        ncx_print_serr("invalid", "file_size_mismatch");
        return;
    }
    const bool file_has_mtp = (hdr.flags & 1u) != 0 && hdr.mpos > 0;
    const uint64_t kv_tok_bytes = (uint64_t)ATT_HD * 2 + (uint64_t)ATT_HD * 2 + (uint64_t)IDX_HD * 2;
    const uint64_t min_payload =
        (uint64_t)hdr.ntok * sizeof(int32_t) +
        (uint64_t)n_dsa * (uint64_t)hdr.ntok * kv_tok_bytes +
        (file_has_mtp ? (uint64_t)hdr.mpos * kv_tok_bytes : 0ull) +
        (uint64_t)hdr.n_ckpts * (8ull + ckpt_blob_bytes);
    if (hdr.total_payload_bytes < min_payload) {
        close_only();
        ncx_print_serr("invalid", "corrupt_payload_size");
        return;
    }

    // Validate token IDs BEFORE touching GPU state.
    std::vector<int32_t> tok32(hdr.ntok);
    if (!ncx_read_all(fp, tok32.data(), tok32.size() * sizeof(int32_t), done, file_size, last_rep)) {
        close_only();
        ncx_print_serr("io", "read_tokens_failed");
        return;
    }
    std::vector<int> live_new(hdr.ntok);
    for (uint32_t i = 0; i < hdr.ntok; ++i) {
        if (tok32[i] < 0 || tok32[i] >= VOCAB) {
            close_only();
            ncx_print_serr("invalid", "bad_token_id");
            return;
        }
        live_new[i] = (int)tok32[i];
    }

    // Map elastic KV memory BEFORE mutating GPU KV so OOM leaves the previous live session intact.
    if (e.kv_elastic) {
        if (!e.kv_arena.ensure((size_t)hdr.ntok)) {
            close_only();
            ncx_print_serr("memory", "elastic_kv_oom");
            return;
        }
    }
#if defined(STRATA_USE_HIP)
    if (e.elastic_kv) {
        const int upto_m = std::min(e.max_ctx, (((int)hdr.ntok + 4095) / 4096) * 4096 + 8192);
        for (size_t i = 0; i < e.ekv.size(); ++i) {
            if (!e.ekv[i].ensure(std::min((size_t)upto_m * e.ekv_bpt[i], e.ekv[i].reserved_bytes()))) {
                close_only();
                ncx_print_serr("memory", "elastic_kv_oom");
                return;
            }
        }
    }
#endif

    // From here on we overwrite GPU KV; any failure cleanly resets live state so the engine stays in step.
    auto abort_dirty = [&](const char* kind, const std::string& msg) {
        close_only();
        e.reset();
        e.mtp.mpos = 0;
        live.clear();
        cks.clear();
        cur_img = false;
        ncx_print_serr(kind, msg);
    };

    std::string io_err;
    const size_t kc_bytes = (size_t)hdr.ntok * (size_t)ATT_HD * 2;
    const size_t vc_bytes = (size_t)hdr.ntok * (size_t)ATT_HD * 2;
    const size_t ikc_bytes = (size_t)hdr.ntok * (size_t)IDX_HD * 2;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        if (!ncx_file_to_dev(fp, l.dsa.kc, kc_bytes, e.st, stage, done, file_size, last_rep, io_err) ||
            !ncx_file_to_dev(fp, l.dsa.vc, vc_bytes, e.st, stage, done, file_size, last_rep, io_err) ||
            !ncx_file_to_dev(fp, l.dsa.ikc, ikc_bytes, e.st, stage, done, file_size, last_rep, io_err)) {
            abort_dirty("io", io_err);
            return;
        }
    }

    const bool restore_mtp = file_has_mtp && e.mtp.loaded && (int)hdr.mpos <= e.max_ctx &&
                             e.mtp.l.dsa.kc && e.mtp.l.dsa.vc && e.mtp.l.dsa.ikc;
    if (file_has_mtp) {
        const size_t mkc_bytes = (size_t)hdr.mpos * (size_t)ATT_HD * 2;
        const size_t mvc_bytes = (size_t)hdr.mpos * (size_t)ATT_HD * 2;
        const size_t mikc_bytes = (size_t)hdr.mpos * (size_t)IDX_HD * 2;
        if (restore_mtp) {
            if (!ncx_file_to_dev(fp, e.mtp.l.dsa.kc, mkc_bytes, e.st, stage, done, file_size, last_rep, io_err) ||
                !ncx_file_to_dev(fp, e.mtp.l.dsa.vc, mvc_bytes, e.st, stage, done, file_size, last_rep, io_err) ||
                !ncx_file_to_dev(fp, e.mtp.l.dsa.ikc, mikc_bytes, e.st, stage, done, file_size, last_rep, io_err)) {
                abort_dirty("io", io_err);
                return;
            }
        } else {
            const uint64_t skip = (uint64_t)hdr.mpos * kv_tok_bytes;
            if (ncx_fseek64(fp, (int64_t)skip, SEEK_CUR) != 0) {
                abort_dirty("io", "seek_mtp_failed");
                return;
            }
            done += skip;
        }
    }

    // Decide which checkpoints to retain (always keep index 0 and the last checkpoint at hdr.ntok).
    const uint32_t keep_cap = (uint32_t)std::max(1, max_ckpts);
    auto should_keep = [&](uint32_t idx) -> bool {
        if (hdr.n_ckpts <= keep_cap) return true;
        if (keep_cap == 1) return idx + 1 == hdr.n_ckpts;
        if (idx == 0) return true;
        return idx >= hdr.n_ckpts - (keep_cap - 1);
    };

    std::vector<NcxCkpt> cks_new;
    cks_new.reserve(std::min(hdr.n_ckpts, keep_cap));
    uint32_t prev_ck_ntok = 0;
    for (uint32_t ci = 0; ci < hdr.n_ckpts; ++ci) {
        uint32_t ck_meta[2] = {0, 0};
        if (!ncx_read_all(fp, ck_meta, sizeof(ck_meta), done, file_size, last_rep)) {
            abort_dirty("io", "read_ckpt_meta_failed");
            return;
        }
        const uint32_t ck_ntok = ck_meta[0];
        const bool ck_hp = (ck_meta[1] & 1u) != 0;
        if (ck_ntok == 0 || ck_ntok > hdr.ntok || ck_ntok <= prev_ck_ntok) {
            abort_dirty("invalid", "corrupt_ckpt_order");
            return;
        }
        prev_ck_ntok = ck_ntok;
        if (!should_keep(ci)) {
            const uint64_t skip = ckpt_blob_bytes + (ck_hp ? (uint64_t)H * 2 : 0ull);
            if (ncx_fseek64(fp, (int64_t)skip, SEEK_CUR) != 0) {
                abort_dirty("io", "seek_ckpt_failed");
                return;
            }
            done += skip;
            continue;
        }

        NcxCkpt c;
        c.toks.assign(live_new.begin(), live_new.begin() + ck_ntok);
        c.blob.resize((size_t)ckpt_blob_bytes);
        if (!ncx_read_all(fp, c.blob.data(), (size_t)ckpt_blob_bytes, done, file_size, last_rep)) {
            abort_dirty("io", "read_ckpt_blob_failed");
            return;
        }
        if (ck_hp) {
            if (restore_mtp) {
                c.hprev.resize((size_t)H);
                if (!ncx_read_all(fp, c.hprev.data(), (size_t)H * 2, done, file_size, last_rep)) {
                    abort_dirty("io", "read_ckpt_hprev_failed");
                    return;
                }
                c.mtp_ok = true;
            } else {
                if (ncx_fseek64(fp, (int64_t)((uint64_t)H * 2), SEEK_CUR) != 0) {
                    abort_dirty("io", "seek_ckpt_hprev_failed");
                    return;
                }
                done += (uint64_t)H * 2;
                c.mtp_ok = false;
            }
        } else {
            c.mtp_ok = false;
        }
        c.used = ++clock;
        cks_new.push_back(std::move(c));
    }

    const int64_t end_pos = ncx_ftell64(fp);
    close_only();
    if (cks_new.empty() || cks_new.back().toks.size() != (size_t)hdr.ntok ||
        end_pos != (int64_t)file_size) {
        abort_dirty("invalid", "ckpt_tail_mismatch");
        return;
    }

    if (!ncx_ckpt_restore_safe(e, cks_new.back(), restore_mtp, io_err)) {
        abort_dirty("io", io_err);
        return;
    }

    e.pos = (int)hdr.ntok;
    e.mtp.mpos = restore_mtp ? (int)hdr.mpos : 0;
    live = std::move(live_new);
    cks = std::move(cks_new);
    cur_img = false;

    double ms = (now_s() - t0) * 1000.0;
    if (!std::isfinite(ms) || ms < 0.0) ms = 0.0;
    std::printf("RESTORED %u %llu %.2f\n", hdr.ntok, (unsigned long long)file_size, ms);
    std::fflush(stdout);
}
