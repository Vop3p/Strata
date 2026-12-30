// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         STOP | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups>
//
// Prefix reuse. The attention KV (DSA k/v/indexer keys) is positional and append-only, so a prefix of length L is reused by
// setting pos = L. The recurrent GDP state (conv tails + SSM, ~28 MiB for all 32 layers) cannot be rolled back, so the engine keeps
// checkpoints of it (host RAM) at: every 4096 prompt tokens, the end of each prompt, and the end of each generation. A request
// resumes from the checkpoint with the longest token prefix common to the new prompt (it must leave >= 1 token to forward, to get
// logits). Every checkpoint is also validated against the tokens that currently occupy the live KV, because a later request that
// diverged overwrote the KV beyond its common prefix.

#include <cerrno>

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

// Host embeddings survive prompt divergence even when no KV checkpoint matches.
struct NcxImgCache {
    struct Entry {
        uint64_t hash, bytes;
        int gh = 0, gw = 0;
        std::vector<uint16_t> emb{};
        uint64_t used = 0;
    };
    std::vector<Entry> entries;
    size_t budget = 256 * 1048576ull, held = 0;
    uint64_t clock = 0;

    NcxImgCache() {
        if (const char* s = std::getenv("NCX_IMG_CACHE_MIB")) {
            char* end = nullptr;
            errno = 0;
            const long mib = std::strtol(s, &end, 10);
            const bool valid = errno == 0 && end != s && *end == '\0' && mib > 0 && (uint64_t)mib <= SIZE_MAX / 1048576ull;
            budget = valid ? (size_t)mib * 1048576ull : 0;
        }
    }

    const Entry* find(uint64_t hash, uint64_t bytes) {
        for (auto& entry : entries) {
            if (entry.hash == hash && entry.bytes == bytes) {
                entry.used = ++clock;
                return &entry;
            }
        }
        return nullptr;
    }

    void insert(Entry&& entry) {
        entry.emb.shrink_to_fit();
        const size_t cost = entry.emb.capacity() * sizeof(uint16_t);
        if (!cost || cost > budget) return;
        while (!entries.empty() && held > budget - cost) {
            auto oldest = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry& a, const Entry& b) { return a.used < b.used; });
            held -= oldest->emb.capacity() * sizeof(uint16_t);
            entries.erase(oldest);
        }
        entry.used = ++clock;
        entries.push_back(std::move(entry));
        held += cost;
    }
};

static bool ncx_hash_file(const std::string& path, uint64_t& hash_out, uint64_t& bytes_out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint64_t h = 14695981039346656037ull;
    uint64_t tot = 0;
    uint8_t buf[65536];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        tot += n;
        for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    }
    const bool ok = !std::ferror(fp);
    std::fclose(fp);
    if (!ok) return false;
    hash_out = h;
    bytes_out = tot;
    return true;
}

static bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

static bool ncx_imgs_match_live(const std::vector<NcxImgSig>& c_imgs, const std::vector<NcxImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes || c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

// --vision-mode borrow: one picture through the encoder in expert slots lent by the last stage (the whole model on one card: that card)
static bool ncx_vision_encode_borrowed(Engine& e, NcxVision& vis, const float* chw, int h, int w, std::vector<uint16_t>& out, int& gh, int& gw, std::string& err) {
    Engine& host = e.nxt ? *e.nxt : e;
    e.split_drain();
    bool ok = false;
    auto job = [&] {
        const double t0 = now_s();
        const size_t need = vis.borrow_need(h, w);
        uint8_t* base = host.lend_begin(need);
        if (!base) { err = "no expert slots to lend to the picture encoder (" + std::to_string(need >> 20) + " MiB)"; return; }
        const double t1 = now_s();
        double load_ms = 0;
        ok = vis.encode_in(host.dev, base, need, chw, h, w, out, gh, gw, err, &load_ms);
        const double t2 = now_s();
        const size_t lent = host.lend_ev.size();
        host.lend_end();
        std::fprintf(stderr, "[ncx] vision borrow: %dx%d on GPU %d, %zu MiB lent (%zu experts out) in %.0f ms, weights up %.0f ms, encode %.0f ms, total %.0f ms\n",
                     w, h, host.dev, need >> 20, lent, 1e3 * (t1 - t0), load_ms, vis.last_ms[3], 1e3 * (now_s() - t0));
        (void)t2;
    };
    if (e.nxt) e.nxt_w->run(job); else job();
    return ok;
}

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static size_t ncx_ckpt_stage_bytes(const Engine& e) {
    return ncx_ckpt_layer_bytes() * (size_t)std::count_if(e.L.begin(), e.L.end(), [](const Layer& l) { return l.mixer == 1; });
}

static void ncx_ckpt_save_stage(Engine& e, uint8_t* b) {
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        b += ncx_ckpt_layer_bytes();
    }
    CK(cudaStreamSynchronize(e.st));
}

// the drafter's part of a checkpoint, if the drafter is at the checkpoint's position
static void ncx_ckpt_save_mtp(Engine& e, NcxCkpt& c, bool mtp_has_prev = true) {
    c.mtp_ok = mtp_has_prev && e.mtp.loaded && e.mtp.mpos == (int)c.toks.size() - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_save(Engine& e, NcxCkpt& c, bool mtp_has_prev = true) {
    const size_t front = ncx_ckpt_stage_bytes(e);
    c.blob.resize(front + (e.nxt ? ncx_ckpt_stage_bytes(*e.nxt) : 0));
    ncx_ckpt_save_stage(e, c.blob.data());
    if (e.nxt) {  // runs after the chunk the next stage is reading, so both halves are the state after the same token
        Engine* n = e.nxt;
        uint8_t* b = c.blob.data() + front;  // stays valid when c moves
        e.nxt_job = e.nxt_w->submit([n, b] { ncx_ckpt_save_stage(*n, b); });
        if (!e.pipe_next) e.split_drain();  // in a pipelined prefill the next hand-off waits for it, long before this checkpoint can be read or dropped
    }
    ncx_ckpt_save_mtp(e, c, mtp_has_prev);
}

static void ncx_ckpt_restore_stage(Engine& e, const NcxCkpt& c, size_t& off) {
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    ncx_ckpt_restore_stage(e, c, off);
    if (e.nxt) e.nxt_w->run([&] { ncx_ckpt_restore_stage(*e.nxt, c, off); });
    if (e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
        e.mtp.mpos_lo = std::min(e.mtp.mpos, std::max(e.mtp.mpos_lo, e.mtp.ring_max_written - e.mtp.W_mtp));
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Opt-in host-RAM conversation parking (--conversation-cache-mib): snapshots all live GDP recurrent checkpoints
// (NcxCkpt) and the 8 DSA attention KV layers [0, saved_len) + Fast Partial-MTP INT8 ring so switching chats
// restores any matching checkpoint prefix over PCIe instead of re-prefilling from token 0.
struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int prompt_len = 0;  // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

static size_t ncx_dsa_kv_layer_bytes(const Engine& e, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    return (size_t)len * (2 * kv_rb + (size_t)IDX_HD * 2);
}

static size_t ncx_dsa_layers(const Engine& e) {
    return (size_t)std::count_if(e.L.begin(), e.L.end(), [](const Layer& l) { return l.mixer == 2; });
}

// the attention K/V of one stage's DSA layers, rows [0, len): every layer is kc, vc, ikc of saved_len rows
static void ncx_park_save_dsa_stage(Engine& e, uint8_t* b, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)len * kv_rb, ikc_b = (size_t)len * IDX_HD * 2;
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        CK(cudaMemcpyAsync(b, l.dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b, l.dsa.vc, kc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + 2 * kc_b, l.dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        b += 2 * kc_b + ikc_b;
    }
    CK(cudaStreamSynchronize(e.st));
    if (std::getenv("NCX_KV_SUM")) {  // debug: FNV-1a of every 4096 rows of each saved region, to compare two builds
        const uint8_t* q = b - ncx_dsa_layers(e) * (2 * kc_b + ikc_b);
        int li = 0;
        for (const auto& l : e.L) {
            if (l.mixer != 2) continue;
            const size_t rb[3] = {kv_rb, kv_rb, (size_t)IDX_HD * 2};
            const char* nm[3] = {"kc", "vc", "ikc"};
            for (int r = 0; r < 3; ++r) {
                std::fprintf(stderr, "[kvsum] len %d layer %d %s:", len, li, nm[r]);
                for (int row = 0; row < len; row += 4096) {
                    const size_t n = (size_t)std::min(4096, len - row) * rb[r];
                    uint32_t h = 2166136261u;
                    for (size_t i = 0; i < n; ++i) h = (h ^ q[(size_t)row * rb[r] + i]) * 16777619u;
                    std::fprintf(stderr, " %08x", h);
                }
                std::fprintf(stderr, "\n");
                q += (size_t)len * rb[r];
            }
            ++li;
        }
    }
}

static size_t ncx_park_restore_dsa_stage(Engine& e, const uint8_t* b, int saved_len, int pc) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t saved_kc_b = (size_t)saved_len * kv_rb, saved_ikc_b = (size_t)saved_len * IDX_HD * 2;
    const size_t copy_kc_b = (size_t)pc * kv_rb, copy_ikc_b = (size_t)pc * IDX_HD * 2;
    size_t h2d = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        CK(cudaMemcpyAsync(l.dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.vc, b + saved_kc_b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.ikc, b + 2 * saved_kc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        h2d += 2 * copy_kc_b + copy_ikc_b;
        b += 2 * saved_kc_b + saved_ikc_b;
    }
    CK(cudaStreamSynchronize(e.st));
    return h2d;
}

static size_t ncx_mtp_ring_bytes(const Engine& e) {
    if (!e.mtp.loaded || !e.mtp.kc_i8 || e.mtp.W_mtp <= 0) return 0;
    return (size_t)e.mtp.W_mtp * ((size_t)ATT_HD * 2 + 8);
}

static size_t ncx_park_need_bytes(const Engine& e, int len, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                                  const std::vector<NcxCkpt>& cks) {
    size_t bytes = ncx_dsa_layers(e) * ncx_dsa_kv_layer_bytes(e, len) + (size_t)len * sizeof(int);
    if (e.nxt) bytes += ncx_dsa_layers(*e.nxt) * ncx_dsa_kv_layer_bytes(*e.nxt, len);  // layer split: the next stage's attention layers
    bool has_end = false;
    bool need_mtp = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        if (c.toks.size() == (size_t)len) has_end = true;
        if (c.mtp_ok) need_mtp = true;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        bytes += ncx_ckpt_layer_bytes() * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static void ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          const std::vector<NcxCkpt>& cks) {
    const int len = e.pos;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.imgs = live_imgs;
    p.ckpts.clear();
    bool has_end = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        p.ckpts.push_back(c);
        if (c.toks.size() == (size_t)len) has_end = true;
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c);
        p.ckpts.push_back(std::move(end_c));
    }
    e.split_drain();  // layer split: the next stage has finished the last chunk / the end checkpoint
    const size_t front_b = ncx_dsa_layers(e) * ncx_dsa_kv_layer_bytes(e, len);
    p.dsa_kv.resize(front_b + (e.nxt ? ncx_dsa_layers(*e.nxt) * ncx_dsa_kv_layer_bytes(*e.nxt, len) : 0));
    ncx_park_save_dsa_stage(e, p.dsa_kv.data(), len);
    if (e.nxt) e.nxt_w->run([&] { ncx_park_save_dsa_stage(*e.nxt, p.dsa_kv.data() + front_b, len); });
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
    bool any_mtp = false;
    if (mtp_valid) {
        for (const auto& c : p.ckpts) if (c.mtp_ok) { any_mtp = true; break; }
    } else {
        for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
    }
    if (mtp_valid && any_mtp) {
        p.mtp_mpos = e.mtp.mpos;
        p.mtp_mpos_lo = e.mtp.mpos_lo;
        p.mtp_ring_max = e.mtp.ring_max_written;
        p.mtp_w = e.mtp.W_mtp;
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        p.mtp_ring.resize(2 * kb + 2 * sb);
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
}

static bool ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck, size_t& h2d_bytes_out) {
    const int pc = (int)ck.toks.size();
    e.reset();
    e.mtp.reset_ring(0);
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc)) {
            std::fprintf(stderr, "[ncx] elastic KV: out of memory restoring %d tokens\n", pc);
            return false;
        }
    }
    e.kv_ensure(pc);
    size_t h2d_bytes = ncx_park_restore_dsa_stage(e, p.dsa_kv.data(), p.saved_len, pc);
    if (e.nxt) {  // layer split: the next stage's attention layers follow the front stage's in the snapshot
        const size_t front_b = ncx_dsa_layers(e) * ncx_dsa_kv_layer_bytes(e, p.saved_len);
        e.nxt_w->run([&] { if (e.nxt->kv_elastic && !e.nxt->ensure_kv_for(pc)) { std::fprintf(stderr, "[ncx] elastic KV: out of memory restoring %d tokens on the next stage\n", pc); std::exit(5); } e.nxt->kv_ensure(pc); h2d_bytes += ncx_park_restore_dsa_stage(*e.nxt, p.dsa_kv.data() + front_b, p.saved_len, pc); });
    }
    if (e.mtp.loaded && ck.mtp_ok && p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty()) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos_lo = p.mtp_mpos_lo;
        e.mtp.ring_max_written = p.mtp_ring_max;
        h2d_bytes += p.mtp_ring.size();
    }
    ncx_ckpt_restore(e, ck);
    h2d_bytes += ck.blob.size() + (ck.mtp_ok ? ck.hprev.size() * 2 : 0);
    h2d_bytes_out = h2d_bytes;
    return true;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    ncx::TargetDist dist;
    ncx::build_target_dist_full(lg.data(), lg.size(), temp, top_p, min_p, top_k, dist);
    return ncx::sample_target_dist(dist, rng);
}

static int ncx_sample_cands(ncx::LogitCand* cands, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    ncx::TargetDist dist;
    ncx::build_target_dist_cands(cands, cnt, temp, top_p, min_p, top_k, dist);
    return ncx::sample_target_dist(dist, rng);
}

// GPU-side logit filter (#10659): runs atomics strictly in device VRAM (portable across CUDA & HIP/WDDM) and
// transfers only the surviving candidates instead of 1 MiB + 262k host partial_sort. Falls back losslessly to host on overflow.
static void ncx_build_target_dist_gpu_ptr(Engine& e, const float* d_row_logits, std::vector<float>& row,
                                          float temp, float top_p, float min_p, int top_k, ncx::TargetDist& dist) {
    static const bool gpu_sample_on = !std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0;
    static constexpr int MAX_CAND = 2048;
    static int32_t* h_cnt = nullptr;
    static int32_t* d_cnt = nullptr;
    static ncx::LogitCand* h_cands = nullptr;
    static ncx::LogitCand* d_cands = nullptr;
    static uint32_t* d_hist = nullptr;
    static float* d_cut = nullptr;
    static bool init_ok = false, init_done = false;
    if (gpu_sample_on && !init_done) {
        init_done = true;
        if (cudaMallocHost((void**)&h_cnt, 64) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hist, 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cut, sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (gpu_sample_on && init_ok) {
        nc_argmax_f32(d_row_logits, VOCAB, e.d_amax_id, e.d_amax_val, e.st);
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        CK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), e.st));
        ncx::launch_filter_logits(d_row_logits, VOCAB, e.d_amax_val, offset, d_cnt, d_cands, MAX_CAND, e.st,
                                  top_k, d_hist, d_cut);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        const int cnt = (int)*h_cnt;
        if (cnt > 0 && cnt <= MAX_CAND) {
            CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)cnt * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            ncx::build_target_dist_cands(h_cands, cnt, temp, top_p, min_p, top_k, dist);
            return;
        }
    }
    CK(cudaMemcpy(row.data(), d_row_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    ncx::build_target_dist_full(row.data(), row.size(), temp, top_p, min_p, top_k, dist);
}

static int ncx_sample_gpu_ptr(Engine& e, const float* d_row_logits, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    ncx::TargetDist dist;
    ncx_build_target_dist_gpu_ptr(e, d_row_logits, row, temp, top_p, min_p, top_k, dist);
    return ncx::sample_target_dist(dist, rng);
}

static int ncx_sample_gpu(Engine& e, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return ncx_sample_gpu_ptr(e, e.d_logits, row, temp, top_p, min_p, top_k, rng);
}

// P20: Single-sync multi-row batched GPU logit filter for sampled speculative verify windows (R <= 8).
// Copies cnt[0..R-1] + first FAST_CAND=256 candidates per row (~16 KiB total) before ONE cudaStreamSynchronize.
// Any rare row with >256 surviving candidates falls back cleanly to exact ncx_sample_gpu_ptr (100% lossless bit-exact).
struct NcxBatchSampler {
    static constexpr int MAX_ROWS = 8;
    static constexpr int FAST_CAND = 256;
    float* d_max = nullptr;
    int32_t* d_cnt = nullptr;
    int32_t* h_cnt = nullptr;
    ncx::LogitCand* d_cands = nullptr;
    ncx::LogitCand* h_cands = nullptr;
    uint32_t* d_hists = nullptr;
    float* d_cuts = nullptr;
    bool init_done = false, init_ok = false;
    int prepared_rows = 0;

    bool ensure() {
        if (init_done) return init_ok;
        init_done = true;
        if (cudaMalloc((void**)&d_max, MAX_ROWS * sizeof(float)) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cnt, MAX_ROWS * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_ROWS * FAST_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_ROWS * FAST_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hists, (size_t)MAX_ROWS * 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cuts, MAX_ROWS * sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
        }
        return init_ok;
    }

    void prepare(Engine& e, int n_rows, float temp, float top_p, float min_p, int top_k) {
        static const bool batch_on = (!std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0) &&
                                     (!std::getenv("NCX_BATCH_SAMPLE") || std::atoi(std::getenv("NCX_BATCH_SAMPLE")) != 0);
        prepared_rows = 0;
        if (!batch_on || n_rows <= 1 || n_rows > MAX_ROWS || !ensure()) return;
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        ncx::launch_filter_logits_batch(e.d_logits, n_rows, VOCAB, offset, d_max, d_cnt, d_cands, FAST_CAND, e.st,
                                        top_k, d_hists, d_cuts);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, (size_t)n_rows * sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)n_rows * FAST_CAND * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        prepared_rows = n_rows;
    }

    void build_dist_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, ncx::TargetDist& dist) {
        if (r >= 0 && r < prepared_rows) {
            const int cnt = (int)h_cnt[r];
            h_cnt[r] = -1;  // consume once; never allow stale reuse across cycles
            if (cnt > 0 && cnt <= FAST_CAND) {
                ncx::build_target_dist_cands(h_cands + (size_t)r * FAST_CAND, cnt, temp, top_p, min_p, top_k, dist);
                return;
            }
        }
        ncx_build_target_dist_gpu_ptr(e, e.d_logits + (size_t)r * VOCAB, row, temp, top_p, min_p, top_k, dist);
    }

    int sample_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        ncx::TargetDist dist;
        build_dist_row(e, r, row, temp, top_p, min_p, top_k, dist);
        return ncx::sample_target_dist(dist, rng);
    }

    bool verify_lc_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p, int top_k,
                       int draft_tok, const ncx::DraftDist& q_r, std::mt19937_64& rng, int& out_tok) {
        ncx::TargetDist dist;
        build_dist_row(e, r, row, temp, top_p, min_p, top_k, dist);
        ncx::normalize_target_dist(dist);
        return ncx::lc_verify_step(dist, q_r, draft_tok, rng, out_tok);
    }
};

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024, bool use_look = true) {
    tmax = ncx::clamp_prefill_tmax(tmax, e.Tmax);
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
        std::atomic<uint64_t> stop_for{0};
    };
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
    }
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0,
                conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0);
    std::printf("READY %d stop hold\n", e.max_ctx);
    std::fflush(stdout);

    std::vector<NcxCkpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    std::vector<NcxImgSig> live_imgs;  // complete images represented in live KV
    NcxImgCache img_cache;
    int live_prompt_len = 0;  // prompt length of the live conversation's most recent turn (#10551)
    uint64_t clock = 0;
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    std::vector<std::unique_ptr<NcxParkedConv>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0;
    e.reset();
    std::vector<float> row(VOCAB);
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (ncx_lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size() || !ncx_imgs_match_live(cks[i].imgs, live_imgs))
                cks.erase(cks.begin() + (long)i);
            else ++i;
        }
    };
    auto imgs_at_pos = [&](size_t pos_lim, std::vector<NcxImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim; ++i) n10 += (live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    };
    auto park_live = [&](const NcxParkedConv* protect = nullptr) {
        if (!conv_on || e.pos < conv_min_tokens || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> cur_imgs;
        if (!imgs_at_pos((size_t)e.pos, cur_imgs)) return;
        const size_t len = (size_t)e.pos;
        for (auto& pp : parked) {
            if (pp->toks.size() == len && ncx_lcp(pp->toks, live, len) == len &&
                pp->imgs.size() == cur_imgs.size() && ncx_imgs_match_live(pp->imgs, cur_imgs)) {
                pp->used = ++park_clock;
                return;
            }
        }
        // Drop any superseded snapshot of the same conversation (strict prefix of full toks OR strict prefix of its prompt_len
        // when the prior turn ended with a thinking block that follow-up turns stripped, #10551; never evict `protect`).
        for (size_t i = 0; i < parked.size();) {
            const bool strict_full = parked[i]->toks.size() < len &&
                                     ncx_lcp(parked[i]->toks, live, parked[i]->toks.size()) == parked[i]->toks.size();
            const size_t plen = (parked[i]->prompt_len > 0) ? (size_t)parked[i]->prompt_len : 0;
            const bool strict_prompt = plen > 0 && plen < len && plen <= parked[i]->toks.size() &&
                                       ncx_lcp(parked[i]->toks, live, plen) == plen;
            if (parked[i].get() != protect && (strict_full || strict_prompt) &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = ncx_park_need_bytes(e, e.pos, live, cur_imgs, cks);
        if (need > conv_cache_bytes) return;
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        const double tp0 = now_s();
        std::unique_ptr<NcxParkedConv> p(new NcxParkedConv());
        ncx_park_save(e, *p, live, cur_imgs, cks);
        p->prompt_len = (live_prompt_len > 0 && (size_t)live_prompt_len <= len) ? live_prompt_len : (int)len;
        p->used = ++park_clock;
        const size_t pb = p->total_bytes();
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        std::fprintf(stderr, "[ncx] conv-cache: parked %d tokens (%zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                     (int)len, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                     parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    auto add_ckpt = [&](bool mtp_has_prev = true) {
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> c_imgs;
        if (!imgs_at_pos((size_t)e.pos, c_imgs)) return;
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        c.imgs = std::move(c_imgs);
        ncx_ckpt_save(e, c, mtp_has_prev);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
            if (q.cmds.empty()) break;
            line = q.cmds.front();
            q.cmds.pop_front();
        }
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        std::istringstream iss(line.substr(4));
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        int hold_n = -1, hold_id = -1;
        uint64_t seed = 0;
        bool has_seed = false;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        auto parse_hold = [](const std::string& val, int& out_n, int& out_id) -> bool {
            const size_t colon = val.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= val.size()) return false;
            auto parse_nn = [](const std::string& s, int& out) -> bool {
                if (s.empty()) return false;
                long long acc = 0;
                for (char c : s) {
                    if (c < '0' || c > '9') return false;
                    acc = acc * 10 + (c - '0');
                    if (acc > 2147483647LL) return false;
                }
                out = (int)acc;
                return true;
            };
            int hn = -1, hid = -1;
            if (!parse_nn(val.substr(0, colon), hn) || !parse_nn(val.substr(colon + 1), hid)) return false;
            if (hn <= 0 || hid < 0) return false;
            out_n = hn;
            out_id = hid;
            return true;
        };
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed" && !v.empty()) {
                char* endp = nullptr;
                const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                if (endp != v.c_str() && *endp == '\0') { seed = (uint64_t)uv; has_seed = true; }
            }
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;  // nc-fastmtp: predicted output (token ids): a draft source of the verify loop
            else if (k == "hold") parse_hold(v, hold_n, hold_id);
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        const uint64_t req_seed = has_seed ? seed : strata::nemochonk::nc_random_seed();
        std::mt19937_64 rng(req_seed);
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;

        // ---- choose the checkpoint to resume from (Issue #10386: supports image prefix reuse + PR #10417 conv-cache) ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        NcxParkedConv* best_parked = nullptr;
        const NcxCkpt* best_parked_ckpt = nullptr;
        const bool has_img = !image_paths.empty();
        e.img_active = false;
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            req_img_h.resize(image_paths.size(), 0);
            req_img_b.resize(image_paths.size(), 0);
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (!ncx_hash_file(image_paths[k], req_img_h[k], req_img_b[k])) {
                    req_img_h[k] = 0;
                    req_img_b[k] = 0;
                }
            }
        }
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    for (auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size()) continue;
                        if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                        if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                        if (!best_parked_ckpt || pc > best_parked_ckpt->toks.size()) {
                            best_parked = pp.get();
                            best_parked_ckpt = &c;
                        }
                    }
                }
            }
        }
        const bool use_parked = best_parked && best_parked_ckpt && (!best || best_parked_ckpt->toks.size() > best->toks.size());
        const NcxCkpt* chosen = use_parked ? best_parked_ckpt : best;
        const size_t chosen_pc = chosen ? chosen->toks.size() : 0;
        std::vector<NcxImgSig> new_live_imgs;
        bool has_new_img_tokens = false;
        if (has_img) {
            // Only encode images that are NOT already inside the matched prefix checkpoint!
            const size_t img_skip = chosen ? chosen->imgs.size() : 0;
            if (chosen) new_live_imgs = chosen->imgs;
            std::vector<uint16_t> all;
            size_t total_new = 0;
            size_t img_cache_hits = 0, img_encoded = 0;
            const double img_start = now_s();
            bool bad = false;
            for (size_t k = img_skip; k < image_paths.size(); ++k) {
                if (stop_req()) break;
                const bool keyed = req_img_h[k] != 0 || req_img_b[k] != 0;
                const auto* cached = keyed ? img_cache.find(req_img_h[k], req_img_b[k]) : nullptr;
                NcxImgCache::Entry fresh{req_img_h[k], req_img_b[k]};
                try {
                    if (cached) {
                        ++img_cache_hits;
                    } else {
                        const double start = now_s();
                        std::vector<float> chw;
                        int ih = 0, iw = 0;
                        std::string verr;
                        bool ok = ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw);
                        if (stop_req()) break;
                        if (ok) ok = vis->borrowed() ? ncx_vision_encode_borrowed(e, *vis, chw.data(), ih, iw, fresh.emb, fresh.gh, fresh.gw, verr)
                                                 : vis->encode(chw.data(), ih, iw, fresh.emb, fresh.gh, fresh.gw, verr);
                        if (stop_req()) break;
                        if (!ok) {
                            std::printf("ERR image_failed %s\n", verr.c_str());
                            bad = true;
                            break;
                        }
                        ++img_encoded;
                        std::fprintf(stderr, "[ncx] vision: encoded image %zu/%zu (%dx%d -> %d tokens) on %s in %.1f ms\n",
                                     k + 1, image_paths.size(), iw, ih, fresh.gh * fresh.gw, vis->borrowed() ? "GPU (lent slots)" : vis->on_gpu() ? "GPU" : "CPU", (now_s() - start) * 1000.0);
                    }
                    const auto& img = cached ? *cached : fresh;
                    const int nt = img.gh * img.gw;
                    total_new += (size_t)nt;
                    all.insert(all.end(), img.emb.begin(), img.emb.end());
                    new_live_imgs.push_back(NcxImgSig{img.hash, img.bytes, nt});
                    if (keyed && !cached) img_cache.insert(std::move(fresh));
                } catch (const std::bad_alloc&) {
                    std::printf("ERR image_failed out_of_memory\n");
                    bad = true;
                    break;
                } catch (const std::exception& ex) {
                    std::printf("ERR image_failed %s\n", ex.what());
                    bad = true;
                    break;
                }
            }
            if (bad) { std::fflush(stdout); continue; }
            if (stop_req()) {
                std::printf("DONE 0 %d 0.00 0.00 stopped 0 0 0 0 0\n", (int)ids.size());
                std::fflush(stdout);
                continue;
            }
            if (img_encoded || img_cache_hits)
                std::fprintf(stderr, "[ncx] vision: %zu new image(s) (%zu encoded on %s, %zu img-cache hit, %zu prefix-skip) in %.1f ms\n",
                             image_paths.size() - img_skip, img_encoded, vis->on_gpu() ? "GPU" : "CPU", img_cache_hits, img_skip, (now_s() - img_start) * 1000.0);
            size_t n10_tail = 0;
            for (size_t i = chosen_pc; i < ids.size(); ++i) n10_tail += (ids[i] == 10);
            if (n10_tail != total_new) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10_tail, total_new);
                std::fflush(stdout);
                continue;
            }
            e.img_emb.swap(all);
            e.img_count = total_new;
            e.img_next = 0;
            has_new_img_tokens = (total_new > 0);
            e.img_active = has_new_img_tokens;
        }
        const double t0 = now_s();
        if (e.prof) { e.pflush(); e.pacc.clear(); e.ppair.clear(); e.ppn.clear(); e.ht_sync = e.ht_host = 0; e.ht_n = 0; e.pf_sync = e.pf_host = e.pf_logic = 0; e.pf_n = 0; if (e.nxt) e.nxt_w->run([&] { e.nxt->pflush(); e.nxt->pacc.clear(); e.nxt->ppair.clear(); e.nxt->ppn.clear(); e.nxt->ht_sync = e.nxt->ht_host = 0; e.nxt->ht_n = 0; e.nxt->pf_sync = e.nxt->pf_host = e.nxt->pf_logic = 0; e.nxt->pf_n = 0; }); }  // E1456: the table of a prompt read starts here (decode marks and idle time before it are dropped)
        bool mtp_live = e.mtp.loaded && g_serve_spec && !has_new_img_tokens;  // the MTP cells are kept in step through this request
        bool have_prev = false;
        if (use_parked) {
            best_parked->used = ++park_clock;
            park_live(best_parked);
            const double tr0 = now_s();
            size_t h2d_bytes = 0;
            if (!ncx_park_restore(e, *best_parked, *best_parked_ckpt, h2d_bytes)) {
                e.reset();
                e.mtp.reset_ring(0);
                live.clear();
                live_imgs.clear();
                live_prompt_len = 0;
                cks.clear();
                std::printf("ERR context_memory\n");
                std::fflush(stdout);
                continue;
            }
            reused = (int)best_parked_ckpt->toks.size();
            if (best_parked_ckpt->mtp_ok) {
                have_prev = true;
            } else if (mtp_live) {
                // Re-seed the rolling MTP ring at `reused` so text turns resuming from a post-photo checkpoint recover DMTP-5 (#12045).
                e.mtp.reset_ring(reused);
                have_prev = false;
            }
            live = best_parked_ckpt->toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    ncx_imgs_match_live(c.imgs, live_imgs)) {
                    NcxCkpt copy = c;
                    copy.used = ++clock;
                    cks.push_back(std::move(copy));
                }
            }
            while ((int)cks.size() > max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].toks.size() < cks[v].toks.size()) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            std::fprintf(stderr, "[ncx] conv-cache: restored %d tokens (%.1f MiB H2D) in %.1f ms\n",
                         reused, h2d_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
            std::printf("RESUME %d\n", reused);
        } else if (best) {
            if (conv_on && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live();
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            if (best->mtp_ok) {
                have_prev = true;
            } else if (mtp_live) {
                // Re-seed the rolling MTP ring at `reused` so text turns resuming from a post-photo checkpoint recover DMTP-5 (#12045).
                e.mtp.reset_ring(reused);
                have_prev = false;
            }
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);  // KV beyond the resume point is about to be overwritten
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live();
            e.reset();
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs = new_live_imgs;
            live_prompt_len = 0;
            cks.clear();
        }
        live.insert(live.end(), ids.begin() + reused, ids.end());
        if (mtp_live) e.mtp_begin_request(ids.data(), (int)ids.size());
        // ---- prefill ----
        const int n = (int)ids.size();
        // P08: check elastic KV capacity upfront and return ERR context_memory instead of exiting the engine process.
        if (e.kv_elastic && !e.ensure_kv_for(n)) {
            e.reset();
            e.mtp.reset_ring(0);
            live.clear();
            live_imgs.clear();
            live_prompt_len = 0;
            cks.clear();
            std::printf("ERR context_memory\n");
            std::fflush(stdout);
            continue;
        }
        if (e.kv_elastic && std::getenv("NCX_EKV_V2") && std::atoi(std::getenv("NCX_EKV_V2"))) {
            // NCX_EKV_V2: the second card learns the prompt length here too (bit 2: one pool shrink for the request instead of one per chunk),
            // then both cards take back the experts an earlier, longer conversation pushed out of slots that stay mapped (bit 0).
            const int v2 = std::atoi(std::getenv("NCX_EKV_V2"));
            if (e.nxt && (v2 & 4)) e.nxt_w->run([&] { if (e.nxt->kv_elastic) (void)e.nxt->ensure_kv_for(n); });
            if (v2 & 1) { e.kv_refill(); if (e.nxt) e.nxt_w->run([&] { e.nxt->kv_refill(); }); }
        }
        live_prompt_len = n;
        int o = reused;
        bool stopped = false;
        double last_pp = t0;
        // If the prompt ends with trailing [THINK] (34) / [/THINK] (35) tokens (e.g. reasoning_effort=none),
        // split right before them so we save a checkpoint at [/INST]: multi-turn follow-ups omit the empty
        // thinking block on historical turns and would otherwise miss the end-of-prompt checkpoint by 1-2 tokens.
        int pre_tail = -1;
        if (prefix_cache && !has_new_img_tokens && n >= 18) {
            int pt = n;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 35) --pt;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 34) --pt;
            if (pt < n && pt > reused && pt >= 16) pre_tail = pt;
        }
        const int pp_main_end = (pre_tail > 0 ? pre_tail : n);
#if defined(STRATA_USE_HIP)
        static const bool serve_super_env = std::getenv("NCX_SERVE_SUPER") && std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#else
        static const bool serve_super_env = !std::getenv("NCX_SERVE_SUPER") || std::atoi(std::getenv("NCX_SERVE_SUPER")) != 0;
#endif
        const bool allow_super_serve = serve_super_env && (pp_main_end - o) > tmax;
        // P07/P15: pass allow_super=true ONLY when server super-batching can actually run (never waste ~1.96 GiB of hot experts on unused buffers).
        int ppc = e.pp_begin(pp_main_end - o, tmax, allow_super_serve);
        {  // NCX_PP_SHORT=N with NCX_PP_LONG_MIN=M (default 24576): a prompt with fewer than M new tokens is read in chunks of at most N rows.
           // A two-stage layer split pays one chunk of pipeline fill and drain, so short prompts want smaller chunks than the engine's Tmax.
            static const int pp_short = std::getenv("NCX_PP_SHORT") ? std::atoi(std::getenv("NCX_PP_SHORT")) : 0;
            static const int pp_long_min = std::getenv("NCX_PP_LONG_MIN") ? std::atoi(std::getenv("NCX_PP_LONG_MIN")) : 24576;
            static bool said = false;
            if (pp_short > 0 && !said) { said = true; std::fprintf(stderr, "[ncx] NCX_PP_SHORT=%d: prompts under %d new tokens read in chunks of at most %d rows (engine Tmax %d)\n", pp_short, pp_long_min, pp_short, e.Tmax); }
            if (pp_short > 0 && !e.pp_on && pp_main_end - o < pp_long_min) ppc = std::min(ppc, pp_short);
            // NCX_PP_AUTO=1 (E1468, layer split only, off by default): the chunk follows the number of new tokens. A two-stage pipeline costs
            // (chunks + 1) x (fixed + per-token x chunk); measured on 2x RX 6900 XT (E1466): ~1K new tokens read fastest in 512-row chunks,
            // 2K..8K in 1024, 16K and more in the engine's Tmax.
            static const bool pp_auto = [] { const bool v = std::getenv("NCX_PP_AUTO") && std::atoi(std::getenv("NCX_PP_AUTO")) != 0;
                                             if (v) std::fprintf(stderr, "[ncx] NCX_PP_AUTO=1: layer-split prompt chunks follow the new tokens (under 1536: 512 rows, under 12288: 1024 rows)\n"); return v; }();
            if (pp_auto && e.nxt && !e.pp_on) { const int nn = pp_main_end - o; if (nn < 1536) ppc = std::min(ppc, 512); else if (nn < 12288) ppc = std::min(ppc, 1024); }
        }
        auto publish_super_ckpt = [&](int pos_len, std::vector<uint8_t>&& blob, bool ck_mtp_ok, std::vector<uint16_t>&& ck_hprev) {
            if (!prefix_cache || pos_len < 16 || live.size() < (size_t)pos_len) return;
            std::vector<NcxImgSig> c_imgs;
            if (!imgs_at_pos((size_t)pos_len, c_imgs)) return;
            for (auto& c : cks) {
                if (c.toks.size() == (size_t)pos_len && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                    c.used = ++clock;
                    return;
                }
            }
            if ((int)cks.size() >= max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            NcxCkpt c;
            c.toks.assign(live.begin(), live.begin() + pos_len);
            c.imgs = std::move(c_imgs);
            c.blob = std::move(blob);
            c.mtp_ok = ck_mtp_ok;
            c.hprev = std::move(ck_hprev);
            c.used = ++clock;
            cks.push_back(std::move(c));
        };
        while (o < n) {
            // P15: Redesigned server super-batches (>= 2 chunks in a round): exact same cuts (4096 borders + pre_tail),
            // per-border GDP checkpoint capture inside layer loop, drafter catch-up from d_lm_streams, and mid-round STOP rollback!
            if (allow_super_serve && e.pp_on && e.pp_lm_on && o < pp_main_end && e.pp_super_T > e.pp_T) {
                std::vector<Engine::SuperChunk> rchunks;
                int cur = o;
                int round_tot = 0;
                while (cur < pp_main_end) {
                    const int Tc = ncx::next_serve_prefill_chunk(cur, n, pre_tail, ppc, tmax, e.pp_on, e.Tcap, e.Tmax);
                    if (Tc <= 0 || round_tot + Tc > e.pp_super_T || cur + Tc > pp_main_end) break;
                    const int end_pos = cur + Tc;
                    const bool want_ck = prefix_cache && (end_pos < n) && (end_pos % 4096 == 0 || end_pos == pre_tail);
                    rchunks.push_back(Engine::SuperChunk{round_tot, Tc, want_ck});
                    round_tot += Tc;
                    cur += Tc;
                }
                if (rchunks.size() >= 2) {
                    // Cap saved checkpoints in one round to max_ckpts newest borders (saves host RAM & D2H copies)
                    int n_ck_tot = 0;
                    for (const auto& ch : rchunks) if (ch.save_ckpt) ++n_ck_tot;
                    if (n_ck_tot > max_ckpts) {
                        int drop = n_ck_tot - max_ckpts;
                        for (auto& ch : rchunks) {
                            if (ch.save_ckpt && drop > 0) { ch.save_ckpt = false; --drop; }
                        }
                    }
                    // Ensure a rollback snapshot exists at round start `o` in case STOP arrives mid-round!
                    const NcxCkpt* existing_start = nullptr;
                    NcxCkpt round_start_snap;
                    if (o > 0) {
                        for (const auto& c : cks) {
                            if (c.toks.size() == (size_t)o && ncx_lcp(c.toks, live, (size_t)o) == (size_t)o) {
                                existing_start = &c;
                                break;
                            }
                        }
                        if (!existing_start) {
                            round_start_snap.toks.assign(live.begin(), live.begin() + o);
                            ncx_ckpt_save(e, round_start_snap);
                        }
                    }
                    std::vector<std::vector<uint8_t>> ckpt_blobs;
                    auto layer_cb = [&](int done_ly, int tot_ly) -> bool {
                        if (stop_req()) return false;
                        const double nw = now_s();
                        if (nw - last_pp > 0.25) {
                            const int est_o = o + (int)((int64_t)round_tot * done_ly / std::max(1, tot_ly));
                            std::printf("PP %d %d %.2f %.2f\n", est_o, n, (nw - t0) * 1000.0, (est_o - reused) / std::max(1e-9, nw - t0));
                            std::fflush(stdout);
                            last_pp = nw;
                        }
                        return true;
                    };
                    const size_t saved_img_next = e.img_next;
                    const bool ok = e.prefill_super_chunks(ids.data() + o, rchunks, /*want_last_logits=*/false, &ckpt_blobs, layer_cb);
                    if (!ok) {
                        // Mid-round STOP: drop unpublished checkpoints and restore clean recurrent state at round start `o`.
                        e.img_next = saved_img_next;
                        if (o > 0) {
                            ncx_ckpt_restore(e, existing_start ? *existing_start : round_start_snap);
                        } else {
                            e.reset();
                            e.mtp.reset_ring(0);
                        }
                        stopped = true;
                        break;
                    }
                    // Round succeeded: feed drafter from d_lm_streams, capture hprev for saved borders, and compute final logits if at end.
                    struct PendCk { int pos_len; size_t blob_idx; bool mtp_ok; std::vector<uint16_t> hprev; };
                    std::vector<PendCk> pend_cks;
                    size_t bi = 0;
                    const int first_cell = mtp_live ? std::max(0, (n - 1) - e.mtp.W_mtp) : n;
                    for (size_t ci = 0; ci < rchunks.size(); ++ci) {
                        const auto& ch = rchunks[ci];
                        const int co = o + ch.off;
                        const int Tc = ch.len;
                        const int end_pos = co + Tc;
                        bool computed_final_h = false;
                        if (mtp_live) {
                            if (end_pos - 1 >= first_cell - 1 || end_pos == n) {
                                nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)ch.off * R * H, e.readout, e.final_norm, e.d_final_h,
                                                     Tc, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                                computed_final_h = true;
                                mtp_prefill_chunk(e, ids.data(), co, Tc, n, have_prev, e.d_final_h);
                            } else {
                                const int c_end = end_pos - 1;
                                if (c_end > e.mtp.mpos) {
                                    e.mtp.mpos = c_end;
                                    e.mtp.mpos_lo = std::max(e.mtp.mpos_lo, c_end);
                                }
                                if (ch.save_ckpt) {
                                    nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)(ch.off + Tc - 1) * R * H, e.readout, e.final_norm, e.d_final_h,
                                                         1, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                                    CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                                    have_prev = true;
                                }
                            }
                        }
                        if (ch.save_ckpt) {
                            PendCk pc;
                            pc.pos_len = end_pos;
                            pc.blob_idx = bi++;
                            pc.mtp_ok = mtp_live && e.mtp.loaded && e.mtp.mpos == end_pos - 1 && e.mtp.mpos >= 0 && have_prev;
                            if (pc.mtp_ok) {
                                pc.hprev.resize((size_t)H);
                                CK(cudaMemcpyAsync(pc.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
                            }
                            pend_cks.push_back(std::move(pc));
                        }
                        if (end_pos == n) {
                            if (!computed_final_h) {
                                nc_wide_read_rmsnorm(e.d_lm_streams + (size_t)ch.off * R * H, e.readout, e.final_norm, e.d_final_h,
                                                     Tc, H, R, EPS, e.st, e.pack.is_gguf, nullptr);
                            }
                            e.logits(Tc - 1, 1);
                        }
                    }
                    if (!pend_cks.empty()) {
                        CK(cudaStreamSynchronize(e.st));
                        for (auto& pc : pend_cks) {
                            publish_super_ckpt(pc.pos_len, std::move(ckpt_blobs[pc.blob_idx]), pc.mtp_ok, std::move(pc.hprev));
                        }
                    }
                    o += round_tot;
                    const double nw = now_s();
                    if (nw - last_pp > 0.25 || o == n) {
                        std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                        std::fflush(stdout);
                        last_pp = nw;
                    }
                    if (stop_req()) { stopped = true; break; }
                    continue;
                }
            }
            int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, ppc, tmax, e.pp_on, e.Tcap, e.Tmax);
            {   // NCX_PP_TAIL=K (E1458, layer split only, off by default): the last main chunk of a prompt read is cut into (rest, K). The front stage waits for the
                // next stage to finish the last chunk, so a short last chunk shortens that wait; one more chunk costs its fixed part, hence only when rest >= 640.
                static const int pp_tail = [] { const char* v = std::getenv("NCX_PP_TAIL"); const int k = v ? std::atoi(v) : 0;
                                                if (k > 0) std::fprintf(stderr, "[ncx] NCX_PP_TAIL=%d: the last chunk of a prompt read is at most %d tokens (layer split)\n", k, k); return k; }();
                if (pp_tail > 0 && e.nxt && o + T == pp_main_end && T >= pp_tail + 640) T -= pp_tail;
            }
            e.pipe_next = e.nxt && o + T < n;
            e.forward(ids.data() + o, T);
            if (mtp_live && e.fin_rows) {  // pipelined layer split: the drafter reads the previous chunk now, its final rows came back with this hand-off
                mtp_prefill_chunk(e, ids.data(), o - e.fin_rows, e.fin_rows, n, have_prev, e.d_fin);
                CK(cudaStreamSynchronize(e.st));  // the next embed_rows refills the pinned rows this one uploads
                if (!cks.empty() && cks.back().toks.size() == (size_t)o && !cks.back().mtp_ok) ncx_ckpt_save_mtp(e, cks.back(), have_prev);
            }
            if (mtp_live && !e.pipe_next) mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev, e.d_final_h);
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && (o % 4096 == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(mtp_live && have_prev); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
        }
        e.pipe_next = false;
        {  // NCX_PP_STATS=1: expert uploads since the previous report (this prompt's chunks, plus the last answer's promotions), per stage
            static const bool pp_stats = std::getenv("NCX_PP_STATS") != nullptr;
            if (pp_stats) {
                static uint64_t last_m[2] = {0, 0}, last_b[2] = {0, 0}, last_s[2] = {0, 0};
                int si = 0;
                for (auto* x = &e; x && si < 2; x = x->nxt, ++si) {
                    std::fprintf(stderr, "[ncx] pp stats: stage %d prompt %d tokens (%d new): %llu misses, %llu scratch uploads, %.2f GiB fetched; hot slots %d of %zu experts\n",
                                 si, n, n - reused, (unsigned long long)(x->tier.misses - last_m[si]), (unsigned long long)(x->tier.scratch_fetch - last_s[si]),
                                 (double)(x->tier.fetch_bytes - last_b[si]) / 1073741824.0, x->tier.nhot_active, x->pack.experts.size());
                    last_m[si] = x->tier.misses; last_b[si] = x->tier.fetch_bytes; last_s[si] = x->tier.scratch_fetch;
                    if (x->trunk_i8_n || x->trunk_i8_skip) {
                        std::fprintf(stderr, "[ncx] pp stats: stage %d NCX_TRUNK_I8: %ld trunk products as int8 (%ld took the previous product's quantized activations), %ld left on FP16\n", si, x->trunk_i8_n, x->trunk_i8_reuse, x->trunk_i8_skip);
                        x->trunk_i8_n = x->trunk_i8_skip = x->trunk_i8_reuse = 0;
                    }
                    if (x->pf_cpu_calls) {
                        const double c = (double)x->pf_cpu_calls;
                        std::fprintf(stderr, "[ncx] pp stats: stage %d NCX_PF_CPU per layer-chunk: CPU took %.1f experts (%.1f pairs) in %.2f ms (host blocked %.2f ms, %.0f us per pair); "
                                             "%.1f experts (%.1f MiB) left to upload (%ld calls)\n", si, x->pf_cpu_exp / c, x->pf_cpu_pairs / c, 1e3 * x->pf_cpu_span / c, 1e3 * x->pf_cpu_block / c,
                                     x->pf_cpu_pairs ? 1e6 * x->pf_cpu_span / (double)x->pf_cpu_pairs : 0.0, x->pf_cpu_left / c, x->pf_cpu_left_mib / c, x->pf_cpu_calls);
                        x->pf_cpu_calls = x->pf_cpu_exp = x->pf_cpu_pairs = x->pf_cpu_left = 0; x->pf_cpu_span = x->pf_cpu_block = x->pf_cpu_left_mib = 0;
                    }
                    if (x->pp_calls) {
                        long me = 0, mp = 0; for (int b = 0; b < 8; ++b) { me += x->pph[b]; mp += x->pphp[b]; }
                        std::fprintf(stderr, "[ncx] pp stats: stage %d uploads by pairs served (1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65+): experts %ld %ld %ld %ld %ld %ld %ld %ld; pairs %ld %ld %ld %ld %ld %ld %ld %ld; "
                                             "per layer-chunk: %.1f uploaded experts serving %.1f pairs, %.1f resident experts serving %.1f pairs, of %.0f pairs (%ld calls)\n",
                                     si, x->pph[0], x->pph[1], x->pph[2], x->pph[3], x->pph[4], x->pph[5], x->pph[6], x->pph[7],
                                     x->pphp[0], x->pphp[1], x->pphp[2], x->pphp[3], x->pphp[4], x->pphp[5], x->pphp[6], x->pphp[7],
                                     (double)me / x->pp_calls, (double)mp / x->pp_calls, (double)x->pp_res_n / x->pp_calls, (double)x->pp_res_pairs / x->pp_calls, (double)x->pp_pairs / x->pp_calls, x->pp_calls);
                        for (int b = 0; b < 8; ++b) x->pph[b] = x->pphp[b] = 0;
                        x->pp_pairs = x->pp_res_pairs = x->pp_calls = x->pp_res_n = 0;
                    }
                }
            }
        }
        e.split_drain();  // stopped: the next stage finishes its chunk first
        e.fin_under_way = 0;
        e.img_active = false;
        e.img_next = 0;
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (e.prof && n - reused > 8) {  // E1456: NCX_PROF on the serve path, one table per stage for the prompt read just finished
            e.pflush();
            std::fprintf(stderr, "[prof] stage 0, prompt %d tokens (%d new), wall %.1f ms = %.4f ms/token:\n", n, n - reused, pp_ms, pp_ms / (n - reused));
            e.pprint(n - reused); e.pacc.clear(); e.ppair.clear(); e.ppn.clear();
            std::fprintf(stderr, "[prof] stage 0 prefill pool steps: %ld, host waited for the router ids %.1f us/token, host work after them %.1f us/token (pair sorting %.1f)\n", e.pf_n, 1e6 * e.pf_sync / (n - reused), 1e6 * e.pf_host / (n - reused), 1e6 * e.pf_logic / (n - reused));
            if (e.nxt) e.nxt_w->run([&] { e.nxt->pflush(); std::fprintf(stderr, "[prof] stage 1, prompt %d tokens (%d new):\n", n, n - reused); e.nxt->pprint(n - reused); e.nxt->pacc.clear(); e.nxt->ppair.clear(); e.nxt->ppn.clear(); std::fprintf(stderr, "[prof] stage 1 prefill pool steps: %ld, host waited for the router ids %.1f us/token, host work after them %.1f us/token (pair sorting %.1f)\n", e.nxt->pf_n, 1e6 * e.nxt->pf_sync / (n - reused), 1e6 * e.nxt->pf_host / (n - reused), 1e6 * e.nxt->pf_logic / (n - reused)); });
        }
        if (stopped) {
            if (e.pp_on) e.pp_end();
            live.resize((size_t)o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            std::fflush(stdout);
            continue;
        }
        add_ckpt(mtp_live && have_prev);  // end of prompt
        if (max_new == 0) {
            if (e.pp_on) e.pp_end();
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        if (!std::isfinite(temp) || temp < 0.f) temp = 0.f;
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            return ncx_sample_gpu(e, row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        int gen_cnt = 0;
        const char* finish = "length";
        auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        // Speculative decode: lossless Target Direct Sample Match (=1) or Leviathan-Chen rejection sampling (=2) when temp > 0.
        if (g_serve_spec && (temp <= 0.f || e.acfg.spec_sampled > 0)) {
            static Spec2* sp_greedy = nullptr;   // keep greedy and sampled cost/acceptance calibration separate
            static Spec2* sp_sampled = nullptr;
            static float last_sampled_temp = -1.f;
            Spec2*& sp_slot = (temp <= 0.f) ? sp_greedy : sp_sampled;
            if (!sp_slot) sp_slot = new Spec2(e);
            Spec2& S = *sp_slot;
            S.cfg.mtp_gate = temp > 0.f ? e.acfg.spec_gate_sampled : e.acfg.spec_gate;
            if (temp > 0.f) {
                if (last_sampled_temp > 0.f && std::fabs(temp - last_sampled_temp) > 0.15f) {
                    S.mtp_rate_ratio = 1.0;
                    S.since_mtp = 0;
                }
                last_sampled_temp = temp;
            }
            const size_t local_exp = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
            const bool peer_shrunk = e.peer_pool && (size_t)e.tier.nhot_active * 4 < local_exp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp && !peer_shrunk;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.use_look = use_look;
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }  // a draft outside the vocabulary is dropped (drafts are only guesses)
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            if (mtp_live) e.mtp_note_tokens(&next, 1);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = e.spec_allow_cpu_experts();
            if (e.nxt) e.nxt->cpu_experts_on = e.nxt->spec_allow_cpu_experts();  // the next stage is idle here
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            strata::core::slot_hold_emitted(hold, y);
            if (y == 2) finish = "stop";
            else if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) finish = "hold";
            std::function<int(int)> row_sampler;
            std::function<void(int)> prepare_sampler;
            std::function<bool(int, int, const ncx::DraftDist&, int&)> lc_verify;
            const bool use_lc = (temp > 0.f && e.acfg.spec_sampled >= 2);
            std::mt19937_64 draft_rng(SuffixDrafter::mix(req_seed ^ 0x9E3779B97F4A7C15ull));
            ncx::SpecDraftCfg draft_cfg;
            static NcxBatchSampler batch_sampler;
            batch_sampler.prepared_rows = 0;
            if (temp > 0.f) {
                prepare_sampler = [&](int n_rows) {
                    batch_sampler.prepare(e, n_rows, temp, top_p, min_p, top_k);
                };
                row_sampler = [&](int r) -> int {
                    return batch_sampler.sample_row(e, r, row, temp, top_p, min_p, top_k, rng);
                };
                if (use_lc) {
                    draft_cfg = {true, temp, top_p, min_p, ncx::SpecDraftCfg::DEFAULT_TEMP_SCALE, top_k, &draft_rng};
                    lc_verify = [&](int r, int draft_tok, const ncx::DraftDist& q_r, int& out_tok) -> bool {
                        return batch_sampler.verify_lc_row(e, r, row, temp, top_p, min_p, top_k, draft_tok, q_r, rng, out_tok);
                    };
                }
            }
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 1 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                const int step_budget = (int)(strata::core::slot_cap(max_new, hold) - gen_cnt);
                if (step_budget <= 0) {
                    if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) finish = "hold";
                    break;
                }
                S.cfg.max_t = std::max(1, std::min(std::min(e.acfg.spec_max_t, e.Tmax), e.max_ctx - e.pos - 1));
                // P08: gracefully end with finish="length" if elastic KV cannot grow further during decode.
                if (e.kv_elastic && !e.ensure_kv_for(e.pos + S.cfg.max_t)) {
                    if (!e.ensure_kv_for(e.pos + 1)) { finish = "length"; break; }
                    S.cfg.max_t = 1;
                }
                bool stop = false;
                const int n = spec2_cycle(S, y, step_budget, emitted, stop, row_sampler, prepare_sampler,
                                          use_lc ? &draft_cfg : nullptr, lc_verify);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) {
                    std::printf("T %d\n", emitted[(size_t)i]);
                    ++gen_cnt;
                    strata::core::slot_hold_emitted(hold, emitted[(size_t)i]);
                }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) { finish = "hold"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            e.split_drain();
            if (e.nxt) e.nxt->cpu_experts_on = cpu_prev;
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            if (std::getenv("NCX_SPEC_BINS")) {  // drafter confidence bins of this request (bin edges p < .25 .45 .65 .78 .88 .94 .975 1)
                int n = std::snprintf(g_spec_bins_line, sizeof g_spec_bins_line, "[ncx] spec bins acc/verified:");
                for (int d = 0; d < 2; ++d) {
                    n += std::snprintf(g_spec_bins_line + n, sizeof g_spec_bins_line - (size_t)n, d ? " | chained" : " first");
                    for (int b = 0; b < 8; ++b) n += std::snprintf(g_spec_bins_line + n, sizeof g_spec_bins_line - (size_t)n, " %llu/%llu", (unsigned long long)S.st.bin_acc[d][b], (unsigned long long)S.st.bin_dr[d][b]);
                }
                n += std::snprintf(g_spec_bins_line + n, sizeof g_spec_bins_line - (size_t)n, " | windows by lowest bin full/n(drafts)");
                for (int b = 0; b < 8; ++b) n += std::snprintf(g_spec_bins_line + n, sizeof g_spec_bins_line - (size_t)n, " %llu/%llu(%llu)", (unsigned long long)S.st.win_full[b], (unsigned long long)S.st.win_n[b], (unsigned long long)S.st.win_rows[b]);
                std::snprintf(g_spec_bins_line + n, sizeof g_spec_bins_line - (size_t)n, " | cycles %llu plain %llu\n", (unsigned long long)S.st.cycles, (unsigned long long)S.st.plain);
            }
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            if (S.st.copy_windows) std::fprintf(stderr, "[ncx] copy windows: %llu of %llu verify windows\n", (unsigned long long)S.st.copy_windows, mtp_cycles);
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0 && std::strcmp(finish, "hold") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            strata::core::slot_hold_emitted(hold, next);
            if (next == 2) { finish = "stop"; break; }
            if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) { finish = "hold"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            if (e.kv_elastic && !e.ensure_kv_for(e.pos + 1)) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt(mtp_live && have_prev);  // end of generation (covers the prompt and every token fed back)
        if (e.pp_on) e.pp_end();
        // DONE ... <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>  (the two last fields: tokens proposed from the request's
        // `predict=` ids and how many of them the target accepted; history-lookup drafts are counted on stderr)
        {
            static const int pv_min = std::getenv("NCX_POOL_VERIFY") ? std::atoi(std::getenv("NCX_POOL_VERIFY")) : 0;
            if (pv_min > 0 && n >= pv_min) {  // debug: after a request with at least this many prompt tokens
                if (e.pp_on) e.pp_end();
                e.verify_pool("after request");
                if (e.nxt) e.nxt_w->run([&] { if (e.nxt->pp_on) e.nxt->pp_end(); e.nxt->verify_pool("after request"); });
            }
        }
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, mtp_accepted, mtp_drafted, reused,
                    (unsigned long long)(e.tier.hits - h0), (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
        if (mtp_drafted || mtp_used)
            std::fprintf(stderr, "[ncx] MTP_STATS used=%llu accepted=%llu drafted=%llu cycles=%llu emitted=%llu\n",
                         mtp_used, mtp_accepted, mtp_drafted, mtp_cycles, mtp_emitted);
        if (g_spec_bins_line[0]) { std::fprintf(stderr, "%s", g_spec_bins_line); g_spec_bins_line[0] = 0; }
        if (look_drafted || pred_drafted)
            if (e.nxt && std::getenv("NCX_SPLIT_TIME")) {
                double tf = 0, tb = 0;
                for (int t = 1; t <= 8; ++t) {
                    if (!e.spd_n[t]) continue;
                    std::fprintf(stderr, "[ncx] split decode T=%d: %ld windows, front %.2f ms, waiting for the next stage %.2f ms (its own work %.2f ms) per window\n", t, e.spd_n[t],
                                 1e3 * e.spd_front[t] / e.spd_n[t], 1e3 * e.spd_back[t] / e.spd_n[t], 1e3 * e.nxt->spd_stage[t] / e.spd_n[t]);
                    tf += e.spd_front[t]; tb += e.spd_back[t];
                    e.spd_front[t] = e.spd_back[t] = e.nxt->spd_stage[t] = 0.0; e.spd_n[t] = 0;
                }
                std::fprintf(stderr, "[ncx] split decode total: %.0f ms decode, of it front forward %.0f ms, next stage %.0f ms, everything else (drafter, logits, sampling, commit) %.0f ms; drafter cycles %llu, emitted %llu\n",
                             tg_ms, 1e3 * tf, 1e3 * tb, tg_ms - 1e3 * (tf + tb), mtp_cycles, mtp_emitted);
            }
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
