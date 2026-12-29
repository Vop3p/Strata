// ncx_copy_window.inc - long verify windows for answers that repeat text of the request (--copy-window N). Included by ncx_spec2.inc.
// HIP and layer split (ncx-2gpu): every stage keeps its own snapshot and its own mixer inputs; the next stage saves, rewinds and re-runs on its own thread.
//
// A file with a few edits, a quote or JSON that is passed on: the next tokens are known long before they are written, but a verify window holds 7 drafts. Once
// CW_START tokens have matched the source (the client's prediction or the history), a window takes up to N drafts through the prefill kernels in one forward.
// Where the copy ends, the recurrent state goes back to the start of the window and only the GDP mixers run again, over the accepted rows, from their kept inputs:
// the KV rows and the hidden rows of those tokens are already right. A greedy token that is not the draft, or that leads the second best by less than CW_LEAD, is
// decided by an ordinary one-row step. The accepted rows themselves carry prefill arithmetic, as if that passage had been part of the prompt.
static int g_copy_window = 0;            // --copy-window: most drafts per window, 0 = off
static bool g_cw_gemm = false;           // NCX_CW_GEMM=1: a long window's rows meet the output head as FP16 products (one decode of the head per window, not one per 8 rows)
static bool g_cw_pipe = false;           // NCX_CW_PIPE=1 (layer split): after a window that ended full, the next two go through the stages as a pipeline
static constexpr int CW_START = 32;      // copied tokens before the first long window
static constexpr int CW_MIN = 64;        // a window that ends early costs about as much as three verify windows of 8 rows: no shorter ones
static constexpr float CW_LEAD = 3.0f;   // logits

struct CwTop2 { float v1, v2; int id, pad; };  // best score, second best, token of the best
static constexpr int CW_SEG = 64;
__device__ __host__ __forceinline__ void cw_join(CwTop2& x, const CwTop2& y) {
    if (y.v1 > x.v1 || (y.v1 == x.v1 && y.id < x.id)) { x.v2 = x.v1 > y.v2 ? x.v1 : y.v2; x.v1 = y.v1; x.id = y.id; }
    else if (y.v1 > x.v2) x.v2 = y.v1;
}
__global__ void k_cw_top2(const float* __restrict__ lg, int vocab, CwTop2* __restrict__ out) {  // block = one of CW_SEG pieces (x) of a row (y)
    __shared__ CwTop2 s[256];
    const int seg = vocab / CW_SEG, t = threadIdx.x, first = blockIdx.x * seg;
    const float* p = lg + (size_t)blockIdx.y * vocab;
    CwTop2 b{-1e30f, -1e30f, 0x7fffffff, 0};
    for (int i = first + t; i < first + seg; i += 256) cw_join(b, {p[i], -1e30f, i, 0});
    s[t] = b;
    for (int w = 128; w > 0; w >>= 1) {
        __syncthreads();
        if (t < w) { CwTop2 x = s[t]; cw_join(x, s[t + w]); s[t] = x; }
    }
    __syncthreads();
    if (t == 0) out[blockIdx.y * CW_SEG + blockIdx.x] = s[0];
}
// the same over FP16 scores of one piece: c[row * seg + v] (GEMM output, column = row of the window), block = row, token ids start at `first`
__global__ void k_cw_top2_h(const __half* __restrict__ c, int seg, int first, int piece, CwTop2* __restrict__ out) {
    __shared__ CwTop2 s[256];
    const int t = threadIdx.x;
    const __half* p = c + (size_t)blockIdx.x * seg;
    CwTop2 b{-1e30f, -1e30f, 0x7fffffff, 0};
    for (int i = t; i < seg; i += 256) cw_join(b, {__half2float(p[i]), -1e30f, first + i, 0});
    s[t] = b;
    for (int w = 128; w > 0; w >>= 1) {
        __syncthreads();
        if (t < w) { CwTop2 x = s[t]; cw_join(x, s[t + w]); s[t] = x; }
    }
    __syncthreads();
    if (t == 0) out[blockIdx.x * CW_SEG + piece] = s[0];
}
// best and second-best score of rows [0, R) of `hid` over the whole vocabulary -> c.g_htop [R, CW_SEG] (false: not available, the caller takes the 8-row path)
static bool cw_gemm_top2(Engine& e, const bf16* hid, int R) {
    Engine::CopyWin& c = e.cw;
    const int seg = VOCAB / CW_SEG, rows = g_copy_window + 1;
    if (c.g_state == 0) {
        c.g_state = -1;
        const size_t top = sizeof(CwTop2) * (size_t)rows * CW_SEG;
        if (cudaMalloc(&c.g_w16, (size_t)seg * H * 2) == cudaSuccess && cudaMalloc(&c.g_a16, (size_t)rows * H * 2) == cudaSuccess &&
            cudaMalloc(&c.g_c16, (size_t)rows * seg * 2) == cudaSuccess && cudaMalloc(&c.g_dtop, top) == cudaSuccess && cudaMallocHost(&c.g_htop, top) == cudaSuccess) c.g_state = 1;
        else { (void)cudaGetLastError(); std::fprintf(stderr, "[ncx] NCX_CW_GEMM: no memory on GPU %d, the 8-row path stays\n", e.dev); }
    }
    if (c.g_state != 1 || R > rows) return false;
    const QLin& w = e.lm_head;
    const size_t rb = (size_t)ncx::matrix_bytes(w.code, 1, (uint64_t)w.K);
    ncx::launch_bf16_to_h(hid, c.g_a16, (size_t)R * H, e.st);
    cublasSetStream(e.cb, e.st);
    const float one = 1.0f, zero = 0.0f;
    for (int piece = 0; piece < CW_SEG; ++piece) {
        bf16* wb = reinterpret_cast<bf16*>(c.g_w16);
        ncx::launch_decode_bf16(w.code, w.raw + (size_t)piece * seg * rb, seg, w.K, false, nullptr, wb, e.st);
        ncx::launch_bf16_to_h(wb, c.g_w16, (size_t)seg * H, e.st);  // in place, element by element
        if (!e.rtab_gemm(seg, R, w.K, c.g_w16, c.g_a16, c.g_c16)) {
            const cublasStatus_t s = cublasGemmEx(e.cb, CUBLAS_OP_T, CUBLAS_OP_N, seg, R, w.K, &one, c.g_w16, CUDA_R_16F, w.K, c.g_a16, CUDA_R_16F, w.K, &zero,
                                                  c.g_c16, CUDA_R_16F, seg, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] NCX_CW_GEMM: GEMM failed (%d)\n", (int)s); std::exit(2); }
        }
        k_cw_top2_h<<<R, 256, 0, e.st>>>(c.g_c16, seg, piece * seg, piece, (CwTop2*)c.g_dtop);
    }
    CK(cudaMemcpyAsync(c.g_htop, c.g_dtop, sizeof(CwTop2) * (size_t)R * CW_SEG, cudaMemcpyDeviceToHost, e.st));
    CK(cudaStreamSynchronize(e.st));
    return true;
}
static_assert(VOCAB % (CW_SEG * 256) == 0, "k_cw_top2 covers whole pieces");

static bool cw_setup_one(Engine& e, bool front) {  // on the engine's own thread
    Engine::CopyWin& c = e.cw;
    size_t n = 0;
    for (auto& l : e.L) n += l.mixer == 1 && l.gdp.ssm != nullptr;
    const size_t in = (size_t)(g_copy_window + 1) * GDP_FUSED * 2, snap = n * ((size_t)(DQ + DK + DV) * 6 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4);
    const size_t top = front ? sizeof(CwTop2) * 8 * CW_SEG : 0;
    uint8_t *d = nullptr, *h = nullptr;
    const size_t two = g_cw_pipe ? 2 : 1;
    if (cudaMalloc(&d, snap * two + in + top) != cudaSuccess || cudaMallocHost(&h, in * n * two + top) != cudaSuccess) {
        (void)cudaGetLastError();
        if (d) cudaFree(d);
        std::fprintf(stderr, "[ncx] --copy-window: no memory for %d rows on GPU %d, off\n", g_copy_window + 1, e.dev);
        return false;
    }
    c.snap = d;
    c.snap2 = g_cw_pipe ? d + snap : nullptr;
    c.stage = (bf16*)(d + snap * two);
    c.d_top = front ? d + snap * two + in : nullptr;
    for (auto& l : e.L) if (l.mixer == 1 && l.gdp.ssm != nullptr) {
        l.gdp.cw_in = (bf16*)h; h += in;
        if (g_cw_pipe) { l.gdp.cw_in2 = (bf16*)h; h += in; }
    }
    c.h_top = front ? h : nullptr;
    CK(cudaStreamCreate(&c.st));
    CK(cudaEventCreate(&c.staged));
    CK(cudaEventCreate(&c.sent));
    size_t fr = 0, tot = 0;
    (void)cudaMemGetInfo(&fr, &tot);
    std::fprintf(stderr, "[ncx] copy windows: up to %d drafts on GPU %d (%zu GDP layers, %.0f MiB VRAM, %.0f MiB pinned RAM; %.0f MiB of VRAM left free)\n", g_copy_window, e.dev, n,
                 (snap * two + in) / 1048576.0, in * n * two / 1048576.0, fr / 1048576.0);
    if (g_cw_pipe && front) std::fprintf(stderr, "[ncx] NCX_CW_PIPE: after a full long window the next two run as a pipeline over the two stages\n");
    return true;
}
static void cw_setup(Engine& e) {
    if (g_copy_window < CW_MIN) { g_copy_window = 0; return; }
    if (e.peer || e.peer_pool) { std::fprintf(stderr, "[ncx] --copy-window: not with --peer-device, off\n"); g_copy_window = 0; return; }
    g_copy_window = std::min(g_copy_window, e.Tmax - 1);
    g_cw_gemm = std::getenv("NCX_CW_GEMM") && std::atoi(std::getenv("NCX_CW_GEMM")) != 0 && e.lm_head.is_iq() && !e.lm_head.bf;
    if (g_cw_gemm) std::fprintf(stderr, "[ncx] NCX_CW_GEMM: long windows are verified with FP16 products of the output head (greedy requests)\n");
    g_cw_pipe = e.nxt && std::getenv("NCX_CW_PIPE") && std::atoi(std::getenv("NCX_CW_PIPE")) != 0;
    bool ok = cw_setup_one(e, true);
    if (ok && e.nxt) e.nxt_w->run([&] { ok = cw_setup_one(*e.nxt, false); });
    if (!ok) g_copy_window = 0;
}

// the recurrent state of every GDP layer <-> its copy in VRAM
static void cw_state(Engine& e, bool save, int slot = 0) {
    uint8_t* b = slot ? e.cw.snap2 : e.cw.snap;
    auto cp = [&](void* live, size_t n) { CK(cudaMemcpyAsync(save ? (void*)b : live, save ? live : (void*)b, n, cudaMemcpyDeviceToDevice, e.st)); b += n; };
    for (auto& l : e.L) {
        if (l.mixer != 1 || !l.gdp.cw_in) continue;
        cp(l.gdp.q_conv, (size_t)DQ * 6);
        cp(l.gdp.k_conv, (size_t)DK * 6);
        cp(l.gdp.v_conv, (size_t)DV * 6);
        cp(l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4);
    }
}

// After every token: which text is being copied, and for how long. This and the start of a long window depend on the tokens only, never on where the timed verify
// windows happened to end, so the same request gets the same windows and the same answer. A newly found text starts at most at CW_START - 8: a verify window
// (up to 8 tokens) cannot run past the start of a long one unnoticed.
static void cw_follow(Spec2& S) {
    int src = -1, at = 0, L = 0;
    if (S.cfg.use_pred && !S.P.empty()) {
        if (S.pcur < 0) S.realign();
        if (S.pcur >= 0 && S.pcur < (int)S.P.size()) { src = 0; at = S.pcur; L = S.prun; }
    }
    if (src < 0 && S.cfg.use_look) {
        S.look.sync_gen(S.H, S.H.size() >= 2 ? S.H.size() - 2 : 0);
        const int end = S.look.find(S.H, L);
        if (end >= 0) { src = 1; at = end + 1; }
    }
    S.cw_run = src < 0 ? 0 : (src == S.cw_src && at == S.cw_at + 1 ? S.cw_run + 1 : std::min(L, CW_START - 8));
    S.cw_src = src;
    S.cw_at = at;
}

// copied tokens before a long window; later where copied passages of this answer have been short
static int cw_start(const Spec2& S) { return 2.0 * S.cw_toks / S.cw_ends >= CW_MIN ? CW_START : CW_MIN; }

// the drafts of the next long window -> S.cw_draft; returns the source, -1 = no long window now
static int cw_pick(Spec2& S, int budget) {
    std::vector<int>& dr = S.cw_draft;
    dr.clear();
    if (S.cw_src < 0 || S.cw_run < cw_start(S)) return -1;
    // up to 4x what has been copied so far; beyond as much again only where copied passages have been that long
    const int n = std::min({g_copy_window, budget - 1, S.e.max_ctx - S.e.pos - 2,
                            (int)std::min(4.0 * S.cw_run, std::max((double)S.cw_run, 2.0 * S.cw_toks / S.cw_ends))});
    if (n < CW_MIN) return -1;
    const std::vector<int>& from = S.cw_src == 0 ? S.P : S.H;
    for (int i = S.cw_at; i < (int)from.size() && (int)dr.size() < n && from[(size_t)i] != 2; ++i) dr.push_back(from[(size_t)i]);  // never across an end-of-answer token
    return (int)dr.size() >= CW_MIN / 2 ? S.cw_src : -1;
}

// Where the copy ended: this engine's recurrent state goes back to the start of the window and its GDP mixers run again over the T rows that stay. On its own thread.
static void cw_rewind(Engine& e, int T, int new_pos, int slot = 0) {
    Engine::CopyWin& c = e.cw;
    CK(cudaStreamSynchronize(c.st));  // the kept inputs have arrived
    cw_state(e, false, slot);
    for (auto& l : e.L) {
        if (l.mixer != 1 || !l.gdp.cw_in || T == 0) continue;
        Gdp& g = l.gdp;
        CK(cudaMemcpyAsync(c.stage, slot ? g.cw_in2 : g.cw_in, (size_t)T * GDP_FUSED * 2, cudaMemcpyHostToDevice, e.st));
        ncx::launch_gdp_prefill_fused(c.stage, g.q_conv, g.k_conv, g.v_conv, g.conv_w, g.A_log, g.dt_bias, g.ssm, g.o_norm, e.d_gdp_o, e.d_gdp_onorm,
                                      e.d_gdp_wy, e.gdp_wy_bytes, T, GDP_HEADS, -1e30f, EPS, e.st);
    }
    e.pos = new_pos;
    if (e.stage_lb > 0) CK(cudaStreamSynchronize(e.st));
}

// one long window: y_cur + S.cw_draft; the counterpart of spec2_cycle
static int cw_cycle(Spec2& S, int y_cur, int src, int budget, std::vector<int>& emitted, bool& stop, const std::function<int(int)>& sampler,
                    const std::function<void(int)>& prepare_sampler = nullptr) {
    Engine& e = S.e;
    Engine::Mtp& m = e.mtp;
    Engine::CopyWin& c = e.cw;
    // NCX_CW_PIPE: the last long window ended full and this one has its full size -> take the drafts of one more. The rows are split exactly as two windows
    // in a row would be (the second one starts with the token the first one is expected to end with), so the arithmetic of every row is unchanged.
    int K1 = (int)S.cw_draft.size();
    bool pair = false;
    if (g_cw_pipe && e.nxt && S.cw_pair_ok && K1 == g_copy_window) {
        const std::vector<int>& from = S.cw_src == 0 ? S.P : S.H;
        const int room = std::min({g_copy_window + 1, budget - 1 - K1, e.max_ctx - e.pos - 2 - K1});
        std::vector<int> more;
        for (int i = S.cw_at + K1; i < (int)from.size() && (int)more.size() < room && from[(size_t)i] != 2; ++i) more.push_back(from[(size_t)i]);
        if ((int)more.size() >= CW_MIN + 1) { S.cw_draft.insert(S.cw_draft.end(), more.begin(), more.end()); pair = true; }
    }
    const std::vector<int>& dr = S.cw_draft;
    const bool have_mtp = m.loaded && S.cfg.use_mtp;
    const int K = (int)dr.size(), pos0 = e.pos;
    const double t0 = now_s();
    std::vector<int> vt(1, y_cur);
    vt.insert(vt.end(), dr.begin(), dr.end());
    // the MTP cells follow the rows ids[0..T) that the trunk has just read (the cell of ids[0] is already there)
    auto follow_h = [&](const int* ids, int T, const bf16* hid) {
        if (!have_mtp) return;
        if (T > 1) mtp_kv_only(e, ids + 1, hid, T - 1);
        CK(cudaMemcpyAsync(m.h_prev, hid + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
    };
    auto follow = [&](const int* ids, int T) { follow_h(ids, T, e.d_final_h); };
    if (have_mtp) {
        if (!m.anchor_ready) mtp_kv_only(e, &y_cur, m.h_prev, 1);
        m.anchor_ready = false;
    }
    // rows [0, R) of final-hidden rows `hid` against the drafts dq[0, Kd): accepted drafts, the token behind them (-1: none), or "an ordinary step decides"
    auto verify = [&](const bf16* hid, const int* dq, int R, int Kd, int& acc_w, int& next_w, bool& step_w) {
        acc_w = 0; next_w = -1; step_w = false;
        const bool all = !sampler && g_cw_gemm && R > 16 && cw_gemm_top2(e, hid, R);
        for (int r0 = 0; r0 < R && next_w < 0 && !step_w; r0 += 8) {
            const int n = std::min(8, R - r0);
            const CwTop2* top = all ? (const CwTop2*)c.g_htop + (size_t)r0 * CW_SEG : (const CwTop2*)c.h_top;
            if (!all) e.logits_from(hid, r0, n);
            if (sampler && prepare_sampler) prepare_sampler(n);
            if (!sampler && !all) {
                k_cw_top2<<<dim3(CW_SEG, n), 256, 0, e.st>>>(e.d_logits, VOCAB, (CwTop2*)c.d_top);
                CK(cudaMemcpyAsync(c.h_top, c.d_top, sizeof(CwTop2) * CW_SEG * n, cudaMemcpyDeviceToHost, e.st));
                CK(cudaStreamSynchronize(e.st));
            }
            for (int j = 0; j < n && next_w < 0 && !step_w; ++j) {
                int t;
                if (sampler) t = sampler(j);
                else {
                    CwTop2 b = top[j * CW_SEG];
                    for (int i = 1; i < CW_SEG; ++i) cw_join(b, top[j * CW_SEG + i]);
                    t = b.id;
                    step_w = b.v1 - b.v2 < CW_LEAD;
                }
                if (r0 + j < Kd && t == dq[r0 + j] && !step_w) ++acc_w;
                else if (r0 + j < Kd && !sampler) step_w = true;
                else if (!step_w) next_w = t;
            }
        }
    };
    // the rows that stay after a window that ended early: both stages go back to `slot`'s start and keep Tk rows; then the ordinary step, if one decides
    auto settle = [&](const int* ids, int Tk, int base_pos, int slot, const bf16* hid, bool step_w, int acc_w, int& next_w) {
        if (e.nxt) { e.split_drain(); e.nxt_w->run([&] { cw_rewind(*e.nxt, Tk, base_pos + Tk, slot); }); }
        cw_rewind(e, Tk, base_pos + Tk, slot);
        if (Tk > 0) follow_h(ids, Tk, hid);
        if (step_w) {
            const int* y = ids + acc_w;
            if (have_mtp && acc_w > 0) mtp_kv_only(e, y, m.h_prev, 1);
            e.forward(y, 1);
            e.logits(0, 1);
            next_w = e.argmax_row0();
            follow(y, 1);
        }
    };
    cw_state(e, true, 0);
    if (e.nxt) {
        e.split_drain();
        e.nxt_w->run([&] { cw_state(*e.nxt, true, 0); CK(cudaStreamSynchronize(e.nxt->st)); });
        e.nxt->cw.slot = 0;
        e.nxt->cw.keep = true;
    }
    c.slot = 0;
    c.keep = true;
    int acc = 0, next = -1, pair_hit = -1;
    bool step = false;  // the token behind the accepted drafts needs an ordinary step
    const double cw_tf0 = now_s();
    double cw_tf1 = 0, cw_tl0 = 0, cw_tl1 = 0;
    if (!pair) {
        e.forward(vt.data(), K + 1);
        cw_tf1 = now_s();
        c.keep = false;
        if (e.nxt) e.nxt->cw.keep = false;
        cw_tl0 = now_s();
        verify(e.d_final_h, dr.data(), K + 1, K, acc, next, step);
        cw_tl1 = now_s();
        if (acc == K && !step) follow(vt.data(), K + 1);
        else settle(vt.data(), step ? acc : acc + 1, pos0, 0, e.d_final_h, step, acc, next);
    } else {
        // window 1 = y_cur + dr[0, K1) and is expected to end with dr[K1]; window 2 = dr[K1] + dr[K1 + 1, K)
        const int T1 = K1 + 1, T2 = K - K1;
        Engine* nx = e.nxt;
        e.pipe_next = true;
        e.forward(vt.data(), T1);  // returns at the hand-off: the next stage reads window 1 while this one reads window 2
        e.pipe_next = false;
        c.slot = 1;
        cw_state(e, true, 1);
        e.nxt_pre = [nx] { nx->cw.slot = 1; cw_state(*nx, true, 1); };
        int acc1 = 0, next1 = -1;
        bool step1 = false;
        double tv1 = 0;
        e.mid_hand = [&] {  // window 1's rows are back (d_fin); the next stage is busy with window 2
            const double t = now_s();
            verify(e.d_fin, dr.data(), T1, T1, acc1, next1, step1);
            if (acc1 == T1) {
                follow_h(vt.data(), T1, e.d_fin);
                if (have_mtp) mtp_kv_only(e, vt.data() + T1, m.h_prev, 1);  // window 2's first token: what the next cycle would do for its y_cur
            }
            tv1 = now_s() - t;
        };
        e.forward(vt.data() + T1, T2);
        cw_tf1 = now_s() - tv1;
        c.keep = false;
        nx->cw.keep = false;
        e.fin_rows = 0;
        cw_tl0 = now_s() - tv1;
        if (acc1 == T1) {
            int acc2 = 0;
            pair_hit = 1;
            verify(e.d_final_h, dr.data() + T1, T2, T2 - 1, acc2, next, step);
            if (acc2 == T2 - 1 && !step) follow(vt.data() + T1, T2);
            else settle(vt.data() + T1, step ? acc2 : acc2 + 1, pos0 + T1, 1, e.d_final_h, step, acc2, next);
            acc = T1 + acc2;
        } else {  // window 1 ended early: window 2 is dropped. All of window 1's rows stay only when just the token behind them differs: that is slot 1's start.
            pair_hit = 0;
            acc = acc1; next = next1; step = step1;
            const int Tk = step ? acc : acc + 1;
            if (Tk == T1) settle(vt.data() + T1, 0, pos0 + T1, 1, e.d_fin, false, 0, next);
            else settle(vt.data(), Tk, pos0, 0, e.d_fin, step, acc, next);
            if (Tk == T1) follow_h(vt.data(), T1, e.d_fin);
        }
        cw_tl1 = now_s();
        nx->cw.slot = 0;
        c.slot = 0;
    }
    S.cw_pair_ok = acc == K && !step;
    static const bool cw_dbg = std::getenv("NCX_CW_STAT") != nullptr;  // one line per long window: drafts, accepted, how it ended, forward ms, whole cycle ms
    if (cw_dbg) {
        CK(cudaStreamSynchronize(e.st));  // the stat line only: what follows the verification (rewind, drafter rows) is queued, not waited for
        std::fprintf(stderr, "[ncx] cw: K %d acc %d end %s forward %.1f ms cycle %.1f ms pos %d | before forward %.1f, logits+verify %.1f, after verify %.1f ms%s\n", K, acc, acc == K && !step ? "full" : (step ? "step" : "other-token"),
                     1e3 * (cw_tf1 - cw_tf0), 1e3 * (now_s() - t0), pos0, 1e3 * (cw_tf0 - t0), 1e3 * (cw_tl1 - cw_tl0), 1e3 * (now_s() - cw_tl1),
                     pair_hit < 0 ? "" : (pair_hit ? " | pair: both windows" : " | pair: first window ended, second dropped"));
    }
    S.cw_toks = 0.9 * S.cw_toks + acc;
    S.cw_ends = 0.9 * S.cw_ends + (acc < K);
    emitted.assign(dr.begin(), dr.begin() + acc);
    emitted.push_back(next);
    stop = next == 2;
    S.st.t_verify += now_s() - t0;
    S.st.emitted += emitted.size();
    ++S.st.used[src];
    ++S.st.copy_windows;
    S.st.drafted[src] += (uint64_t)K;
    S.st.accepted[src] += (uint64_t)acc;
    for (int t : emitted) {
        S.H.push_back(t);
        S.note_token(t, false);
        S.look.note_committed(S.H, t);
        cw_follow(S);
    }
    const int nt = std::min(64, acc + 1);  // the drafter's vocabulary: the newest tokens are enough, the older ones come from the text it already has
    if (have_mtp) e.mtp_note_tokens(emitted.data() + (acc + 1 - nt), nt);
    return acc + 1;
}
