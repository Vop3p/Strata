// src/kernels/hc_persist_parity.cpp - the STRATA_HC_PERSIST=1 hyper-connection read (one persistent kernel) against the
// default multi read (fused_gr_read_multi).
//
// Real geometry (n_embd 2560, hc 4, hc_lr 320), every T = 1..8, the pending write applied and the inject rows on, as the
// verifier calls it. The persistent read sums in another order, so it is bounded, not bitwise: every output (the mixed
// row, the inject outputs, the written R) must be finite and within 1e-4 of the default read relative to its largest
// magnitude, and two runs of the persistent read must agree bit for bit. Where the card does not hold the 80 blocks at
// once (or on CUDA, where the read is not built) the read reports that it did not run and the test passes as a skip.
// `--off`: with STRATA_HC_PERSIST unset the persistent read must never run (the default path is untouched).
// `--slices`: the int8 read (STRATA_HC_PERSIST_Q8=2) of T tokens in one launch against T - 1 and 1 in two, as a card that does not
// hold the widest instance runs it: reports how far apart the rows are (within 1e-5 of the largest value passes).
// GPU, synthetic, no model.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv / unsetenv
#define setenv(k, v, o) _putenv_s((k), (v))
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace k = strata::kernels;

namespace {
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TM = 8;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}
template <typename T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
}  // namespace

int main(int argc, char** argv) {
    const bool off = argc > 1 && std::strcmp(argv[1], "--off") == 0;
    const bool slices = argc > 1 && std::strcmp(argv[1], "--slices") == 0;
    if (slices) setenv("STRATA_HC_PERSIST_Q8", "2", 1);
    if (off) unsetenv("STRATA_HC_PERSIST");
    else setenv("STRATA_HC_PERSIST", "1", 1);
    if (!off) setenv("STRATA_HCP_Q81", "1", 1);   // [claude] E760: read once, before the first persistent read
    k::fused_gr_check();
    k::fused_gr_persist_init();

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    float* dR = dev<float>(R.size());
    float* dbo = up(bo);
    float* dinj = up(inj);
    float* dwn = up(wn);
    uint16_t* dwd = up(wd);
    uint16_t* dwu = up(wu);
    uint16_t* dwi = up(wi);
    float* dxn = dev<float>((size_t) TM * D);
    float* dlo = dev<float>((size_t) TM * LR);
    float* drs = dev<float>((size_t) TM * HC);
    float* dio = dev<float>((size_t) TM * HC);
    float* dmix = dev<float>((size_t) TM * N);

    int bad = 0, ran = 0;
    size_t q8_bytes = 0;
    if (slices && !k::fused_gr_persist_q8_prepare(dwd, dwu, dwi, q8_bytes)) {
        std::printf("SKIP: the int8 persistent read is not used on this card\n");
        return 0;
    }
    for (int T = slices ? 2 : 1; T <= TM; ++T) {
        k::FusedGrArgs a[TM];
        for (int t = 0; t < T; ++t) {
            a[t] = k::FusedGrArgs{};
            a[t].R = dR + (size_t) t * D;
            a[t].R_out = dR + (size_t) t * D;
            a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N;
            a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn;
            a[t].w_down = dwd;
            a[t].w_up = dwu;
            a[t].w_inject = dwi;
            a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR;
            a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC;
            a[t].mixed = dmix + (size_t) t * N;
        }
        if (slices) {
            std::vector<float> s[2];
            bool took = true;
            for (int w = 0; w < 2; ++w) {
                ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
                ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");
                ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "io");
                ck(cudaMemset(dlo, 0xff, (size_t) TM * LR * 4), "lo");
                ck(cudaDeviceSynchronize(), "sync");
                if (w == 0) took = k::fused_gr_read_persist(a, T, nullptr) && took;
                else took = k::fused_gr_read_persist(a, T - 1, nullptr) && k::fused_gr_read_persist(a + T - 1, 1, nullptr) && took;
                ck(cudaDeviceSynchronize(), "read");
                s[w].resize((size_t) T * (N + HC + D + LR));
                float* h = s[w].data();
                ck(cudaMemcpy(h, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h mix");
                ck(cudaMemcpy(h + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h io");
                ck(cudaMemcpy(h + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h R");
                ck(cudaMemcpy(h + (size_t) T * (N + HC + D), dlo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost), "d2h lo");
            }
            const char* name[4] = {"mixed", "inject", "R", "lo"};
            const size_t at[5] = {0, (size_t) T * N, (size_t) T * (N + HC), (size_t) T * (N + HC + D), (size_t) T * (N + HC + D + LR)};
            bool ok = took;
            for (int p = 0; p < 4; ++p) {
                size_t nd = 0, last = 0;   // `last`: of them in the token that ran alone
                double mx = 0.0, ref = 0.0;
                for (size_t i = at[p]; i < at[p + 1]; ++i) {
                    if (std::memcmp(&s[0][i], &s[1][i], 4) != 0) { ++nd; last += i - at[p] >= (at[p + 1] - at[p]) / T * (T - 1); }
                    mx = std::fmax(mx, std::fabs((double) s[0][i] - s[1][i]));
                    ref = std::fmax(ref, std::fabs((double) s[0][i]));
                }
                const double r = mx / (ref > 0 ? ref : 1.0);
                ok = ok && std::isfinite(mx) && r < 1e-5;
                std::printf("T=%d vs %d+1: %-6s %zu of %zu differ (%zu in the last token), max relative difference %.2g\n", T, T - 1,
                            name[p], nd, at[p + 1] - at[p], last, r);
            }
            std::printf("T=%d: %s\n", T, ok ? "ok" : took ? "FAIL" : "NOT TAKEN  FAIL");
            ++ran;
            bad += !ok;
            continue;
        }
        // 0: the default read, 1 and 2: the persistent read twice; each output is mixed | inject | R
        std::vector<float> out[3];
        bool used = true;
        for (int w = 0; w < 3; ++w) {
            ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
            ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");
            ck(cudaMemset(dio, 0xff, (size_t) TM * HC * 4), "io");
            ck(cudaDeviceSynchronize(), "sync");
            if (w == 0) k::fused_gr_read_multi(a, T, dxn, nullptr);
            else used = k::fused_gr_read_persist(a, T, nullptr) && used;
            ck(cudaDeviceSynchronize(), "read");
            out[w].resize((size_t) T * (N + HC + D));
            ck(cudaMemcpy(out[w].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h mix");
            ck(cudaMemcpy(out[w].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h io");
            ck(cudaMemcpy(out[w].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h R");
            if (w == 1 && !used) break;
        }
        if (off) {
            if (used) {
                std::printf("T=%d: the persistent read ran with STRATA_HC_PERSIST unset  FAIL\n", T);
                ++bad;
            }
            continue;
        }
        if (!used) {
            std::printf("T=%d: the persistent read did not run on this card (skip)\n", T);
            continue;
        }
        ++ran;
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        const bool same = std::memcmp(out[1].data(), out[2].data(), out[1].size() * 4) == 0;
        // [claude] E760 STRATA_HCP_Q81: the read also writes each token's q8_1 image; it must be byte for byte what
        // native_quantize_q8_1 makes of the mixed row it stored, and the stored rows must not change
        bool q8_ok = true;
        {
            const size_t qb = (size_t) (N / 32) * 36;
            uint8_t* dq = dev<uint8_t>((size_t) TM * qb);
            uint8_t* dr = dev<uint8_t>((size_t) TM * qb);
            ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
            ck(cudaMemset(dmix, 0xff, (size_t) TM * N * 4), "mix");
            ck(cudaMemset(dq, 0x5a, (size_t) TM * qb), "q");
            k::FusedGrArgs aq[TM];
            for (int t = 0; t < T; ++t) { aq[t] = a[t]; aq[t].q8_mixed = dq + (size_t) t * qb; }
            ck(cudaDeviceSynchronize(), "sync");
            const bool used_q = k::fused_gr_read_persist(aq, T, nullptr);
            ck(cudaDeviceSynchronize(), "read q8");
            std::vector<float> mq((size_t) T * N);
            ck(cudaMemcpy(mq.data(), dmix, mq.size() * 4, cudaMemcpyDeviceToHost), "d2h mix q8");
            cudaStream_t qst = nullptr;
            ck(cudaStreamCreate(&qst), "stream");
            k::native_quantize_q8_1(dmix, dr, N, T, qst);
            ck(cudaStreamSynchronize(qst), "quantize");
            cudaStreamDestroy(qst);
            std::vector<uint8_t> hq((size_t) T * qb), hr((size_t) T * qb);
            ck(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost), "d2h q");
            ck(cudaMemcpy(hr.data(), dr, hr.size(), cudaMemcpyDeviceToHost), "d2h r");
            size_t diff = 0;
            for (size_t i = 0; i < hq.size(); ++i) diff += hq[i] != hr[i];
            const bool mix_same = std::memcmp(mq.data(), out[1].data(), mq.size() * 4) == 0;
            q8_ok = used_q && diff == 0 && mix_same;
            std::printf("T=%d: STRATA_HCP_Q81 q8_1 images %s (%zu of %zu bytes differ), mixed %s  %s\n", T,
                        used_q ? "written" : "NOT TAKEN", diff, hq.size(), mix_same ? "unchanged" : "CHANGED", q8_ok ? "ok" : "FAIL");
            cudaFree(dq);
            cudaFree(dr);
        }
        const bool ok = finite && rel < 1e-4 && same && q8_ok;
        std::printf("T=%d: max relative difference %.3g against the default read, %s, two runs %s  %s\n", T, rel,
                    finite ? "finite" : "NON-FINITE", same ? "bitwise equal" : "DIFFER", ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }
    if (off) std::printf("%s: STRATA_HC_PERSIST unset, the persistent read never ran\n", bad ? "FAIL" : "PASS");
    else if (ran == 0) std::printf("SKIP: the persistent read is not used on this card\n");
    else std::printf("%s: %d token counts checked\n", bad ? "FAIL" : "PASS", ran);
    return bad ? 1 : 0;
}
