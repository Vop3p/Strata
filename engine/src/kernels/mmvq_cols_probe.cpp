// src/kernels/mmvq_cols_probe.cpp - E1106 4b: is one 16-column native_mmvq pass over a Q8_0 matrix bitwise two 8-column passes, and is it faster?
// (the draft layer's prompt pass feeds fc_hidden 8 columns a pass: core/mtp.cpp record_front).  GPU, no model.
//     build/mmvq_cols_probe [n_in n_out reps]
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
static uint16_t f16(float f) {   // positive normal floats only (block scales)
    uint32_t u; std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) ((e << 10) | ((u >> 13) & 0x3ff));
}

int main(int argc, char** argv) {
    const int n_in = argc > 1 ? std::atoi(argv[1]) : 2048, n_out = argc > 2 ? std::atoi(argv[2]) : 2048, reps = argc > 3 ? std::atoi(argv[3]) : 300;
    const int C = 16, nb = n_in / 32;
    std::mt19937 rng(1106);
    std::vector<uint8_t> w((size_t) n_out * nb * 34);
    std::uniform_real_distribution<float> ds(0.002f, 0.02f);
    for (size_t b = 0; b < (size_t) n_out * nb; ++b) {
        const uint16_t d = f16(ds(rng));
        std::memcpy(&w[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    std::vector<float> x((size_t) C * n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng) * ((rng() % 97) == 0 ? 12.0f : 1.0f);   // some outliers
    if (k::native_mmvq_weight_bytes(8, n_in, n_out) != w.size()) { std::fprintf(stderr, "weight bytes mismatch\n"); return 2; }
    const size_t qb1 = k::native_q8_1_bytes(n_in, 1), qbC = k::native_q8_1_bytes(n_in, C);
    std::printf("mmvq_cols_probe: Q8_0 %d x %d, %d columns, q8_1 bytes a column %zu (x%d = %zu, reported %zu), multi_exact %d\n", n_out, n_in, C, qb1,
                C, qb1 * C, qbC, (int) k::native_mmvq_multi_exact());
    void *dw, *dx, *q16, *q8; float *y16, *y8, *y1;
    ck(cudaMalloc(&dw, w.size()), "w"); ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMalloc(&q16, qbC + 4096), "q16"); ck(cudaMalloc(&q8, qbC + 4096), "q8");
    ck(cudaMalloc((void**) &y16, (size_t) C * n_out * 4), "y16"); ck(cudaMalloc((void**) &y8, (size_t) C * n_out * 4), "y8"); ck(cudaMalloc((void**) &y1, (size_t) C * n_out * 4), "y1");
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w up"); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    const float* fx = (const float*) dx;
    auto run16 = [&] { k::native_quantize_q8_1(fx, q16, n_in, 16, s); k::native_mmvq(8, dw, q16, y16, n_in, n_out, 16, s); };
    auto run8 = [&] {   // as record_front: 8 columns quantized into the same scratch, then their pass
        for (int c0 = 0; c0 < C; c0 += 8) { k::native_quantize_q8_1(fx + (size_t) c0 * n_in, q8, n_in, 8, s); k::native_mmvq(8, dw, q8, y8 + (size_t) c0 * n_out, n_in, n_out, 8, s); } };
    auto run1 = [&] { for (int c = 0; c < C; ++c) { k::native_quantize_q8_1(fx + (size_t) c * n_in, q8, n_in, 1, s); k::native_mmvq(8, dw, q8, y1 + (size_t) c * n_out, n_in, n_out, 1, s); } };
    run16(); run8(); run1(); ck(cudaStreamSynchronize(s), "sync");
    std::vector<float> h16((size_t) C * n_out), h8(h16.size()), h1(h16.size());
    ck(cudaMemcpy(h16.data(), y16, h16.size() * 4, cudaMemcpyDeviceToHost), "y16"); ck(cudaMemcpy(h8.data(), y8, h8.size() * 4, cudaMemcpyDeviceToHost), "y8"); ck(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost), "y1");
    size_t d168 = 0, d81 = 0, nan = 0;
    for (size_t i = 0; i < h16.size(); ++i) { d168 += std::memcmp(&h16[i], &h8[i], 4) != 0; d81 += std::memcmp(&h8[i], &h1[i], 4) != 0; nan += !(h16[i] == h16[i]); }
    std::printf("BITWISE 16-col vs 2x8-col: %zu of %zu values differ; 2x8-col vs 16x1-col: %zu differ; non-finite %zu; sample y %g %g %g\n", d168, h16.size(), d81, nan,
                (double) h16[0], (double) h16[h16.size() / 2], (double) h16.back());
    auto time_us = [&](auto&& f) { ck(cudaStreamSynchronize(s), "sync"); const auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < reps; ++r) f();
        ck(cudaStreamSynchronize(s), "sync"); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps; };
    for (int w0 = 0; w0 < 3; ++w0) { run16(); run8(); }
    std::vector<double> t16, t8, t1;
    for (int round = 0; round < 7; ++round) { t16.push_back(time_us(run16)); t8.push_back(time_us(run8)); t1.push_back(time_us(run1)); }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto mn = [](const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); };
    std::printf("TIME us per 16 columns (quantize + mmvq, median / min of 7 rounds x %d): one 16-col pass %.1f / %.1f; two 8-col passes %.1f / %.1f; sixteen 1-col passes %.1f / %.1f\n",
                reps, med(t16), mn(t16), med(t8), mn(t8), med(t1), mn(t1));
    std::printf("RATIO 16-col / 2x8-col = %.3f\n", med(t16) / med(t8));
    // ---- E1106 arm 2: the int8 tile kernels' Q8_0 down form on R rows against 8-column mmvq passes over the same rows ----
    for (int R : {8, 16, 64, 128, 256, 512}) {
        std::vector<float> xr((size_t) R * n_in);
        for (auto& v : xr) v = nd(rng) * ((rng() % 97) == 0 ? 12.0f : 1.0f);
        void *dxr, *img, *qs; float *ya, *yb; unsigned long long* gp; int32_t *gs, *ng, *ed, *to;
        ck(cudaMalloc(&dxr, xr.size() * 4), "xr"); ck(cudaMalloc(&img, (size_t) R * nb * 36 + 4096), "img"); ck(cudaMalloc(&qs, k::native_q8_1_bytes(n_in, 8) + 4096), "qs");
        ck(cudaMalloc((void**) &ya, (size_t) R * n_out * 4), "ya"); ck(cudaMalloc((void**) &yb, (size_t) R * n_out * 4), "yb");
        ck(cudaMalloc((void**) &gp, 8), "gp"); ck(cudaMalloc((void**) &gs, 8), "gs"); ck(cudaMalloc((void**) &ng, 4), "ng"); ck(cudaMalloc((void**) &ed, (size_t) R * 4), "ed"); ck(cudaMalloc((void**) &to, 16), "to");
        const unsigned long long wp = (unsigned long long) (uintptr_t) dw; const int32_t gsv[2] = {0, R}, one = 1;
        std::vector<int32_t> edv(R); for (int i = 0; i < R; ++i) edv[i] = i;
        ck(cudaMemcpy(dxr, xr.data(), xr.size() * 4, cudaMemcpyHostToDevice), "xr up"); ck(cudaMemcpy(gp, &wp, 8, cudaMemcpyHostToDevice), "gp up");
        ck(cudaMemcpy(gs, gsv, 8, cudaMemcpyHostToDevice), "gs up"); ck(cudaMemcpy(ng, &one, 4, cudaMemcpyHostToDevice), "ng up"); ck(cudaMemcpy(ed, edv.data(), (size_t) R * 4, cudaMemcpyHostToDevice), "ed up");
        const float* fr = (const float*) dxr;
        auto mm = [&] { for (int c0 = 0; c0 < R; c0 += 8) { k::native_quantize_q8_1(fr + (size_t) c0 * n_in, qs, n_in, 8, s); k::native_mmvq(8, dw, qs, ya + (size_t) c0 * n_out, n_in, n_out, 8, s); } };
        for (int tm : {4, 8}) {
            if (tm == 8 && R < 96) continue;
            auto i8 = [&] { k::native_expert_i8_quantize(fr, R, n_in, img, s); k::native_i8_dense_down(8, n_in, n_out, tm, gp, gs, ng, ed, R, img, to, yb, s); };
            ck(cudaMemset(yb, 0xff, (size_t) R * n_out * 4), "poison"); mm(); i8(); ck(cudaStreamSynchronize(s), "sync");
            std::vector<float> ha((size_t) R * n_out), hb(ha.size());
            ck(cudaMemcpy(ha.data(), ya, ha.size() * 4, cudaMemcpyDeviceToHost), "ya"); ck(cudaMemcpy(hb.data(), yb, hb.size() * 4, cudaMemcpyDeviceToHost), "yb");
            double se = 0, sr = 0, mx = 0; size_t bad = 0, same = 0;
            for (size_t i = 0; i < ha.size(); ++i) { if (!(hb[i] == hb[i])) { ++bad; continue; } const double d = (double) ha[i] - hb[i]; se += d * d; sr += (double) ha[i] * ha[i]; mx = std::max(mx, std::fabs(d)); same += std::memcmp(&ha[i], &hb[i], 4) == 0; }
            for (int w0 = 0; w0 < 3; ++w0) { mm(); i8(); }
            std::vector<double> ta, tb;
            const int rp = std::max(20, reps * 8 / R);
            auto tus = [&](auto&& f) { ck(cudaStreamSynchronize(s), "sync"); const auto t0 = std::chrono::steady_clock::now(); for (int r = 0; r < rp; ++r) f();
                ck(cudaStreamSynchronize(s), "sync"); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / rp; };
            for (int round = 0; round < 7; ++round) { ta.push_back(tus(mm)); tb.push_back(tus(i8)); }
            std::printf("I8DOWN R %4d tile %d: mmvq 8-col passes %.1f us (%.2f us/row), i8 tile %.1f us (%.2f us/row), ratio %.3f, TOPS %.1f; rel rms %.3e, max abs %.3e, bitwise-equal %zu of %zu, unwritten/NaN %zu\n",
                        R, tm, med(ta), med(ta) / R, med(tb), med(tb) / R, med(tb) / med(ta), (double) R * n_in * n_out / med(tb) / 1e6, std::sqrt(se / std::max(sr, 1e-30)), mx, same, ha.size(), bad);
        }
        cudaFree(dxr); cudaFree(img); cudaFree(qs); cudaFree(ya); cudaFree(yb); cudaFree(gp); cudaFree(gs); cudaFree(ng); cudaFree(ed); cudaFree(to);
    }
    return d168 == 0 && nan == 0 ? 0 : 1;
}
