// src/kernels/dense_i8_bench.cpp - E1319: a dense model's prompt product on its GGUF rows as they are (native_i8_dense_down).
// DENSE_BENCH_TM = the tile (2: 32 columns, 3: 48, 4: 64, 8: 128, the default); each time is four products back to back, over four.
//   dense_i8_bench DIR [T...]     DIR/index.txt: "name type K N rows_ref"; DIR/name.raw = the [N] GGUF rows of K weights, DIR/name.ref =
//                                 rows_ref dequantized rows (float), evenly spaced over N
// Per tensor and T: the time of the activation quantization and of the product (median of 7, four copies of the weights in turn so that a
// repeat does not find them in the last-level cache), TOPS = 2 K N T / t, and the error of the reference rows against a double product:
// relative rms, beside the one an FP16-in / FP32-sum product would have (weights and activations rounded to FP16).
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> std::vector<T> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "no %s\n", p.c_str()); std::exit(2); }
    std::vector<T> v((size_t) f.tellg() / sizeof(T));
    f.seekg(0);
    f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T)));
    return v;
}
template <class T> T* dev(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); return (T*) p; }
template <class T> void up(T* d, const T* h, size_t n) { ck(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice), "h2d"); }
float r16(float x) {   // round to 11 significant bits (FP16's precision; its range is not modelled)
    int e;
    const float m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(m * 2048.0f) / 2048.0f, e);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dense_i8_bench DIR [T...]\n"); return 2; }
    const std::string dir = argv[1];
    std::vector<int> Ts;
    for (int i = 2; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
    if (Ts.empty()) Ts = {17, 128, 1024, 4096};
    const int Tmax = *std::max_element(Ts.begin(), Ts.end());
    std::ifstream idx(dir + "/index.txt");
    std::string line;
    int bad = 0;
    const char* te = std::getenv("DENSE_BENCH_TM");
    const int tile = te ? std::atoi(te) : 8;
    std::printf("tile %d\n", tile);
    while (std::getline(idx, line)) {
        std::istringstream is(line);
        std::string name;
        int type, K, N, nref;
        if (!(is >> name >> type >> K >> N >> nref)) continue;
        if (!k::native_i8_dense_supported(type, K, N)) { std::printf("%-10s type %d %dx%d: not covered\n", name.c_str(), type, K, N); continue; }
        const auto raw = slurp<uint8_t>(dir + "/" + name + ".raw");
        const auto ref = slurp<float>(dir + "/" + name + ".ref");
        constexpr int NC = 4;
        uint8_t* w[NC];
        for (auto& p : w) { p = dev<uint8_t>(raw.size()); up(p, raw.data(), raw.size()); }
        // activations with outliers: normal values, every 97th column 12x (a norm'd residual row has a few such columns)
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) Tmax * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * ((i % (size_t) K) % 97 == 0 ? 12.0f : 1.0f);
        float* dx = dev<float>(x.size());
        up(dx, x.data(), x.size());
        uint8_t* img = dev<uint8_t>((size_t) Tmax * (K / 32) * 36);
        float* y = dev<float>((size_t) Tmax * N);
        auto* gp = dev<unsigned long long>(NC);
        unsigned long long hp[NC];
        for (int c = 0; c < NC; ++c) hp[c] = (unsigned long long) (uintptr_t) w[c];
        up(gp, hp, NC);
        int32_t *gs = dev<int32_t>(2), *ng = dev<int32_t>(1), *ed = dev<int32_t>(Tmax), *to = dev<int32_t>(2);
        std::vector<int32_t> id(Tmax);
        for (int i = 0; i < Tmax; ++i) id[i] = i;
        const int32_t one = 1;
        up(ng, &one, 1); up(ed, id.data(), id.size());
        for (const int T : Ts) {
            const int32_t s2[2] = {0, T};
            up(gs, s2, 2);
            std::vector<double> tq, tm;
            for (int r = 0; r < 8; ++r) {
                ck(cudaDeviceSynchronize(), "sync");
                const auto t0 = std::chrono::steady_clock::now();
                k::native_expert_i8_quantize(dx, T, K, img, nullptr);
                ck(cudaDeviceSynchronize(), "quantize");
                const auto t1 = std::chrono::steady_clock::now();
                for (int c = 0; c < NC; ++c) k::native_i8_dense_down(type, K, N, tile, gp + c, gs, ng, ed, T, img, to, y, nullptr);
                ck(cudaDeviceSynchronize(), "product");
                const auto t2 = std::chrono::steady_clock::now();
                if (r == 0) continue;
                tq.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                tm.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count() / NC);
            }
            std::sort(tq.begin(), tq.end()); std::sort(tm.begin(), tm.end());
            std::vector<float> hy((size_t) T * N);
            ck(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            double se = 0, sf = 0, ss = 0;
            bool finite = true;
            const int nt = std::min(T, 24);
            for (int a = 0; a < nt; ++a) {
                const int t = (int) ((int64_t) a * (T - 1) / std::max(nt - 1, 1));
                for (int j = 0; j < nref; ++j) {
                    const int row = (int) ((int64_t) j * N / nref);
                    double d = 0, h = 0;
                    for (int c = 0; c < K; ++c) {
                        const float wv = ref[(size_t) j * K + c], xv = x[(size_t) t * K + c];
                        d += (double) wv * xv;
                        h += (double) r16(wv) * r16(xv);
                    }
                    const double e = hy[(size_t) t * N + row] - d;
                    finite = finite && std::isfinite(hy[(size_t) t * N + row]);
                    se += e * e; sf += (h - d) * (h - d); ss += d * d;
                }
            }
            const double us = tm[tm.size() / 2], tops = 2.0 * K * N * T / us / 1e6, er = std::sqrt(se / ss);
            const bool ok = finite && er < 2e-2;
            bad += !ok;
            std::printf("%-10s type %2d %5dx%-6d T %4d: quantize %7.0f us, product %8.0f us = %5.1f TOPS, rel rms %.2e (fp16 %.1e)  %s\n", name.c_str(), type, K, N, T,
                        tq[tq.size() / 2], us, tops, er, std::sqrt(sf / ss), ok ? "ok" : "FAIL");
            std::fflush(stdout);
        }
        for (auto* p : w) cudaFree(p);
        cudaFree(dx); cudaFree(img); cudaFree(y); cudaFree(gp); cudaFree(gs); cudaFree(ng); cudaFree(ed); cudaFree(to);
    }
    std::printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad ? 1 : 0;
}
