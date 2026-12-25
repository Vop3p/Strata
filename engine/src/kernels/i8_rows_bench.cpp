// src/kernels/i8_rows_bench.cpp - E1329: native_i8_rows on real matrices.  i8_rows_bench DIR (dense_i8_bench's dumps)
// Per tensor, whole and half of the rows, 1 / 5 / 8 / 16 columns, 2 / 4 rows a wave: the time of a product (four copies of the weights in turn), beside the tile kernels' (tile 2), and
// the largest relative error of a reference row against the double product of its dequantized weights and the QUANTIZED columns.
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>
namespace k = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
template <class T> std::vector<T> slurp(const std::string& p) { std::ifstream f(p, std::ios::binary | std::ios::ate); if (!f) { std::fprintf(stderr, "no %s\n", p.c_str()); std::exit(2); } std::vector<T> v((size_t) f.tellg() / sizeof(T)); f.seekg(0); f.read((char*) v.data(), (std::streamsize) (v.size() * sizeof(T))); return v; }
template <class T> T* dev(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "malloc"); return (T*) p; }
template <class T> void up(T* d, const T* h, size_t n) { ck(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice), "h2d"); }
int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "."; std::ifstream idx(dir + "/index.txt"); std::string line; int bad = 0;
    while (std::getline(idx, line)) {
        std::istringstream is(line); std::string name; int type, K, N, nref; if (!(is >> name >> type >> K >> N >> nref)) continue;
        if (!k::native_i8_rows_supported(type, K, N)) { std::printf("%s: not covered\n", name.c_str()); continue; }
        const auto raw = slurp<uint8_t>(dir + "/" + name + ".raw"); const auto ref = slurp<float>(dir + "/" + name + ".ref"); constexpr int NC = 4, C = 16; uint8_t* w[NC]; for (auto& p : w) { p = dev<uint8_t>(raw.size()); up(p, raw.data(), raw.size()); }
        // columns with outliers, as Q8_1 blocks (what the engine has) and as the tile kernels' image
        std::mt19937 rng(5); std::normal_distribution<float> nd; std::vector<uint8_t> q((size_t) C * (K / 32) * 36), q8(q.size()); std::vector<double> xv((size_t) C * K);
        for (int c = 0; c < C; ++c) for (int b = 0; b < K / 32; ++b) {
            float v[32], m = 0; for (int i = 0; i < 32; ++i) { v[i] = nd(rng) * ((b * 32 + i) % 97 == 0 ? 12.f : 1.f); m = std::max(m, std::fabs(v[i])); } const _Float16 d = (_Float16) (m / 127.f), z = 0; const float df = (float) d; uint8_t* o = &q[((size_t) c * (K / 32) + b) * 36];
            std::memcpy(o, &d, 2); std::memcpy(o + 2, &z, 2); std::memcpy(&q8[o - q.data()], &df, 4); for (int i = 0; i < 32; ++i) { const int8_t a = (int8_t) std::clamp((int) std::lround(v[i] * 127.f / m), -127, 127); o[4 + i] = (uint8_t) a; q8[o - q.data() + 4 + i] = (uint8_t) a; xv[(size_t) c * K + b * 32 + i] = (double) df * a; }
        }
        uint8_t *dq = dev<uint8_t>(q.size()), *dq8 = dev<uint8_t>(q.size()); up(dq, q.data(), q.size()); up(dq8, q8.data(), q8.size()); float* y = dev<float>((size_t) C * N);
        auto* gp = dev<unsigned long long>(NC); unsigned long long hp[NC]; for (int c = 0; c < NC; ++c) hp[c] = (unsigned long long) (uintptr_t) w[c]; up(gp, hp, NC); int32_t *gs = dev<int32_t>(2), *ng = dev<int32_t>(1), *ed = dev<int32_t>(C), *to = dev<int32_t>(2); int32_t id[C], one = 1; for (int i = 0; i < C; ++i) id[i] = i; up(ng, &one, 1); up(ed, id, C);
        const auto med = [&](const std::function<void(int)>& f) { std::vector<double> t; for (int r = 0; r < 8; ++r) { ck(cudaDeviceSynchronize(), "sync"); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < 2 * NC; ++i) f(i % NC); ck(cudaDeviceSynchronize(), "run"); if (r) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (2 * NC)); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
        for (const int n : {N, N / 2}) for (const int T : {1, 5, 8, 16}) {
            const int32_t s2[2] = {0, T}; up(gs, s2, 2); const double old = !k::native_i8_dense_supported(type, K, n) ? 0 : med([&](int c) { k::native_i8_dense_down(type, K, n, 2, gp + c, gs, ng, ed, T, dq8, to, y, nullptr); });
            std::printf("%-12s type %2d %5dx%-5d T %2d | tile %6.1f us | rows", name.c_str(), type, K, n, T, old); double best = 1e9;
            for (const int ks : {2, 4}) {
                ck(cudaMemset(y, 0x7f, (size_t) C * N * 4), "set"); const double t = med([&](int c) { k::native_i8_rows(type, K, n, T, w[c], dq, y, ks, nullptr); }); best = std::min(best, t); std::vector<float> h((size_t) T * n); ck(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost), "d2h"); double worst = 0;
                for (int j = 0; j < nref; ++j) { const int row = (int) ((int64_t) j * N / nref); if (row >= n) continue; for (int c = 0; c < T; ++c) { double s = 0, a = 0; for (int i = 0; i < K; ++i) { const double p = (double) ref[(size_t) j * K + i] * xv[(size_t) c * K + i]; s += p; a += p * p; } worst = std::max(worst, std::fabs(h[(size_t) c * n + row] - s) / std::sqrt(a)); } }
                const bool ok = worst < 1e-3 && std::isfinite(worst); bad += !ok; std::printf("  %6.1f%s", t, ok ? "" : "(FAIL)"); if (ks == 4) std::printf(" | err %.0e", worst);
            }
            std::printf(" | %.2fx, %5.0f GB/s\n", old / best, raw.size() * ((double) n / N) / best / 1e3); std::fflush(stdout);
        }
        for (auto* p : w) cudaFree(p); for (void* p : {(void*) dq, (void*) dq8, (void*) y, (void*) gp, (void*) gs, (void*) ng, (void*) ed, (void*) to}) cudaFree(p);
    }
    std::printf(bad ? "FAIL %d\n" : "PASS\n", bad); return bad != 0;
}
