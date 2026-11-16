// src/kernels/route_bell_parity.cpp - [claude] E759 STRATA_ROUTE_BELL: the router with the doorbell folded in
// (native_router_top10_multi_bell) against the two launches it replaces (native_router_top10_multi, then
// doorbell_publish), for n = 1..8 tokens, on plain logits, on logits with exact ties and on logits with NaN.
// Compared with memcmp: the device ids / weights, and the mapped (host) x / ids / weights the CPU pool reads; the
// ring must have gone up by exactly one in each path.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
constexpr int NE = 512, K = 10, N = 2560, MAXT = 8;

struct Mapped {   // a host buffer the GPU writes through its mapped pointer, as the engine's doorbell rows
    void* h = nullptr;
    void* d = nullptr;
    explicit Mapped(size_t bytes) {
        ck(cudaHostAlloc(&h, bytes, cudaHostAllocMapped), "cudaHostAlloc");
        ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
        std::memset(h, 0, bytes);
    }
    ~Mapped() { cudaFreeHost(h); }
};
}  // namespace

int main() {
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    float *d_logits = nullptr, *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr;
    int32_t *d_ida = nullptr, *d_idb = nullptr;
    ck(cudaMalloc(&d_logits, (size_t) MAXT * NE * 4), "malloc");
    ck(cudaMalloc(&d_x, (size_t) MAXT * N * 4), "malloc");
    ck(cudaMalloc(&d_wa, MAXT * K * 4), "malloc");
    ck(cudaMalloc(&d_wb, MAXT * K * 4), "malloc");
    ck(cudaMalloc(&d_ida, MAXT * K * 4), "malloc");
    ck(cudaMalloc(&d_idb, MAXT * K * 4), "malloc");
    Mapped xa((size_t) MAXT * N * 4), xb((size_t) MAXT * N * 4), ia(MAXT * K * 4), ib(MAXT * K * 4), wa(MAXT * K * 4),
        wb(MAXT * K * 4), sa(64), sb(64);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    int fails = 0, cases = 0;
    for (int kind = 0; kind < 3; ++kind) {
        for (int n = 1; n <= MAXT; ++n) {
            for (int rep = 0; rep < 4; ++rep) {
                std::vector<float> lg((size_t) n * NE), x((size_t) n * N);
                for (auto& v : lg) v = nd(rng);
                if (kind == 1)   // exact ties: the smallest index must win in both paths
                    for (int t = 0; t < n; ++t)
                        for (int e = 0; e < NE; e += 7) lg[(size_t) t * NE + e] = 3.0f;
                if (kind == 2)
                    for (int t = 0; t < n; ++t) lg[(size_t) t * NE + (t * 37) % NE] = NAN;
                for (auto& v : x) v = nd(rng);
                ck(cudaMemcpy(d_logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice), "h2d");
                ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d");
                const uint32_t sa0 = *(volatile uint32_t*) sa.h, sb0 = *(volatile uint32_t*) sb.h;
                strata::kernels::native_router_top10_multi(d_logits, d_ida, d_wa, n, st);
                strata::kernels::doorbell_publish(d_x, d_ida, d_wa, (int64_t) n * N, (int64_t) n * K, (float*) xa.d,
                                                  (int32_t*) ia.d, (float*) wa.d, (uint32_t*) sa.d, st);
                strata::kernels::native_router_top10_multi_bell(d_logits, d_idb, d_wb, n, d_x, (int64_t) n * N, (float*) xb.d,
                                                                (int32_t*) ib.d, (float*) wb.d, (uint32_t*) sb.d, st);
                ck(cudaStreamSynchronize(st), "sync");
                std::vector<int32_t> ha(n * K), hb(n * K);
                std::vector<float> fa(n * K), fb(n * K);
                ck(cudaMemcpy(ha.data(), d_ida, n * K * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(hb.data(), d_idb, n * K * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(fa.data(), d_wa, n * K * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(fb.data(), d_wb, n * K * 4, cudaMemcpyDeviceToHost), "d2h");
                ++cases;
                bool ok = std::memcmp(ha.data(), hb.data(), n * K * 4) == 0 && std::memcmp(fa.data(), fb.data(), n * K * 4) == 0 &&
                          std::memcmp(xa.h, xb.h, (size_t) n * N * 4) == 0 && std::memcmp(ia.h, ib.h, n * K * 4) == 0 &&
                          std::memcmp(wa.h, wb.h, n * K * 4) == 0 && std::memcmp(xb.h, x.data(), (size_t) n * N * 4) == 0 &&
                          *(volatile uint32_t*) sa.h == sa0 + 1 && *(volatile uint32_t*) sb.h == sb0 + 1;
                if (!ok) {
                    ++fails;
                    std::fprintf(stderr, "FAIL kind %d n %d rep %d\n", kind, n, rep);
                }
            }
        }
    }
    std::printf("route_bell_parity: %d cases, %d failures\n", cases, fails);
    return fails == 0 ? 0 : 1;
}
