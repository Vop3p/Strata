// [claude] E1262: does a chunked, one-in-flight background keep a foreground copy's wait near one chunk?
//
// Per card: a 256 MiB background refill (3.5 MiB "experts") and a 3.5 MiB foreground copy (an expert the next window
// needs).  The foreground copy is issued the moment the background has started, which is its worst case.
//   alone      the foreground copy with nothing else on the card (the floor)
//   naive-s0   the whole refill queued on the legacy stream first, foreground on the legacy stream (today's refill_queued)
//   naive-s2   the whole refill queued on its own stream, foreground on the legacy stream (two streams, no arbiter)
//   arb-<MiB>  the arbiter, chunk 1 / 4 / 16 MiB, foreground on the legacy stream
// Also checks every byte the arbiter wrote, and reports how long the refill took in each mode.
// Falsified (E1262) if arb-4 adds more than two chunks' time to the foreground copy.
#include "strata/core/copy_arbiter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

int main(int argc, char** argv) {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 7;
    // argv[2] "big": the foreground is a 256 MiB upload (73 experts back to back, as a staging ring or a loan's
    // upload), not one expert - does a second stream alone halve its bandwidth for the whole refill?
    const bool big = argc > 2 && std::strcmp(argv[2], "big") == 0;
    const size_t kExpert = (size_t) 3584 << 10, kRefill = (size_t) 256 << 20;
    const size_t nexp = kRefill / kExpert;
    const size_t nfg = big ? nexp : 1;
    int fails = 0;
    for (int dev = 0; dev < ndev; ++dev) {
        CK(cudaSetDevice(dev));
        uint8_t *hb = nullptr, *hf = nullptr, *db = nullptr, *df = nullptr;
        CK(cudaHostAlloc((void**) &hb, nexp * kExpert, cudaHostAllocDefault));
        CK(cudaHostAlloc((void**) &hf, nfg * kExpert, cudaHostAllocDefault));
        CK(cudaMalloc((void**) &db, nexp * kExpert));
        CK(cudaMalloc((void**) &df, nfg * kExpert));
        for (size_t i = 0; i < nexp * kExpert; ++i) hb[i] = (uint8_t) (i * 131 + 7);
        std::memset(hf, 5, nfg * kExpert);
        cudaStream_t s2;
        CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        auto fg = [&]() {   // the foreground copy as refill_queued issues it: legacy stream, then the caller waits
            const auto t = Clock::now();
            for (size_t i = 0; i < nfg; ++i)
                CK(cudaMemcpyAsync(df + i * kExpert, hf + i * kExpert, kExpert, cudaMemcpyHostToDevice, nullptr));
            CK(cudaStreamSynchronize(nullptr));
            return ms_since(t);
        };
        for (int w = 0; w < 3; ++w) fg();   // warm the path
        struct Row { std::string name; std::vector<double> fg, all; };
        std::vector<Row> rows;
        {
            Row r{"alone", {}, {}};
            for (int k = 0; k < reps; ++k) r.fg.push_back(fg());
            rows.push_back(r);
        }
        for (int mode = 0; mode < 2; ++mode) {
            Row r{mode == 0 ? "naive-s0" : "naive-s2", {}, {}};
            for (int k = 0; k < reps; ++k) {
                CK(cudaDeviceSynchronize());
                const auto t0 = Clock::now();
                cudaStream_t s = mode == 0 ? nullptr : s2;
                for (size_t i = 0; i < nexp; ++i)
                    CK(cudaMemcpyAsync(db + i * kExpert, hb + i * kExpert, kExpert, cudaMemcpyHostToDevice, s));
                r.fg.push_back(fg());
                CK(cudaDeviceSynchronize());
                r.all.push_back(ms_since(t0));
            }
            rows.push_back(r);
        }
        for (size_t chunk_mib : {1, 4, 16}) {
            Row r{"arb-" + std::to_string(chunk_mib), {}, {}};
            for (int k = 0; k < reps; ++k) {
                CK(cudaDeviceSynchronize());
                CK(cudaMemset(db, 0, nexp * kExpert));
                CK(cudaDeviceSynchronize());
                strata::core::CopyArbiter arb;
                std::string err;
                if (!arb.open(dev, chunk_mib << 20, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                for (size_t i = 0; i < nexp; ++i)
                    arb.post({db + i * kExpert, hb + i * kExpert, kExpert}, i % 4 == 0 ? strata::core::CopyArbiter::B1
                                                                                     : strata::core::CopyArbiter::B2);
                const auto t0 = Clock::now();
                if (arb.pump(err) < 0) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }   // a chunk on the wire
                arb.foreground_begin();
                r.fg.push_back(fg());
                arb.foreground_end();
                while (!arb.idle())
                    if (arb.pump(err) < 0) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                r.all.push_back(ms_since(t0));
                std::vector<uint8_t> back(nexp * kExpert);
                CK(cudaMemcpy(back.data(), db, back.size(), cudaMemcpyDeviceToHost));
                if (std::memcmp(back.data(), hb, back.size()) != 0) {
                    std::fprintf(stderr, "CUDA%d arb-%zu: bytes differ after the refill\n", dev, chunk_mib);
                    ++fails;
                }
            }
            rows.push_back(r);
        }
        const double floor = median(rows[0].fg);
        std::printf("CUDA%d: foreground %.1f MiB, background %zu MiB, %d reps (median)\n", dev, nfg * kExpert / 1048576.0,
                    kRefill >> 20, reps);
        std::printf("  %-9s %10s %10s %12s\n", "mode", "fg ms", "fg +ms", "refill ms");
        for (const Row& r : rows)
            std::printf("  %-9s %10.3f %10.3f %12.1f\n", r.name.c_str(), median(r.fg), median(r.fg) - floor,
                        r.all.empty() ? 0.0 : median(r.all));
        // falsification: arb-4's extra wait vs two 4 MiB chunks at the refill's own rate
        const double rate = (double) kRefill / (median(rows[1].all) / 1000.0);   // bytes/s, naive-s0
        const double two_chunks_ms = 2.0 * (4u << 20) / rate * 1000.0;
        const double extra4 = median(rows[4].fg) - floor;
        if (!big)
            std::printf("  arb-4 extra %.3f ms vs two chunks %.3f ms: %s\n", extra4, two_chunks_ms,
                        extra4 <= two_chunks_ms ? "holds" : "FALSIFIED");
        else
            std::printf("  big foreground: naive-s2 %.1f ms vs arb-4 %.1f ms (alone %.1f)\n", median(rows[2].fg), median(rows[4].fg), floor);
        CK(cudaStreamDestroy(s2));
        CK(cudaFree(db));
        CK(cudaFree(df));
        CK(cudaFreeHost(hb));
        CK(cudaFreeHost(hf));
    }
    if (fails) return 1;
    std::puts("copy arbiter bench: bytes checked");
    return 0;
}
