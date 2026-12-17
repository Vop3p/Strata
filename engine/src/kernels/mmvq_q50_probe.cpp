// src/kernels/mmvq_q50_probe.cpp - E1109 (G2 of notes/bench/e1107/audit.md): is the Q5_0 native_mmvq pass bound by memory bandwidth or by instruction
// issue?  Weight bytes a second for Q5_0 and Q8_0 over the same shapes at T = 1/2/3/4/8 columns, the weights rotated through a working set far past the
// Infinity Cache (256 MiB and more), the activations quantized once outside the timing.  GPU, no model.
//     build/mmvq_q50_probe [reps = 40]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
    std::mt19937 rng(1109);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    const int shapes[3][2] = {{2048, 2048}, {2048, 6144}, {2048, 512}};
    for (int type : {6, 8}) {
        const int bb = type == 6 ? 22 : 34;
        for (const auto& sh : shapes) {
            const int n_in = sh[0], n_out = sh[1];
            const size_t wb = (size_t) n_out * (n_in / 32) * bb;
            if (k::native_mmvq_weight_bytes(type, n_in, n_out) != wb) { std::fprintf(stderr, "type %d: weight bytes %zu, expected %zu\n", type, k::native_mmvq_weight_bytes(type, n_in, n_out), wb); return 2; }
            const int K = (int) std::max<size_t>(2, ((size_t) 320 << 20) / wb);   // 320 MiB of matrices
            std::vector<uint8_t> w(wb);
            for (size_t b = 0; b < wb / bb; ++b) {
                const uint16_t d = (uint16_t) (0x2000 + (rng() & 0x3ff));   // a small positive FP16 scale
                std::memcpy(&w[b * bb], &d, 2);
                for (int i = 2; i < bb; ++i) w[b * bb + i] = (uint8_t) (type == 8 ? (int8_t) ((int) (rng() % 255) - 127) : rng());
            }
            void* dw; ck(cudaMalloc(&dw, wb * K), "w");
            for (int i = 0; i < K; ++i) ck(cudaMemcpy((uint8_t*) dw + wb * i, w.data(), wb, cudaMemcpyHostToDevice), "w up");
            std::vector<float> x((size_t) 8 * n_in);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (auto& v : x) v = nd(rng);
            void *dx, *q; float* y;
            ck(cudaMalloc(&dx, x.size() * 4), "x"); ck(cudaMalloc(&q, k::native_q8_1_bytes(n_in, 8) + 4096), "q"); ck(cudaMalloc((void**) &y, (size_t) 8 * n_out * 4), "y");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
            for (int T : {1, 2, 3, 4, 8}) {
                k::native_quantize_q8_1((const float*) dx, q, n_in, T, s);
                for (int i = 0; i < K; ++i) k::native_mmvq(type, (uint8_t*) dw + wb * i, q, y, n_in, n_out, T, s);
                ck(cudaStreamSynchronize(s), "sync");
                std::vector<float> hy((size_t) T * n_out); ck(cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost), "y");
                size_t bad = 0; for (float v : hy) bad += !(v == v);
                std::vector<double> us;
                for (int round = 0; round < 5; ++round) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) for (int i = 0; i < K; ++i) k::native_mmvq(type, (uint8_t*) dw + wb * i, q, y, n_in, n_out, T, s);
                    ck(cudaStreamSynchronize(s), "sync");
                    us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ((double) reps * K));
                }
                std::sort(us.begin(), us.end());
                std::printf("%s %d x %d (%.2f MiB x %d = %zu MiB) T %d: %.2f us a pass (min %.2f), %.0f GB/s of weights, %.1f TOPS; NaN %zu; y0 %g\n", type == 6 ? "Q5_0" : "Q8_0",
                            n_out, n_in, wb / 1048576.0, K, (wb * K) >> 20, T, us[2], us[0], wb / us[2] / 1e3, 2.0 * n_in * n_out * T / us[2] / 1e6, bad, (double) hy[0]);
                std::fflush(stdout);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(y);
        }
    }
    return 0;
}
