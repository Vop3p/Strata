// src/kernels/fetch_rebase_parity.cpp - [claude] E763 B5 STRATA_FETCH_REBASE: fetch_blobs_rebase against fetch_blobs then
// rebase_ptrs, for 0..cap staged blobs from mapped host memory: the staged bytes (memcmp) and the pointers the PCIe share's
// kernels read afterwards (the rebased src array for the two launches, `out` for the fused one) must be the same.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

int main() {
    constexpr int CAP = 16;
    constexpr int64_t BLOB = 1948 * 1024;   // a 16-byte multiple, about the IQ3_S slot
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    std::vector<void*> host(CAP);
    std::mt19937 rng(5);
    for (int k = 0; k < CAP; ++k) {
        ck(cudaHostAlloc(&host[k], BLOB, cudaHostAllocMapped), "hostalloc");
        auto* b = (uint32_t*) host[k];
        for (int64_t i = 0; i < BLOB / 4; ++i) b[i] = rng();
    }
    std::vector<unsigned long long> srcp(CAP);
    for (int k = 0; k < CAP; ++k) { void* d = nullptr; ck(cudaHostGetDevicePointer(&d, host[k], 0), "devptr"); srcp[k] = (unsigned long long) d; }
    unsigned long long *d_src_a = nullptr, *d_src_b = nullptr, *d_out = nullptr;
    int32_t* d_n = nullptr;
    uint8_t *d_dst_a = nullptr, *d_dst_b = nullptr;
    ck(cudaMalloc(&d_src_a, CAP * 8), "m"); ck(cudaMalloc(&d_src_b, CAP * 8), "m"); ck(cudaMalloc(&d_out, CAP * 8), "m");
    ck(cudaMalloc(&d_n, 4), "m"); ck(cudaMalloc(&d_dst_a, CAP * BLOB), "m"); ck(cudaMalloc(&d_dst_b, CAP * BLOB), "m");
    int fails = 0;
    for (int n = 0; n <= CAP; ++n) {
        ck(cudaMemcpy(d_src_a, srcp.data(), CAP * 8, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_src_b, srcp.data(), CAP * 8, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_n, &n, 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemset(d_dst_a, 0x11, CAP * BLOB), "ms"); ck(cudaMemset(d_dst_b, 0x22, CAP * BLOB), "ms"); ck(cudaMemset(d_out, 0, CAP * 8), "ms");
        ck(cudaDeviceSynchronize(), "sync before");   // the memsets run on the legacy stream, the kernels on `st` (non-blocking)
        strata::kernels::fetch_blobs(d_src_a, d_n, d_dst_a, BLOB, CAP, st);
        strata::kernels::rebase_ptrs(d_src_a, d_n, d_dst_a, BLOB, st);
        strata::kernels::fetch_blobs_rebase(d_src_b, d_n, d_dst_b, BLOB, CAP, d_out, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<uint8_t> a((size_t) n * BLOB), b((size_t) n * BLOB);
        if (n > 0) {
            ck(cudaMemcpy(a.data(), d_dst_a, a.size(), cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(b.data(), d_dst_b, b.size(), cudaMemcpyDeviceToHost), "d2h");
        }
        std::vector<unsigned long long> pa(CAP), pb(CAP), sb(CAP);
        ck(cudaMemcpy(pa.data(), d_src_a, CAP * 8, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(pb.data(), d_out, CAP * 8, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sb.data(), d_src_b, CAP * 8, cudaMemcpyDeviceToHost), "d2h");
        bool ok = std::memcmp(a.data(), b.data(), a.size()) == 0 && std::memcmp(b.data(), host.data() ? b.data() : b.data(), 0) == 0;
        for (int k = 0; k < n; ++k) {
            ok = ok && pa[k] - (unsigned long long) d_dst_a == pb[k] - (unsigned long long) d_dst_b;   // the same offsets
            ok = ok && std::memcmp(b.data() + (size_t) k * BLOB, host[k], BLOB) == 0;              // the right bytes
        }
        ok = ok && std::memcmp(sb.data(), srcp.data(), CAP * 8) == 0;   // the fused launch leaves the source pointers alone
        if (!ok) {
            ++fails;
            int bad_ref = 0, bad_new = 0, bad_ptr = 0;
            for (int k = 0; k < n; ++k) {
                bad_ref += std::memcmp(a.data() + (size_t) k * BLOB, host[k], BLOB) != 0;
                bad_new += std::memcmp(b.data() + (size_t) k * BLOB, host[k], BLOB) != 0;
                bad_ptr += pa[k] - (unsigned long long) d_dst_a != pb[k] - (unsigned long long) d_dst_b;
            }
            std::fprintf(stderr, "FAIL n=%d: two-launch blobs wrong %d, fused blobs wrong %d, pointer offsets differ %d, src kept %d\n",
                         n, bad_ref, bad_new, bad_ptr, (int) (std::memcmp(sb.data(), srcp.data(), CAP * 8) == 0));
        }
    }
    std::printf("fetch_rebase_parity: %d counts, %d failures\n", CAP + 1, fails);
    return fails == 0 ? 0 : 1;
}
