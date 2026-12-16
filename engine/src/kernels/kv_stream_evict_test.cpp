// src/kernels/kv_stream_evict_test.cpp - [claude] E1095: kv_stream_evict_range against a host model of the residency map.
// Synthetic maps, no model: random block -> slot assignments, then ranges (empty, one block, unaligned, whole map, past the
// end, clamped below 0) evicted on the device and on the host; every array of the map must match afterwards, and the
// counters (ctl) must be untouched.  Exit 77 without a CUDA device.
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;

struct Host { std::vector<int32_t> table, block, stamp, ref, ctl; };

int run_case(int64_t n_blocks, int64_t n_slots, int64_t resident, const std::vector<std::pair<int64_t, int64_t>>& ranges,
             uint32_t seed) {
    std::mt19937 rng(seed);
    Host h;
    h.table.assign((size_t) n_blocks, -1); h.block.assign((size_t) n_slots, -1); h.stamp.assign((size_t) n_slots, -1);
    h.ref.assign((size_t) n_slots, 0); h.ctl.assign(kKvCtlInts, 0);
    std::vector<int32_t> blocks((size_t) n_blocks), slots((size_t) n_slots);
    std::iota(blocks.begin(), blocks.end(), 0); std::iota(slots.begin(), slots.end(), 0);
    std::shuffle(blocks.begin(), blocks.end(), rng); std::shuffle(slots.begin(), slots.end(), rng);
    for (int64_t i = 0; i < resident; ++i) {
        h.table[(size_t) blocks[(size_t) i]] = slots[(size_t) i];
        h.block[(size_t) slots[(size_t) i]] = blocks[(size_t) i];
        h.stamp[(size_t) slots[(size_t) i]] = (int32_t) (rng() % 1000);
        h.ref[(size_t) slots[(size_t) i]] = (int32_t) (rng() % 2);
    }
    for (int i = 0; i < kKvCtlInts; ++i) h.ctl[(size_t) i] = (int32_t) (rng() % 100000);
    KvStreamMap m;
    m.n_blocks = n_blocks; m.n_slots = n_slots;
    int32_t *miss_b = nullptr, *miss_s = nullptr;
    if (cudaMalloc((void**) &m.page_table, (size_t) n_blocks * 4) != cudaSuccess ||
        cudaMalloc((void**) &m.slot_block, (size_t) n_slots * 4) != cudaSuccess ||
        cudaMalloc((void**) &m.slot_stamp, (size_t) n_slots * 4) != cudaSuccess ||
        cudaMalloc((void**) &m.slot_ref, (size_t) n_slots * 4) != cudaSuccess ||
        cudaMalloc((void**) &miss_b, (size_t) n_slots * 4) != cudaSuccess ||
        cudaMalloc((void**) &miss_s, (size_t) n_slots * 4) != cudaSuccess ||
        cudaMalloc((void**) &m.ctl, kKvCtlInts * 4) != cudaSuccess) {
        std::printf("FAIL: device allocation\n");
        return 1;
    }
    m.miss_block = miss_b; m.miss_slot = miss_s;
    cudaMemcpy(m.page_table, h.table.data(), h.table.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.slot_block, h.block.data(), h.block.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.slot_stamp, h.stamp.data(), h.stamp.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.slot_ref, h.ref.data(), h.ref.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.ctl, h.ctl.data(), h.ctl.size() * 4, cudaMemcpyHostToDevice);
    int64_t evicted = 0;
    for (const auto& r : ranges) {
        kv_stream_evict_range(m, r.first, r.second, nullptr);
        for (int64_t b = std::max<int64_t>(0, r.first); b < std::min(n_blocks, r.second); ++b) {
            const int32_t sl = h.table[(size_t) b];
            if (sl < 0) continue;
            h.block[(size_t) sl] = -1; h.stamp[(size_t) sl] = -1; h.ref[(size_t) sl] = 0; h.table[(size_t) b] = -1;
            ++evicted;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL: synchronize\n"); return 1; }
    Host g = h;
    cudaMemcpy(g.table.data(), m.page_table, g.table.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.block.data(), m.slot_block, g.block.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.stamp.data(), m.slot_stamp, g.stamp.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.ref.data(), m.slot_ref, g.ref.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g.ctl.data(), m.ctl, g.ctl.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(m.page_table); cudaFree(m.slot_block); cudaFree(m.slot_stamp); cudaFree(m.slot_ref); cudaFree(miss_b); cudaFree(miss_s); cudaFree(m.ctl);
    const bool ok = g.table == h.table && g.block == h.block && g.stamp == h.stamp && g.ref == h.ref && g.ctl == h.ctl;
    int64_t left = 0;
    for (int32_t v : h.table) left += v >= 0;
    std::printf("%s blocks %lld slots %lld resident %lld ranges %zu: evicted %lld, left %lld\n", ok ? "ok  " : "FAIL",
                (long long) n_blocks, (long long) n_slots, (long long) resident, ranges.size(), (long long) evicted, (long long) left);
    return ok ? 0 : 1;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { std::printf("SKIP: no device\n"); return 77; }
    int bad = 0;
    bad += run_case(262144, 4096, 4096, {{0, 0}}, 1);                                   // empty: nothing changes
    bad += run_case(262144, 4096, 4096, {{1000, 1001}}, 2);                             // one block
    bad += run_case(262144, 4096, 4096, {{4, 1028}, {2052, 3076}}, 3);                  // two chunks of a DP plan (16K / 4)
    bad += run_case(262144, 4096, 4000, {{1027, 99999}, {5, 6}, {99998, 100003}}, 4);   // unaligned, overlapping
    bad += run_case(262144, 4096, 4096, {{0, 262144}}, 5);                              // the whole map
    bad += run_case(262144, 4096, 4096, {{-50, 300}, {262000, 999999}}, 6);             // clamped at both ends
    bad += run_case(5000, 5120, 5000, {{0, 2500}}, 7);                                  // more slots than blocks
    bad += run_case(333, 77, 77, {{10, 11}, {11, 300}}, 8);                             // small, odd sizes
    std::printf(bad ? "kv_stream_evict_test: %d case(s) FAILED\n" : "kv_stream_evict_test: all cases passed%.0d\n", bad);
    return bad ? 1 : 0;
}
