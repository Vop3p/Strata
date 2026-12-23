// include/strata/kernels/tp_assign.hpp - which card computes each routed expert of a tensor-parallel window's layer.
//
// Both cards hold the same routed ids and the same copy table, run this function and take their own part, so nothing is
// exchanged: the result must depend on the arguments only (integers, a fixed order).  The layer's owner card holds every
// expert; the other card (the helper) holds copies of some.  An expert goes to one card with all its rows.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_TPA_HD __host__ __device__
#else
#define STRATA_TPA_HD
#endif

namespace strata::kernels {

/// `ids`: the window's `n` routed experts of the layer (rows x k).  `copy[e] >= 0`: the helper has a usable copy.
/// `cost_fixed` + `cost_row` x rows is an expert's cost (a weight read is shared by its rows).
/// helper[i] = 1 where the helper computes ids[i].  n <= 64.  Largest cost first, each to the card with less work so far
/// (a tie: the owner); equal costs in the order of first appearance.
STRATA_TPA_HD inline void tp_assign(const int32_t* ids, int n, const int32_t* copy, int cost_fixed, int cost_row, uint8_t* helper) {
    uint64_t todo = 0;          // first appearances with a copy, not placed yet
    int own = 0, help = 0;
    uint8_t cnt[64];
    for (int i = 0; i < n; ++i) {
        helper[i] = 0;
        cnt[i] = 0;
        int f = 0;
        while (ids[f] != ids[i]) ++f;
        ++cnt[f];               // (f <= i: already zeroed)
    }
    for (int i = 0; i < n; ++i) {
        if (cnt[i] == 0) continue;
        if (copy[ids[i]] >= 0) todo |= 1ull << i;
        else own += cost_fixed + cost_row * cnt[i];
    }
    while (todo != 0) {
        int b = -1;
        for (int i = 0; i < n; ++i)
            if ((todo >> i & 1ull) != 0 && (b < 0 || cnt[i] > cnt[b])) b = i;
        todo &= ~(1ull << b);
        const int c = cost_fixed + cost_row * cnt[b];
        if (help < own) {
            help += c;
            for (int i = b; i < n; ++i) if (ids[i] == ids[b]) helper[i] = 1;
        } else own += c;
    }
}

}  // namespace strata::kernels
