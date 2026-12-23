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
/// An expert's cost is `cost_fixed` + `cost_row` x its rows (a weight read is shared by them).
/// helper[i] = 1 where the helper computes ids[i].  The rule is a prefix sum, so the kernel (tp_exchange.cu, one thread
/// an entry) gives the same answer without a serial loop: the experts with a copy, in order of first appearance, go to
/// the helper as long as an expert's middle lies within the helper's fair share, half of all the work.  `bias`: other work
/// of the layer in the same unit, > 0 on the owner card, < 0 on the helper (the shared expert).
STRATA_TPA_HD inline void tp_assign(const int32_t* ids, int n, const int32_t* copy, int cost_fixed, int cost_row, uint8_t* helper,
                                     int bias = 0) {
    int all = 0;
    for (int i = 0; i < n; ++i) {
        int f = 0;
        while (ids[f] != ids[i]) ++f;
        all += cost_row + (f == i ? cost_fixed : 0);
        helper[i] = 0;
    }
    int before = 0;
    for (int i = 0; i < n; ++i) {
        int f = 0, c = cost_fixed;
        while (ids[f] != ids[i]) ++f;
        if (f != i || copy[ids[i]] < 0) continue;
        for (int j = i; j < n; ++j) c += ids[j] == ids[i] ? cost_row : 0;
        if (2 * before + c <= all + bias)
            for (int j = i; j < n; ++j) if (ids[j] == ids[i]) helper[j] = 1;
        before += c;
    }
}

}  // namespace strata::kernels
