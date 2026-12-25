#pragma once
// The exchange of the two-card token step (STRATA_GLIMMER_TP): each card stores its part of a vector into host memory both cards see, raises
// a flag, waits for the other card's flag and loads the other part.  One kernel per card and exchange, no host in between (the recipe of
// nicejunjie/Strata-rdna3's tp_exchange).  Exchange `seq` uses slot seq & 1: a card stores seq + 2 only after it saw the other card's seq + 1,
// which the other card raised after it had loaded seq.
#include "glimmer_hip_compat.hpp"

#include <cstdint>

namespace strata::glimmer::hip_tp {
constexpr size_t kSlot = 32768;                     // bytes of one slot: the widest vector is a whole residual row (6656 floats)
struct alignas(64) Line { uint32_t v; uint32_t pad[15]; };
struct Shared {                                     // coherent, mapped on both cards
    char data[2][2][kSlot];                         // [writer][slot]
    Line flag[2];                                   // [writer]: the last exchange whose part is in place
    Line err;                                       // an exchange gave up waiting
};

// n_out / n_in: 16-byte words this card sends / receives (0: none)
__global__ void __launch_bounds__(256) k_tp_exchange(const uint4* __restrict__ src, uint4* __restrict__ dst, Shared* sh, int card, int n_out, int n_in, uint32_t seq) {
    const int t = threadIdx.x;
    if (n_out > 0) {
        uint4* o = reinterpret_cast<uint4*>(sh->data[card][seq & 1]);
        for (int i = t; i < n_out; i += 256) o[i] = src[i];
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            *reinterpret_cast<volatile uint32_t*>(&sh->flag[card].v) = seq;
            __threadfence_system();
        }
    }
    if (n_in <= 0) return;
    if (t == 0) {
        const volatile uint32_t* f = &sh->flag[1 - card].v;
        int polls = 0;
        while (static_cast<int32_t>(*f - seq) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (++polls > (1 << 22)) {              // seconds: the other card is gone; do not hang the queue
                *reinterpret_cast<volatile uint32_t*>(&sh->err.v) = seq;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();
    const volatile uint4* in = reinterpret_cast<const volatile uint4*>(sh->data[1 - card][seq & 1]);
    for (int i = t; i < n_in; i += 256) dst[i] = const_cast<const uint4*>(in)[i];
}
}  // namespace strata::glimmer::hip_tp
