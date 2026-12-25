#pragma once
// The exchange of the two-card step (STRATA_GLIMMER_TP): each card has half of every output row and both need the whole.  A card stores its
// halves into host memory both cards see, raises a flag, waits for the other card's flag and loads the other halves.  One kernel per card and
// exchange, no host in between (the recipe of nicejunjie/Strata-rdna3's tp_exchange).  Every block has its own piece and its own flags.
// Exchange `seq` uses slot seq & 1: a card stores seq + 2 only after it has loaded the other card's seq + 1, which the other card stored after
// it had loaded seq.
#include "glimmer_hip_compat.hpp"

#include <cstdint>

namespace strata::glimmer::hip_tp {
constexpr int kMaxRows = 16, kMaxBlocks = 16;
constexpr size_t kMaxHalf = 13312;                  // bytes of half a row: 3328 floats
struct alignas(64) Line { uint32_t v; uint32_t pad[15]; };
struct Shared {                                     // coherent, mapped on both cards
    char data[2][2][kMaxRows * kMaxHalf];           // [writer][slot]
    Line flag[2][kMaxBlocks];                       // [writer][block]: the last exchange whose piece is in place
    Line err;                                       // an exchange gave up waiting
};

// src [T][half] (this card's) -> dst [T][2 x half] on both cards; half, in 16-byte words, on the left for card 0
__global__ void __launch_bounds__(256) k_tp_join(const uint4* __restrict__ src, uint4* __restrict__ dst, Shared* sh, int card, int T, int half, uint32_t seq) {
    const int t = threadIdx.x, b = blockIdx.x, n = T * half, per = (n + gridDim.x - 1) / gridDim.x, i0 = b * per + t, i1 = min(n, (b + 1) * per);
    uint4* o = reinterpret_cast<uint4*>(sh->data[card][seq & 1]);
    for (int i = i0; i < i1; i += 256) {
        const uint4 v = src[i];
        o[i] = v;
        dst[(i / half) * 2 * half + card * half + i % half] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        *reinterpret_cast<volatile uint32_t*>(&sh->flag[card][b].v) = seq;
        __threadfence_system();
        const volatile uint32_t* f = &sh->flag[1 - card][b].v;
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
    for (int i = i0; i < i1; i += 256) dst[(i / half) * 2 * half + (1 - card) * half + i % half] = const_cast<const uint4*>(in)[i];
}

// Q8_1 activation blocks (half2 {scale, sum}, 32 codes) as the image the int8 tile kernels read: the scale as one FP32
__global__ void k_q81_to_i8(const uint32_t* __restrict__ x, uint32_t* __restrict__ y, int blocks) {   // 9 dwords a block
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 9) return;
    const uint32_t v = x[i];
    y[i] = i % 9 != 0 ? v : __float_as_uint(__half2float(__ushort_as_half(static_cast<unsigned short>(v & 0xffffu))));
}
}  // namespace strata::glimmer::hip_tp
