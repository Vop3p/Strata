// src/kernels/cuda/tp_exchange.cu - see include/strata/kernels/tp_exchange.hpp.  Its own file: the kernels of the default
// path (verify_kernels.cu) stay as they are.  From nicejunjie/Strata-rdna3 (verify_kernels.cu).
#include "strata/kernels/tp_exchange.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

// ---- TENSOR PARALLEL (verify_kernels.hpp): the cross-card exchange through coherent pinned host memory
namespace {
__global__ void tp_window_begin_kernel(uint32_t* epoch_d, unsigned* cnt, const volatile uint32_t* epoch_h) {
    *epoch_d = *epoch_h;
    *cnt = 0u;
}
constexpr int kTpThreads = 256;
// The stores into the peer's inbox are plain stores into mapped host memory followed by a system fence (as the doorbell
// publish does); the inbox is read with volatile loads (as copy_from_mapped does: fine-grained host memory is not
// cached, and the volatile keeps the compiler from hoisting them over the wait).  The flag store is volatile and fenced
// on both sides (#697: on RDNA a plain store can sit in L2 until the stream syncs).
// [claude] VRAM (STRATA_TP_INBOX=vram): the flag word is in the receiving card's VRAM (uncached) and the inbox fine-grained
// VRAM there, written by the peer over PCIe: the flag is raised with a system-scope release store and polled with
// system-scope acquire loads (p2p_pingpong's recipe); the data path is the same.
template <int MODE, bool VRAM>
__global__ void __launch_bounds__(kTpThreads) tp_exchange_kernel(float4* __restrict__ mine, float4* peer_inbox,
                                                                   const volatile float4* my_inbox,
                                                                   volatile uint32_t* peer_flag,
                                                                   const volatile uint32_t* my_flag,
                                                                   const uint32_t* __restrict__ epoch_d, uint32_t k,
                                                                   uint32_t pub, unsigned* cnt, int rank, int n4) {
    const uint32_t want = *epoch_d + k;
    const int stride = gridDim.x * blockDim.x;
    if (MODE != 2) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) peer_inbox[i] = mine[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned done = atomicAdd(cnt, 1u) + 1u;
            if (done == pub) {   // the last block of this exchange to have stored (pub: the card's sends' blocks so far, this one's included)
                __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__)
                if (VRAM) __hip_atomic_store((uint32_t*) peer_flag, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                else
#endif
                *peer_flag = want;
                __threadfence_system();
            }
        }
    }
    if (MODE != 0 && MODE != 2) return;
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        if (VRAM) { while (__hip_atomic_load((const uint32_t*) my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) strata_spin_pause(); }
        else
#endif
        while (*my_flag < want) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire (RDNA3: else stale lines of the reused inbox)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 b = const_cast<const float4*>(my_inbox)[i];
        if (MODE == 2) { mine[i] = b; continue; }
        const float4 a = mine[i];
        float4 r;
        if (rank == 0) { r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w; }
        else { r.x = b.x + a.x; r.y = b.y + a.y; r.z = b.z + a.z; r.w = b.w + a.w; }
        mine[i] = r;
    }
}
__global__ void tp_wait_epoch_kernel(const volatile uint32_t* flag, const uint32_t* __restrict__ epoch_d, uint32_t k) {
    const uint32_t want = *epoch_d + k;
    while (*flag < want) strata_spin_pause();
    __threadfence_system();
}
}  // namespace

void tp_window_begin(uint32_t* epoch_d, unsigned* cnt, const uint32_t* epoch_h, void* stream) {
    tp_window_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(epoch_d, cnt, (const volatile uint32_t*) epoch_h);
    check("tp_window_begin");
}

int tp_exchange_blocks(int64_t n) {
    int blocks = (int) ((n / 4 + kTpThreads - 1) / kTpThreads);
    if (blocks > 16) blocks = 16;
    if (blocks < 1) blocks = 1;
    return blocks;
}

void tp_exchange(float* mine, float* peer_inbox, const float* my_inbox, uint32_t* peer_flag, const uint32_t* my_flag,
                 const uint32_t* epoch_d, uint32_t k, uint32_t pub, unsigned* cnt, int64_t n, int rank, int mode,
                 void* stream, bool vram) {
    if (mine == nullptr || epoch_d == nullptr || cnt == nullptr || n <= 0 || (n & 3) != 0 || ((uintptr_t) mine & 15) != 0 ||
        (mode != 2 && (peer_inbox == nullptr || peer_flag == nullptr)) || (mode != 1 && (my_inbox == nullptr || my_flag == nullptr))) {
        std::fprintf(stderr, "tp_exchange: invalid arguments\n");
        std::exit(1);
    }
    const int n4 = (int) (n / 4);
    const int blocks = tp_exchange_blocks(n);
    const dim3 grid((unsigned) blocks), block(kTpThreads);
    cudaStream_t cs = (cudaStream_t) stream;
    float4* m4 = (float4*) mine;
    float4* p4 = (float4*) peer_inbox;
    const volatile float4* i4 = (const volatile float4*) my_inbox;
    volatile uint32_t* pf = (volatile uint32_t*) peer_flag;
    const volatile uint32_t* mf = (const volatile uint32_t*) my_flag;
    if (vram) {
        if (mode == 0) tp_exchange_kernel<0, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else if (mode == 1) tp_exchange_kernel<1, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else tp_exchange_kernel<2, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
    } else {
        if (mode == 0) tp_exchange_kernel<0, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else if (mode == 1) tp_exchange_kernel<1, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else tp_exchange_kernel<2, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
    }
    check("tp_exchange");
}

namespace {
__global__ void tp_assign_res_kernel(const int32_t* __restrict__ ids, int n, const int32_t* __restrict__ own,
                                     const int32_t* __restrict__ copy, int helper, int32_t* __restrict__ res,
                                     volatile uint32_t* plan_err, int bias) {
    __shared__ int s_id[kTpAssignMax], s_all[kTpAssignMax], s_can[kTpAssignMax];
    const int t = threadIdx.x;
    const bool on = t < n;
    const int e = on ? ids[t] : -1;
    if (on) s_id[t] = e;
    __syncthreads();
    int f = t, rows = 0;
    if (on)
        for (int j = n - 1; j >= 0; --j)
            if (s_id[j] == e) { f = j; ++rows; }
    const bool first = on && f == t;
    const int cost = first ? 1 + rows : 0;
    const int cs = first ? copy[e] : -1;
    if (on) { s_all[t] = cost; s_can[t] = cs >= 0 ? cost : 0; }
    __syncthreads();
    if (!first) return;
    int all = 0, before = 0;
    for (int j = 0; j < n; ++j) { all += s_all[j]; if (j < t) before += s_can[j]; }
    const bool help = cs >= 0 && 2 * before + cost <= all + bias;
    const int os = own[e];
    res[e] = helper ? (help ? cs : -1) : (help ? -1 : os);
    if (!help && os < 0 && plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
}
}  // namespace

void tp_assign_res(const int32_t* ids, int n, const int32_t* own, const int32_t* copy, bool helper, int32_t* res,
                   uint32_t* plan_err, void* stream, int bias) {
    if (n < 1 || n > kTpAssignMax) { std::fprintf(stderr, "tp_assign_res: %d entries, at most %d\n", n, kTpAssignMax); std::exit(1); }
    tp_assign_res_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(ids, n, own, copy, helper ? 1 : 0, res, plan_err, bias);
    check("tp_assign_res");
}

namespace {
__global__ void tp_combine_kernel(const float4* __restrict__ parts, const int32_t* __restrict__ ids, const int32_t* __restrict__ res,
                                  const float* __restrict__ w, const float4* __restrict__ shared, float4* __restrict__ out,
                                  int n4, int k) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 a = shared != nullptr ? shared[(size_t) t * n4 + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < k; ++j) {
        if (res[ids[t * k + j]] < 0) continue;
        const float4 p = parts[((size_t) t * k + j) * n4 + i];
        const float s = w[t * k + j];
        a.x += s * p.x; a.y += s * p.y; a.z += s * p.z; a.w += s * p.w;
    }
    out[(size_t) t * n4 + i] = a;
}
}  // namespace

void tp_combine(const float* parts, const int32_t* ids, const int32_t* res, const float* weights, const float* shared,
                float* out, int64_t n_embd, int k, int n, void* stream) {
    const int n4 = (int) (n_embd / 4);
    if (n < 1 || (n_embd & 3) != 0 || (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) out) & 15u) != 0) {
        std::fprintf(stderr, "tp_combine: invalid arguments\n");
        std::exit(1);
    }
    tp_combine_kernel<<<dim3((unsigned) ((n4 + 127) / 128), (unsigned) n), 128, 0, (cudaStream_t) stream>>>(
        (const float4*) parts, ids, res, weights, (const float4*) shared, (float4*) out, n4, k);
    check("tp_combine");
}

namespace {
__global__ void __launch_bounds__(256) tp_head_join_kernel(const float4* __restrict__ own, const volatile float4* inbox, const volatile uint32_t* flag,
                                                            const uint32_t* __restrict__ epoch_d, uint32_t k, int own4, int peer4,
                                                            float4* __restrict__ out) {
    const int t = blockIdx.y, stride = gridDim.x * blockDim.x, i0 = blockIdx.x * blockDim.x + threadIdx.x, w = own4 + peer4;
    for (int i = i0; i < own4; i += stride) out[(size_t) t * w + i] = own[(size_t) t * own4 + i];
    if (threadIdx.x == 0) {
        const uint32_t want = *epoch_d + k;
#if defined(__HIP_PLATFORM_AMD__)
        while (__hip_atomic_load((const uint32_t*) flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) strata_spin_pause();
#else
        while (*flag < want) strata_spin_pause();
#endif
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire
    for (int i = i0; i < peer4; i += stride) out[(size_t) t * w + own4 + i] = const_cast<const float4*>(inbox)[(size_t) t * peer4 + i];
}
}  // namespace

void tp_head_join(const float* own, const float* inbox, const uint32_t* flag, const uint32_t* epoch_d, uint32_t k, int n, int n_own,
                  int n_peer, float* out, void* stream) {
    if ((n_own & 3) != 0 || (n_peer & 3) != 0) { std::fprintf(stderr, "tp_head_join: rows of 4\n"); std::exit(1); }
    tp_head_join_kernel<<<dim3(16u, (unsigned) n), 256, 0, (cudaStream_t) stream>>>((const float4*) own, (const volatile float4*) inbox,
        (const volatile uint32_t*) flag, epoch_d, k, n_own / 4, n_peer / 4, (float4*) out);
    check("tp_head_join");
}

void tp_wait_epoch(const uint32_t* flag, const uint32_t* epoch_d, uint32_t k, void* stream) {
    tp_wait_epoch_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((const volatile uint32_t*) flag, epoch_d, k);
    check("tp_wait_epoch");
}

}  // namespace strata::kernels
