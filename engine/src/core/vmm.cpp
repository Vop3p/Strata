#include "strata/core/vmm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

// [claude] E730: vmm_set_access_all (shared by every backend below)
namespace strata::core {
namespace {
bool g_access_all = false;
}  // namespace
void vmm_set_access_all(bool on) { g_access_all = on; }
// [claude] E771: the placement verdict (any backend that reads the cards' free VRAM).  Misplaced = the range's card fell short
// of `bytes` by a real amount AND the other cards together lost at least half of that shortfall: a drop elsewhere is required
// so that another process freeing VRAM on this card at the same time (the elastic picture reader) is not taken for one.
bool vmm_misplaced(int dev, const long long* before, const long long* after, int n, long long bytes, bool quiet) {
    if (dev < 0 || dev >= n || bytes <= 0) return false;
    const long long own = before[dev] - after[dev];
    long long other = 0;
    for (int k = 0; k < n; ++k)
        if (k != dev) other += before[k] - after[k];
    // the shortfall on this card must be real (a whole range: over 64 MiB and 1/16 of it; one chunk: half of it), and at least
    // half of it must show up on the other cards
    const long long deficit = bytes - own;
    const long long need_deficit = bytes >= (128ll << 20) ? std::max(64ll << 20, bytes / 16) : bytes / 2;
    const bool bad = deficit >= need_deficit && 2 * other >= deficit;
    if (bad && !quiet)
        std::fprintf(stderr, "strata: VMM placement: CUDA%d mapped %lld MiB of new chunks but its free VRAM fell by %lld MiB while "
                             "the other card(s) fell by %lld MiB - the chunks went to another card (E771); making them again\n",
                     dev, bytes >> 20, own >> 20, other >> 20);
    return bad;
}
}  // namespace strata::core

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }
bool vmm_free_all(long long*, int* n) { *n = 0; return false; }   // [claude] E771: CUDA honours location.id - no check

VmmChunk vmm_chunk_new(int dev) {
    const Api& a = api();
    if (!a.ok) return 0;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = a.dev; }   // [claude] E730: the current device
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (cudaGetDevice(&dev_) != cudaSuccess) { (void) cudaGetLastError(); dev_ = a.dev; }   // [claude] E730: this range's card
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    std::vector<CUmemAccessDesc> ds;   // [claude] E730: the range's card, and every other one when vmm_set_access_all
    int nd = 1;
    if (g_access_all && (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1)) { (void) cudaGetLastError(); nd = 1; }
    for (int k = 0; k < (g_access_all ? nd : 1); ++k) {
        CUmemAccessDesc d{};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id = g_access_all ? k : dev_;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ds.push_back(d);
    }
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran), ds.data(),
                    ds.size()) == CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* env = std::getenv("STRATA_HIP_VMM");
#if defined(_WIN32)
        // Windows HIP (WDDM) reports hipDeviceAttributeVirtualMemoryManagementSupported=1
        // on gfx1201, but hipMemMap/hipMemSetAccess ranges silently corrupt GPU memory
        // (divergent tokens on elastic K/V and non-finite logits on the elastic expert pool).
        // Keep HIP VMM off by default on Windows unless explicitly opted in via STRATA_HIP_VMM=1.
        if (env == nullptr || env[0] != '1') return;
#else
        if (env != nullptr && env[0] == '0') return;
#endif
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        hipDeviceProp_t dev_prop{};
        const char* arch = nullptr;
        if (hipGetDeviceProperties(&dev_prop, a.dev) == hipSuccess) arch = dev_prop.gcnArchName;
        else (void) hipGetLastError();
#if defined(__linux__)
        constexpr bool kLinuxHost = true;
#else
        constexpr bool kLinuxHost = false;
#endif
#if defined(_WIN32)
        constexpr bool kWinHost = true;
#else
        constexpr bool kWinHost = false;
#endif
        if (!hip_vmm_enabled(arch, kLinuxHost, kWinHost, env)) {
            if (kWinHost) {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Windows HIP "
                                     "(set STRATA_HIP_VMM=1 to opt in)\n");
            } else {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Linux %s "
                                     "(ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884; set STRATA_HIP_VMM=1 to opt in)\n",
                             arch != nullptr ? arch : "gfx103x");
            }
            return;
        }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }
// [claude] E771: every card's free VRAM (hipMemGetInfo on each, the current device restored), for the placement check in
// VmmRange::map_range.  STRATA_VMM_PLACE_CHECK=0 turns the check off.
bool vmm_free_all(long long* out, int* n) {
    static const bool on = [] { const char* v = std::getenv("STRATA_VMM_PLACE_CHECK"); return !(v != nullptr && v[0] == '0'); }();
    *n = 0;
    if (!on || !api().ok) return false;
    int nd = 0, cur = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd < 2 || hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); return false; }
    nd = nd > 16 ? 16 : nd;
    bool ok = true;
    for (int k = 0; k < nd && ok; ++k) {
        size_t fr = 0, tot = 0;
        ok = hipSetDevice(k) == hipSuccess && hipMemGetInfo(&fr, &tot) == hipSuccess;
        out[k] = (long long) fr;
    }
    (void) hipSetDevice(cur);
    if (!ok) { (void) hipGetLastError(); return false; }
    *n = nd;
    return true;
}

VmmChunk vmm_chunk_new(int dev) {
    const Api& a = api();
    if (!a.ok) return 0;
    if (dev < 0 && hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); dev = a.dev; }   // [claude] E723: the current device
    const hipMemAllocationProp prop = alloc_prop(dev);
    // [claude] E730 (E727): HIP 7.1 and ROCm 10 place the chunk on the CURRENT device whatever prop.location.id says (the
    // handle still reports the asked device), so the asked device is made current for the call
    int cur = dev;
    if (hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); cur = dev; }
    int place = dev;   // [claude] E771: STRATA_VMM_MISPLACE_TEST=N (test only): card 0's first N chunks are made on card 1
    {
        static const long long n_bad = [] { const char* v = std::getenv("STRATA_VMM_MISPLACE_TEST"); return v != nullptr ? std::atoll(v) : 0ll; }();
        static std::atomic<long long> made{0};
        int nd = 0;
        if (n_bad > 0 && dev == 0 && hipGetDeviceCount(&nd) == hipSuccess && nd > 1 && made.fetch_add(1) < n_bad) place = 1;
    }
    if (cur != place && hipSetDevice(place) != hipSuccess) { fail("hipSetDevice", hipGetLastError()); return 0; }
    hipMemGenericAllocationHandle_t h = nullptr;
    const hipError_t ce = hipMemCreate(&h, (size_t) a.gran, &prop, 0);
    if (cur != place) (void) hipSetDevice(cur);
    if (ce != hipSuccess) { fail("hipMemCreate", ce); return 0; }
#ifdef STRATA_VRAM_LEDGER
    ::strata::vram::note_alloc((void*) h, dev, (size_t) a.gran, __FILE__, __LINE__);   // [claude] E723: VMM chunks in the ledger
#endif
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) {
#ifdef STRATA_VRAM_LEDGER
        ::strata::vram::note_free((void*) (uintptr_t) h);
#endif
        (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
    if (hipGetDevice(&dev_) != hipSuccess) { (void) hipGetLastError(); dev_ = a.dev; }   // [claude] E723: this range's card
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), (size_t) a.gran, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    std::vector<hipMemAccessDesc> ds;   // [claude] E723: the range's card; E730: every card when vmm_set_access_all
    int nd = 1;
    if (g_access_all && (hipGetDeviceCount(&nd) != hipSuccess || nd < 1)) { (void) hipGetLastError(); nd = 1; }
    for (int k = 0; k < (g_access_all ? nd : 1); ++k) {
        hipMemAccessDesc d{};
        d.location.type = hipMemLocationTypeDevice;
        d.location.id = g_access_all ? k : dev_;
        d.flags = hipMemAccessFlagsProtReadWrite;
        ds.push_back(d);
    }
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         ds.data(), ds.size());
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
bool vmm_free_all(long long*, int* n) { *n = 0; return false; }   // [claude] E771
VmmChunk vmm_chunk_new(int) { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
