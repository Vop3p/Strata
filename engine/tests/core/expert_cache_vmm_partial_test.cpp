// [claude] E723: a VMM expert cache mapped only in part (ExpertCache::set_vmm_map_bytes) and grown later (vmm_grow).
// The slots mapped at open keep their address and bytes across a grow; the new ones read zero and take writes; the
// VRAM comes from the device the cache was opened on (a layer split opens one per card).  Exits 77 without VMM.
#include "strata/core/expert_cache.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}
size_t free_on(int dev) {
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(dev);
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    cudaSetDevice(cur);
    return f;
}
bool fill(strata::core::ExpertCache& c, int64_t from, int64_t to, const std::vector<int64_t>& sz) {
    for (int64_t i = from; i < to; ++i) {
        std::vector<uint8_t> b((size_t) sz[(size_t) i], (uint8_t) (i * 7 + 1));
        if (cudaMemcpy(c.device_slot((int32_t) i), b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    return true;
}
// slots [from, to): each byte is (i * 7 + 1), or 0 when `zero`
bool check(const strata::core::ExpertCache& c, int64_t from, int64_t to, const std::vector<int64_t>& sz, bool zero) {
    for (int64_t i = from; i < to; ++i) {
        std::vector<uint8_t> b((size_t) sz[(size_t) i]);
        if (cudaMemcpy(b.data(), c.device_slot((int32_t) i), b.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        const uint8_t want = zero ? 0 : (uint8_t) (i * 7 + 1);
        for (const uint8_t x : b)
            if (x != want) return false;
    }
    return true;
}

int run_on(int dev, int n_dev) {
    cudaSetDevice(dev);
    if (!strata::core::vmm_available()) { std::printf("SKIP: no VMM on device %d\n", dev); return 77; }
    const int64_t g = (int64_t) strata::core::vmm_granularity();
    // sized slots like a native pack's: three sizes, 64 slots, ~1.5 MiB each -> ~96 MiB arena
    std::vector<int64_t> sz;
    for (int i = 0; i < 64; ++i) sz.push_back(i % 3 == 0 ? (1 << 20) + 4096 : i % 3 == 1 ? (3 << 19) : (1 << 21) - 512);
    strata::core::ExpertCache::set_vmm(true);
    strata::core::ExpertCache c;
    c.set_vmm_map_bytes(16 * g);   // ~32 MiB of ~96
    const size_t f0 = free_on(dev), fo0 = n_dev > 1 ? free_on(1 - dev) : 0;
    std::string err;
    if (!c.open_sized(sz, 4, 64, err)) return fail("open_sized", err);
    if (!c.vmm_partial()) return fail("not partial after open");
    const int64_t live0 = c.slots(), full = c.full_slots();
    std::printf("device %d: %lld of %lld slots mapped (%.1f of %.1f MiB)\n", dev, (long long) live0, (long long) full,
                c.mapped_bytes() / 1048576.0, c.full_bytes() / 1048576.0);
    if (live0 <= 0 || live0 >= full) return fail("live slots not a proper prefix");
    if (c.mapped_bytes() != 16 * g) return fail("mapped bytes != 16 chunks");
    const size_t f1 = free_on(dev), fo1 = n_dev > 1 ? free_on(1 - dev) : 0;
    // the 32 MiB came off this device, not the other (2 MiB slack for the runtime's own bookkeeping)
    if ((int64_t) f0 - (int64_t) f1 < 16 * g - (2 << 20)) return fail("this device's free VRAM did not drop by the mapped part");
    if (n_dev > 1 && (int64_t) fo0 - (int64_t) fo1 > (8 << 20)) return fail("the other device lost VRAM: the chunks went to the wrong card");
    if (!check(c, 0, live0, sz, true)) return fail("mapped slots not zeroed");
    if (!fill(c, 0, live0, sz)) return fail("fill before grow");
    std::vector<uint8_t*> addr;
    for (int64_t i = 0; i < live0; ++i) addr.push_back(c.device_slot((int32_t) i));
    if (!c.vmm_grow(c.full_bytes() + g, err)) return fail("vmm_grow", err);   // past the end: capped at the arena
    if (c.slots() != full) return fail("not every slot live after a full grow");
    for (int64_t i = 0; i < live0; ++i)
        if (c.device_slot((int32_t) i) != addr[(size_t) i]) return fail("a slot moved");
    if (!check(c, 0, live0, sz, false)) return fail("old slots changed across the grow");
    if (!check(c, live0, full, sz, true)) return fail("new slots not zero");
    if (!fill(c, live0, full, sz) || !check(c, 0, full, sz, false)) return fail("new slots not writable");
    const size_t f2 = free_on(dev);
    const int64_t full_mapped = c.mapped_bytes();
    c.close();
    const size_t f3 = free_on(dev);
    std::printf("device %d: free MiB before open %zu, after open %zu, grown %zu, after close %zu\n", dev, f0 >> 20, f1 >> 20, f2 >> 20, f3 >> 20);
    // the arena's chunks come back (f0 is before the runtime's first kernels, whose code objects stay loaded)
    if ((int64_t) f3 - (int64_t) f2 < full_mapped - (4 << 20)) return fail("close did not give the VRAM back");
    std::printf("device %d: ok (grown to %lld slots, every old slot in place)\n", dev, (long long) full);
    return 0;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { std::printf("SKIP: no GPU\n"); return 77; }
    for (int d = 0; d < n && d < 2; ++d) {
        const int r = run_on(d, n);
        if (r != 0) return r;
    }
    std::printf("PASS\n");
    return 0;
}
