// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#if defined(STRATA_USE_HIP)
// AMD: the CUDA driver VMM API is not available. By default HIP builds use ncx_elastic_hip.hpp (ElasticBuf, NCX_ELASTIC_KV=1): the K/V follows
// the context, but the expert pool keeps its start size, so the K/V's whole range is held back from the pool.
// NCX_ELASTIC_POOL=1 (opt-in, also with --layer-split) turns on the two arenas below instead: the same interface as the CUDA ones, on
// hipMemAddressReserve / hipMemCreate / hipMemMap. The pool takes the card at start and gives tail slots to the K/V as the context grows.
// After a map that follows an unmap the GPU TLB is flushed the way #11835 (abenzerps) does it for ElasticBuf: one hipMalloc + hipFree larger
// than the runtime's 2 MiB block cache, so the call reaches the driver (amdgpu before 7.3.8 with a large BAR keeps stale entries, #9409).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ncx_elastic_hip.hpp"

namespace ncx {

namespace hipvmm {
// NCX_VMM_FLUSH: 2 (default) flushes right after every batch of unmaps and again after a remap, 1 only after a remap, 0 never (debug)
inline int flush_mode() {
    static const int m = [] { const char* v = std::getenv("NCX_VMM_FLUSH"); return v ? std::atoi(v) : 2; }();
    return m;
}
inline bool flush_tlb() {
    if (flush_mode() <= 0) return true;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)4 << 20) != hipSuccess) { (void)hipGetLastError(); return false; }
    return hipFree(p) == hipSuccess;
}
inline bool map_chunk(uint8_t* at, size_t bytes, const hipMemAllocationProp& prop, hipMemGenericAllocationHandle_t* out) {
    hipMemGenericAllocationHandle_t h = nullptr;
    if (hipMemCreate(&h, bytes, &prop, 0) != hipSuccess) { (void)hipGetLastError(); return false; }
    if (hipMemMap(at, bytes, 0, h, 0) != hipSuccess) { (void)hipGetLastError(); hipMemRelease(h); return false; }
    hipMemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    if (hipMemSetAccess(at, bytes, &acc, 1) != hipSuccess) { (void)hipGetLastError(); hipMemUnmap(at, bytes); hipMemRelease(h); return false; }
    *out = h;
    return true;
}
inline hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}
// amdgpu can move a mapped chunk to system memory when the card is full and leave the GPU page table pointing at the old place (the chunk then reads
// another buffer's data, and a write to it lands in that buffer). Unmapping and mapping the chunk again with its own handle brings it back; the
// contents stay with the handle. Returns false when a chunk could not be mapped again.
inline bool remap_chunks(uint8_t* va, size_t chunk, const std::vector<hipMemGenericAllocationHandle_t>& h, const hipMemAllocationProp& prop) {
    if (h.empty()) return true;
    for (size_t i = 0; i < h.size(); ++i) hipMemUnmap(va + i * chunk, chunk);
    flush_tlb();
    hipMemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = hipMemAccessFlagsProtReadWrite;
    bool ok = true;
    for (size_t i = 0; i < h.size(); ++i) {
        if (hipMemMap(va + i * chunk, chunk, 0, h[i], 0) != hipSuccess) { (void)hipGetLastError(); ok = false; continue; }
        if (hipMemSetAccess(va + i * chunk, chunk, &acc, 1) != hipSuccess) { (void)hipGetLastError(); ok = false; }
    }
    return flush_tlb() && ok;
}
}  // namespace hipvmm

class KvArena {
public:
    struct Region {
        uint8_t* va = nullptr;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        std::vector<hipMemGenericAllocationHandle_t> h;  // one handle per mapped chunk
    };

    // the calling thread's current device must be `dev`
    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        prop_ = hipvmm::device_prop(dev);
        size_t gran = 0;
        if (!ElasticBuf::supported(dev)) return false;
        if (hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0 || chunk_ % gran != 0) return false;
        ok_ = true;
        return true;
    }
    size_t granule() const { return ok_ ? chunk_ : 0; }

    void* add(size_t bytes_per_token) {
        if (!ok_) return nullptr;
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, r.reserved, chunk_, nullptr, 0) != hipSuccess) { (void)hipGetLastError(); return nullptr; }
        r.va = static_cast<uint8_t*>(p);
        regions_.push_back(r);
        return p;
    }

    bool ensure(size_t tokens) {
        bool mapped_any = false;
        for (auto& r : regions_) {
            const size_t need = need_chunks(r, tokens);
            while (r.h.size() < need) {
                hipMemGenericAllocationHandle_t h = nullptr;
                if (!hipvmm::map_chunk(r.va + r.h.size() * chunk_, chunk_, prop_, &h)) { finish(mapped_any); return false; }
                r.h.push_back(h);
                mapped_any = true;
            }
        }
        return finish(mapped_any);
    }

    void shrink(size_t tokens) {
        bool any = false;
        for (auto& r : regions_) {
            const size_t keep = tokens == 0 ? 0 : need_chunks(r, tokens);
            while (r.h.size() > keep) {
                hipMemUnmap(r.va + (r.h.size() - 1) * chunk_, chunk_);
                hipMemRelease(r.h.back());
                r.h.pop_back();
                unmapped_ = true;
                any = true;
            }
        }
        // amdgpu keeps the old translation of an unmapped range until the next flush: flush before those pages are handed out again
        if (any && hipvmm::flush_mode() >= 2 && !hipvmm::flush_tlb()) std::fprintf(stderr, "[ncx] elastic KV: the TLB flush after an unmap failed\n");
    }

    // see hipvmm::remap_chunks; returns the number of chunks, -1 on failure
    long remap_all() {
        long n = 0;
        bool ok = true;
        for (auto& r : regions_) { ok = hipvmm::remap_chunks(r.va, chunk_, r.h, prop_) && ok; n += (long)r.h.size(); }
        return ok ? n : -1;
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.h.size() * chunk_;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += need_chunks(r, tokens) * chunk_;
        return t;
    }
    size_t bytes_needed(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) {
            const size_t need = need_chunks(r, tokens);
            if (need > r.h.size()) t += (need - r.h.size()) * chunk_;
        }
        return t;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + chunk_ - 1) / chunk_ * chunk_; }
    // The attention and indexer kernels read whole tiles past the last valid row (masked): keep a margin of rows mapped, as kv_ensure() does
    // for ElasticBuf (4096-row rounding + 8192), never past the reserved range.
    size_t need_chunks(const Region& r, size_t tokens) const {
        const size_t rows = std::min(max_tokens_, (tokens + 4095) / 4096 * 4096 + 8192);
        return std::min(r.reserved, round_up(rows * r.bytes_per_token)) / chunk_;
    }
    bool finish(bool mapped_any) {
        if (mapped_any && unmapped_ && !hipvmm::flush_tlb()) {
            std::fprintf(stderr, "[ncx] elastic KV: the TLB flush after a remap failed\n");
            return false;
        }
        return true;
    }
    int dev_ = 0;
    bool ok_ = false, unmapped_ = false;
    size_t max_tokens_ = 0;
    const size_t chunk_ = ElasticBuf::chunk_size();  // 2 MiB, NCX_EKV_CHUNK overrides
    hipMemAllocationProp prop_ = {};
    std::vector<Region> regions_;
};

class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        prop_ = hipvmm::device_prop(dev);
        size_t gran = 0;
        if (bytes == 0 || !ElasticBuf::supported(dev)) return false;
        if (hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0) return false;
        gran_ = gran;
        chunk_ = (std::max(gran, chunk_hint) + gran - 1) / gran * gran;
        reserved_ = (bytes + chunk_ - 1) / chunk_ * chunk_;
        void* p = nullptr;
        if (hipMemAddressReserve(&p, reserved_, chunk_, nullptr, 0) != hipSuccess) { (void)hipGetLastError(); reserved_ = 0; return false; }
        va_ = static_cast<uint8_t*>(p);
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return va_; }
    size_t mapped_bytes() const { return h_.size() * chunk_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }
    size_t chunk() const { return chunk_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const size_t keep = (keep_bytes + chunk_ - 1) / chunk_;
        size_t freed = 0;
        while (h_.size() > keep) {
            hipMemUnmap(va_ + (h_.size() - 1) * chunk_, chunk_);
            hipMemRelease(h_.back());
            h_.pop_back();
            freed += chunk_;
            unmapped_ = true;
        }
        if (freed && hipvmm::flush_mode() >= 2 && !hipvmm::flush_tlb()) std::fprintf(stderr, "[ncx] elastic pool: the TLB flush after an unmap failed\n");
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const size_t target = std::min(reserved_, (target_bytes + chunk_ - 1) / chunk_ * chunk_) / chunk_;
        bool mapped_any = false;
        while (h_.size() < target) {
            hipMemGenericAllocationHandle_t h = nullptr;
            if (!hipvmm::map_chunk(va_ + h_.size() * chunk_, chunk_, prop_, &h)) break;
            h_.push_back(h);
            mapped_any = true;
        }
        if (mapped_any && unmapped_ && !hipvmm::flush_tlb()) {
            // never hand out a remapped chunk whose TLB entries may be stale
            std::fprintf(stderr, "[ncx] elastic pool: the TLB flush after a remap failed\n");
            std::exit(2);
        }
        return mapped_bytes();
    }

    long remap_all() { return !va_ ? 0 : hipvmm::remap_chunks(va_, chunk_, h_, prop_) ? (long)h_.size() : -1; }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        hipMemAddressFree(va_, reserved_);
        va_ = nullptr;
        reserved_ = 0;
    }

private:
    int dev_ = 0;
    bool unmapped_ = false;
    uint8_t* va_ = nullptr;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0;
    hipMemAllocationProp prop_ = {};
    std::vector<hipMemGenericAllocationHandle_t> h_;
};
}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory
    bool ensure(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            // grow in steps of one granule (2 MiB) initially so 8-12 GB cards do not over-map 192 MiB at 4K context,
            // then 4 MiB steps once mapped to keep driver calls low at long context
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            const size_t add = target - r.mapped;
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
            if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target;
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    long remap_all() { return 0; }  // HIP only (amdgpu)
    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // bytes the arena needs for `tokens` tokens (what ensure(tokens) would have mapped)
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    // additional bytes ensure(tokens) must map across regions (0 when every region already covers `tokens` rows).
    // Checking per region prevents skipping ensure() when one region overshot due to the 4 MiB growth step while another needs growth.
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            const size_t target = round_up(std::min(r.reserved, std::max<size_t>(need, r.mapped + step)));
            total += target - r.mapped;
        }
        return total;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps so tail hot slots can be unmapped to feed elastic KV
// growth at 128K-512K-1M context without OOM, then re-mapped on reset().
class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    long remap_all() { return 0; }  // HIP only (amdgpu)
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }
    size_t chunk() const { return chunk_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) break;
            if (a.map(va_ + mapped_, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); break; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(va_ + mapped_, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(va_ + mapped_, add);
                a.release(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.free_va(va_, reserved_);
        va_ = 0;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP
