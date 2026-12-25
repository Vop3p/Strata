#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::core {

/// Whether HIP virtual memory (hipMemMap / hipMemUnmap) is enabled for a device and host OS.
/// Explicit STRATA_HIP_VMM=0 disables it everywhere; STRATA_HIP_VMM=1 opts in everywhere.
/// When unset/empty: disabled by default on Windows HIP (WDDM silent corruption on gfx1201) and
/// on Linux gfx103x (RX 6000 / RDNA2, ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884).
inline bool hip_vmm_enabled(const char* gcn_arch, bool linux_host, bool win_host, const char* env) noexcept {
    if (env != nullptr && env[0] != '\0') {
        if (env[0] == '0') return false;
        if (env[0] == '1') return true;
    }
    if (win_host) return false;
    if (linux_host && gcn_arch != nullptr && std::strncmp(gcn_arch, "gfx103", 6) == 0) return false;
    return true;
}

inline bool hip_vmm_enabled_for_arch(const char* gcn_arch, bool linux_host, const char* env) noexcept {
    return hip_vmm_enabled(gcn_arch, linux_host, false, env);
}

/// #7884 / #10938: on Linux HIP (ROCm 7.x), unmapping grown elastic K/V chunks and remapping them back into
/// the expert cache (`hipMemUnmap` -> `hipMemMap` into `xcache`) triggers AMDGPU UTCL2 page faults on the next
/// SDMA or shader write.  Match `q4lite`'s `STRATA_Q4_ELASTIC_KEEP` rule: keep grown K/V chunks mapped by default
/// on Linux HIP (bounded by the longest context served), with `STRATA_Q4_ELASTIC_KEEP=0` restoring hand-back.
inline bool hip_kv_trim_keep_mapped(bool is_hip, bool is_windows, const char* keep_env) noexcept {
    if (!is_hip || is_windows) return false;
    if (keep_env != nullptr && keep_env[0] == '0') return false;
    return true;
}

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.  [claude] E723 (HIP): the device is read
/// at every call - the first caller's device used to be kept, which put a layer split's second card's chunks on the first.
VmmChunk vmm_chunk_new(int dev = -1);   ///< [claude] E730: -1 = the current device
void vmm_chunk_free(VmmChunk h);
/// [claude] E730: every range maps its new chunks readable and writable by EVERY device (default: only the range's own
/// card).  A layer split turns it on when its expert caches are VMM arenas: the prompt path's peer copies (DP, E722
/// stages its buffers in the cache's loan) read and write a cache from the other card.
void vmm_set_access_all(bool on);
/// [claude] E771: placement check (HIP).  E769 OFF_5: ~10 GiB of card 0's cache chunks were made physically on card 1 although
/// the asked device was current at hipMemCreate (vmm_chunk_new) and the handle reports card 0 - intermittent, ~1 start in 330.
/// The free VRAM of every card is read before and after a map_range: when the range's card fell short of what its new chunks
/// need (by over 64 MiB and 1/16) and the other cards lost at least half of the shortfall, the new chunks are freed and made
/// again one at a time, each checked.
/// Fills `out` (up to 16 cards) with each card's free bytes; false when not available (CUDA, or STRATA_VMM_PLACE_CHECK=0).
bool vmm_free_all(long long* out, int* n);
/// true when the drop on `dev` from `before` to `after` shows `bytes` landed elsewhere (see above); prints what it saw
bool vmm_misplaced(int dev, const long long* before, const long long* after, int n, long long bytes, bool quiet);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int device() const { return dev_; }   ///< [claude] E723: the device the range was reserved on (its chunks live there)
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count() * vmm_granularity(); }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    int dev_ = 0;               // [claude] E723: reserve's current device (a layer split has a range per card)
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    long long f0[16], f1[16], c0[16], c1[16];   // [claude] E771: every card's free VRAM before / after (placement check)
    int nf = 0, nc = 0;
    const bool watch = vmm_free_all(f0, &nf);
    std::vector<int64_t> made;   // [claude] E771: the chunks this call made new (not take()n), for the check
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        bool fresh = false;
        if (h == 0) { h = vmm_chunk_new(dev_); fresh = h != 0; }   // [claude] E730: the range's card, whichever device is current
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (fresh && watch) made.push_back(i);
        if (run < 0) run = i;
    }
    if (run >= 0 && !commit_run(run, hi)) return false;
    if (!watch || made.empty() || !vmm_free_all(f1, &nf)) return true;
    const long long bytes = (long long) made.size() * (long long) vmm_granularity();
    if (!vmm_misplaced(dev_, f0, f1, nf, bytes, false)) return true;
    // [claude] E771: some of the new chunks are on another card - free all of them and make them again one at a time
    for (const int64_t i : made) vmm_chunk_free(unmap(i));
    int64_t bad = 0;
    for (const int64_t i : made) {
        VmmChunk h = 0;
        for (int tries = 0; tries < 4 && h == 0; ++tries) {
            if (!vmm_free_all(c0, &nc)) return false;
            h = vmm_chunk_new(dev_);
            if (h == 0) return false;
            if (!map_one(i, h)) { vmm_chunk_free(h); return false; }
            if (!commit_run(i, i + 1)) return false;   // measured after the access is set (the backing may come with it)
            if (!vmm_free_all(c1, &nc)) return false;
            if (vmm_misplaced(dev_, c0, c1, nc, (long long) vmm_granularity(), true)) { ++bad; vmm_chunk_free(unmap(i)); h = 0; }
        }
        if (h == 0) return false;
    }
    // every chunk passed its own check; the whole-range figure is printed for the record only (other allocations or frees
    // since the first reading can move it, so it does not decide)
    const bool whole = vmm_free_all(f1, &nf) && vmm_misplaced(dev_, f0, f1, nf, bytes, true);
    std::fprintf(stderr, "strata: VMM placement: %lld chunk(s) made again on CUDA%d, each checked; %lld landed elsewhere once more "
                 "and were made a third or fourth time%s\n", (long long) made.size(), dev_, (long long) bad,
                 whole ? " (the whole-range reading still looks short - other allocations or frees may have moved it)" : "");
    return true;
}

}  // namespace strata::core
