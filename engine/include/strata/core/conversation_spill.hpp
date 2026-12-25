#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).
//
// A layer split's conversation is one file per stage (`conv-N.session`, then `conv-N.s1.session` ...); its index file (persistent
// folder) binds the ordered layer ranges and sizes to this particular write. The index is published last.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// The smallest SSD tier worth opening: under it the tier stays off ("the disk is full").
inline constexpr uint64_t kSpillMinCap = uint64_t(64) << 20;

/// The SSD tier's cap at start from `free_bytes`: `--conversation-spill-mib` (`flag_mib` > 0) or the default, above the floor.
inline uint64_t spill_start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes) {
    if (flag_mib > 0)
        return std::min<uint64_t>((uint64_t) flag_mib << 20, free_bytes > floor_bytes ? free_bytes - floor_bytes : 0);
    return spill_default_budget(free_bytes, floor_bytes);
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
    /// STRATA_SPILL_READ_GAIN: the read side of the same rule.  An entry gives `gain` tokens more than the best start RAM has;
    /// reading its `bytes` back must cost less than re-reading those tokens (a 30-token request once read a 131K conversation,
    /// 1.9 s, to use 13 of its tokens).  The image is read whole, so its cost is all of its bytes, not the gain's share.
    double read_ms(uint64_t bytes) const { return (double) bytes / read_bytes_per_ms; }
    bool read_worth(int64_t gain, uint64_t bytes) const { return gain > 0 && reread_ms(gain) > kMargin * read_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial`, stage `part` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial, size_t part = 0) const {
        return dir_ / ("conv-" + std::to_string(serial) + (part ? ".s" + std::to_string(part) : std::string()) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind. A persistent read keeps a valid entry, even under temporary RAM pressure.
/// A process-local read consumes the entry. A corrupt file is discarded in either mode.
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;                      // the first stage's
        struct Part { int64_t lo, hi; uint64_t bytes; };
        std::vector<Part> layout;                        // empty on the original single-stage path
        uint64_t binding = 0, bytes = 0, index_bytes = 0;
        size_t parts() const { return layout.empty() ? 1 : layout.size(); }
        uint64_t charge() const { return bytes + index_bytes; }
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr,
              const std::function<uint64_t(uint64_t)>& size = {}) {   // `size`: the cap from the bytes the tier already holds (#10986)
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        replaced_ = evicted_ = 0;
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            const size_t n = adopt_locked(*persist, ns_.dir(), false, size ? &size : nullptr);
            if (adopted) *adopted = n;
        }
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    size_t replaced() const { std::lock_guard<std::mutex> lk(mu_); return replaced_; }
    size_t evicted() const { std::lock_guard<std::mutex> lk(mu_); return evicted_; }
    /// At shutdown a slot can hold the completed reply to the prompt still in the main session.
    bool covers(const SavedConversation& image) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
#ifdef STRATA_WITH_LOOP
            if (e.loop_key != image.loop_key) continue;
#endif
            if (e.cvec == image.cvec && conversation_covers(e.live, image.live.ids, image.live.imgs) &&
                preserves(e.live, e.checkpoints, image.checkpoints)) return true;
        }
        return false;
    }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, or the write failed; nothing of this call is then left on the disk.  The file is written outside the
    /// lock, under a budget reserved for it.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& options = {}) {
        if (image.stage_images.size() >= kMaxStages) { error = "too many spill stages"; return false; }
        Entry e;
        e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = image.loop_key;
#endif
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        const size_t parts = 1 + image.stage_images.size();
        auto part = [&](size_t k) -> const SavedConversation& { return k ? image.stage_images[k - 1] : image; };
        for (size_t k = 0; k < parts; ++k) {
            const auto& a = part(k);
            uint64_t bytes = 0;
            if (!session_file_size(a, bytes, error)) return false;
            if (bytes > UINT64_MAX - e.bytes) { error = "spill entry too large"; return false; }
            e.bytes += bytes;
            if (parts == 1) continue;
            if (a.layer_lo != (k ? e.layout.back().hi : 0) || a.layer_hi <= a.layer_lo ||
                (k && (!a.stage_images.empty() || a.geometry != image.geometry || !matches(e, a)))) {
                error = "inconsistent spill stages";
                return false;
            }
            e.layout.push_back({a.layer_lo, a.layer_hi, bytes});
        }
        bool keep;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
            if (next_serial_ == UINT64_MAX) { error = "spill serial exhausted"; return false; }
            e.serial = next_serial_++;
            e.file = ns_.file_for(e.serial);
            keep = ns_.persistent();
        }
        std::string index;
        if (keep || parts > 1) {
            index = encode_index(e, id);
            if (index.size() > kMaxIndex) { error = "spill index too large"; return false; }
            if (keep) e.index_bytes = index.size();
        }
        // Each stage is renamed in place. Allow the existing MiB per file for temporary direct-I/O padding.
        const uint64_t margin = uint64_t(parts) << 20;
        if (e.bytes > UINT64_MAX - e.index_bytes - margin) { error = "spill entry too large"; return false; }
        uint64_t need = e.charge() + margin;
        if (!keep && parts == 1) {
            // The original single-stage estimate already allows a MiB for tables. Avoid charging
            // them twice. Even an unusually large table must fit, including the last aligned write.
            const uint64_t payload = image.bytes();
            if (payload > UINT64_MAX - margin) { error = "spill entry too large"; return false; }
            need = std::max(payload + margin, e.bytes + 4096);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            // Never trade the last complete copy for an in-progress replacement, even under pressure.
            uint64_t protected_bytes = budget_.reserved;
            if (keep) for (const auto& old : entries_)
                if (superseded_by(old, image)) protected_bytes += old.charge();
            // The old entry already occupies space. For its replacement reserve the exact new bytes
            // plus one direct-I/O alignment block (only one stage at a time writes its last block).
            if (protected_bytes != budget_.reserved) need = e.charge() + 4096;
            if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
            if (protected_bytes > budget_.cap - need) { error = "no room for a complete replacement"; return false; }
            while (!budget_.reserve(need)) {
                size_t victim = SIZE_MAX;
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (superseded_by(entries_[i], image)) {
                        if (keep) continue;
                        victim = i;
                        break;
                    }
                    if (victim == SIZE_MAX || entries_[i].used < entries_[victim].used) victim = i;
                }
                if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
                drop_locked(victim);
                ++evicted_;
            }
        }
        bool ok = true;
        try {
            for (size_t k = 0; ok && k < parts; ++k) {
                size_t written = 0;
                ok = session_file_write(ns_.file_for(e.serial, k).string(), part(k), part_id(e, id, k), written, error, options);
                if (ok && written != (parts > 1 ? e.layout[k].bytes : e.bytes)) {
                    error = "spill size changed during capture";
                    ok = false;
                }
            }
            if (ok && keep) ok = session_index_write(meta_path(e.file).string(), index, error, options);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            budget_.finish(need, 0);
            remove_files(e);
            throw;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (!ok) {
            budget_.finish(need, 0);
            remove_files(e);
            return false;
        }
        e.used = ++tick_;
        const uint64_t serial = e.serial;
        try {
            entries_.push_back(std::move(e));
        } catch (...) {
            budget_.finish(need, 0);
            remove_files(e);
            throw;
        }
        budget_.finish(need, entries_.back().charge());
        if (serial_out) *serial_out = serial;
        for (size_t i = entries_.size() - 1; i-- > 0;)
            if (superseded_by(entries_[i], image)) { drop_locked(i); ++replaced_; }
        return true;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }

    /// All stages are read into a private image before publication. Serving passes one set of runtime limits
    /// per additional stage. The default unbounded limits are also used by the CPU-only round-trip tests.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, const std::vector<SessionReadLimits>* later = nullptr) {
        Entry e;
        bool keep;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            keep = ns_.persistent();
            if (keep) {
                e = entries_[i];
                entries_[i].used = ++tick_;
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(e.file), std::filesystem::file_time_type::clock::now(), ec);
            } else {
                e = std::move(entries_[i]);
                budget_.drop(e.charge());
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        if (later && later->size() != e.parts() - 1) {
            error = "wrong number of spill stages";
            if (!keep) remove_files(e);
            return false;
        }
        SavedConversation image;
        bool ok = true;
        // A refusal of the whole group's peak is transient. Keep a persistent entry for a later request.
        if (e.parts() > 1 && limits.admit && !limits.admit(session_read_peak_bytes(e.bytes), error)) {
            if (!keep) remove_files(e);
            return false;
        }
        const SessionReadLimits unbounded;
        SessionStatus status;
        // [claude] E1202 step 0: STRATA_SPILL_TRACE times each part's read; STRATA_SPILL_READ_PAR=1 reads the parts
        // (one file per GPU stage) at the same time, one thread each, instead of one after the other
        static const bool rtrace = [] { const char* v = std::getenv("STRATA_SPILL_TRACE"); return v != nullptr && v[0] == '1'; }();
        static const bool rpar = [] { const char* v = std::getenv("STRATA_SPILL_READ_PAR"); return v != nullptr && v[0] == '1'; }();
        const size_t np = e.parts();
        std::vector<SavedConversation> parts(np);
        std::vector<size_t> got(np, 0);
        std::vector<double> ms(np, 0.0);
        std::vector<std::string> errs(np);
        std::vector<SessionStatus> sts(np);
        std::vector<char> oks(np, 0);
        std::vector<SessionReadTiming> split(np);
        const auto t_all = std::chrono::steady_clock::now();
        auto read_part = [&](size_t k) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto& bound = k == 0 ? limits : (later ? (*later)[k - 1] : unbounded);
            oks[k] = session_file_read(ns_.file_for(serial, k).string(), part_id(e, id, k), parts[k], got[k], errs[k], bound, &sts[k]) ? 1 : 0;
            ms[k] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            split[k] = session_last_read_timing();   // (this thread's: read_part may run on its own thread)
        };
        if (rpar && np > 1) {
            std::vector<std::thread> th;
            for (size_t k = 1; k < np; ++k) th.emplace_back(read_part, k);
            read_part(0);
            for (auto& t : th) t.join();
        } else {
            for (size_t k = 0; k < np; ++k) { read_part(k); if (!oks[k]) break; }
        }
        for (size_t k = 0; k < np; ++k) {
            if (!oks[k]) { ok = false; status = sts[k]; error = errs[k].empty() ? "a part did not read back" : errs[k]; break; }
            SavedConversation& part = parts[k];
            if (!matches(e, part) || (k && part.geometry != image.geometry) ||
                (np > 1 && (got[k] != e.layout[k].bytes || part.layer_lo != e.layout[k].lo ||
                            part.layer_hi != e.layout[k].hi))) {
                error = "session does not match the spill index";
                ok = false;
                break;
            }
            if (k == 0) image = std::move(part);
            else image.stage_images.push_back(std::move(part));
        }
        if (rtrace) {
            std::string each;
            for (size_t k = 0; k < np; ++k) {
                char b[224];
                std::snprintf(b, sizeof b, " part %zu: %zu MiB in %.1f ms (%.2f GB/s; disk %.1f, copy %.1f, hash %.1f, alloc %.1f)%s;", k,
                              got[k] >> 20, ms[k], ms[k] > 0 ? (double) got[k] / ms[k] / 1e6 : 0.0, split[k].disk_ms,
                              split[k].copy_ms, split[k].hash_ms, split[k].alloc_ms, oks[k] ? "" : " FAILED");
                each += b;
            }
            std::fprintf(stderr, "strata spilltrace: read serial %llu, %zu parts%s in %.1f ms:%s\n", (unsigned long long) serial,
                         np, rpar && np > 1 ? " in parallel" : "",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count(), each.c_str());
        }
        if (!keep) remove_files(e);
        else if (!ok && status.error != SessionError::memory) drop_serial(serial);
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
#endif
        SavedConversation image_live;   // (tokens and pictures only)
        image_live.live.ids = ids;
        image_live.live.imgs = imgs;
        image_live.cvec = cvec;
#ifdef STRATA_WITH_LOOP
        image_live.loop_key = loop_key;
#endif
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
            if (!(ns_.persistent() && entries_[i].live.ids == ids && entries_[i].live.imgs == imgs) &&   // (#11200: not extended)
                superseded_by(entries_[i], image_live)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    /// The bytes the persistent folder of `persist` holds in complete entries; 0 when another engine holds it (#10986).
    static uint64_t retained_bytes(const std::filesystem::path& root, const SessionFileIdentity& persist) {
        namespace fs = std::filesystem;
        const fs::path dir = root / spill_detail::persist_name(persist.model);
        std::error_code ec;
        if (fs::is_symlink(dir, ec) || !fs::is_directory(dir, ec)) return 0;
        const spill_detail::LockHandle h = spill_detail::try_lock(dir / ".lock");
        if (h == spill_detail::no_lock()) return 0;
        uint64_t b = 0;
        {
            ConversationSpill probe;
            std::lock_guard<std::mutex> lk(probe.mu_);
            probe.adopt_locked(persist, dir, true);
            b = probe.budget_.used;
            probe.entries_.clear();
        }
        spill_detail::unlock(h);
        return b;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        ns_.close();
    }

private:
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    size_t lru_locked() const {
        size_t b = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[b].used) b = i;
        return b;
    }
    // A slot can extend the parked prompt yet lack its shared root. A sibling can resume at that
    // exact checkpoint only if we keep a copy of it. Compare picture keys along with the tokens.
    static bool preserves(const ConversationCheckpoint& live, const std::vector<ConversationCheckpoint>& chain,
                          const std::vector<ConversationCheckpoint>& previous) {
        for (const auto& c : previous) {
            if (c.ids.empty()) continue;
            auto same = [&](const ConversationCheckpoint& k) { return k.ids == c.ids && k.imgs == c.imgs; };
            if (!same(live) && std::none_of(chain.begin(), chain.end(), same)) return false;
        }
        return true;
    }
    /// `e` is a prefix (equal or shorter) of `image` with the same steering and pictures.
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n == 0 || e.cvec != image.cvec || e.loop_key != image.loop_key || n > image.live.ids.size() ||
#else
        if (n == 0 || e.cvec != image.cvec || n > image.live.ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), image.live.ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : image.live.imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : image.live.imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size() &&
               (!e.index_bytes || preserves(image.live, image.checkpoints, e.checkpoints));
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        if (!c.ids.empty()) b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static constexpr size_t kMaxStages = 64, kMaxIndex = size_t(1) << 28;
    static bool matches(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        if (e.loop_key != image.loop_key) return false;
#endif
        if (e.cvec != image.cvec || e.live.ids != image.live.ids || e.live.imgs != image.live.imgs ||
            e.checkpoints.size() != image.checkpoints.size()) return false;
        for (size_t j = 0; j < e.checkpoints.size(); ++j)
            if (e.checkpoints[j].ids != image.checkpoints[j].ids || e.checkpoints[j].imgs != image.checkpoints[j].imgs)
                return false;
        return true;
    }
    // A valid session from a different group or stage must fail even when its length and prompt match.
    static SessionFileIdentity part_id(const Entry& e, SessionFileIdentity id, size_t k) {
        if (!e.layout.empty()) {
            SessionIdentityBuilder b(id.config);
            b.u64("SPM3", e.binding);
            b.u64("stage", k);
            id.config = b.digest();
        }
        return id;
    }
    static std::string encode_index(Entry& e, const SessionFileIdentity& id) {
        const bool split = !e.layout.empty();
        uint64_t loop = 0;
#ifdef STRATA_WITH_LOOP
        loop = e.loop_key;
#endif
        std::string b = split ? "SPM3" : loop ? "SPM2" : "SPM1";
        if (split) {
            std::random_device rd;
            put_pod(b, (uint32_t) e.parts());
            put_pod(b, (uint64_t(rd()) << 32) | uint64_t(rd()));
            for (const auto& p : e.layout) { put_pod(b, p.lo); put_pod(b, p.hi); put_pod(b, p.bytes); }
        }
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
        if (split || loop) put_pod(b, loop);
        put_pod(b, e.bytes);
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        if (split) {
            e.binding = session_hash64(b.data(), b.size(), e.serial);
            put_pod(b, e.binding);
        }
        return b;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        if (n) std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > (r.b.size() - r.at) / 16) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    static bool decode_index(const std::string& b, Entry& e, const SessionFileIdentity& id, uint64_t cap) {
        if (b.size() < 4 || b.size() > cap) return false;
        const bool split = b.compare(0, 4, "SPM3") == 0, loop = b.compare(0, 4, "SPM2") == 0;
        if (!split && !loop && b.compare(0, 4, "SPM1") != 0) return false;
        Rd r{b, 4};
        e.index_bytes = b.size();
        uint64_t total = 0;
        if (split) {
            if (b.size() < 16) return false;
            std::memcpy(&e.binding, b.data() + b.size() - 8, 8);
            if (e.binding != session_hash64(b.data(), b.size() - 8, e.serial)) return false;
            const auto count = r.pod<uint32_t>();
            if (count < 2 || count > kMaxStages) return false;
            (void) r.pod<uint64_t>();   // nonce in the binding
            for (uint32_t k = 0; k < count; ++k) {
                const auto lo = r.pod<int64_t>(), hi = r.pod<int64_t>();
                const auto n = r.pod<uint64_t>();
                if (r.bad || lo != (k ? e.layout.back().hi : 0) || hi <= lo || !n || n > cap - total) return false;
                total += n;
                e.layout.push_back({lo, hi, n});
            }
        }
        if (r.pod<uint64_t>() != id.model || r.pod<uint64_t>() != id.config) return false;
        const auto cvec = r.pod<uint8_t>();
        if (cvec > 1) return false;
        e.cvec = cvec != 0;
        const auto key = (loop || split) ? r.pod<uint64_t>() : 0;
#ifdef STRATA_WITH_LOOP
        e.loop_key = key;
#else
        if (loop || key) return false;
#endif
        e.bytes = r.pod<uint64_t>();
        if (r.bad || !e.bytes || e.bytes > cap - b.size() || (split && e.bytes != total) ||
            !get_ckpt(r, e.live, e.bytes)) return false;
        const auto nc = r.pod<uint64_t>();
        // Even an empty checkpoint takes 72 bytes in each session and owns several vectors in memory.
        // Bound both before materialising stubs from a small or malformed index.
        const uint64_t smallest = split ? std::min_element(e.layout.begin(), e.layout.end(),
            [](const Entry::Part& x, const Entry::Part& y) { return x.bytes < y.bytes; })->bytes : e.bytes;
        if (r.bad || nc > (b.size() - r.at) / 16 || nc > smallest / 72 ||
            nc > kMaxIndex / sizeof(ConversationCheckpoint)) return false;
        for (uint64_t i = 0; i < nc; ++i) {
            ConversationCheckpoint c;
            if (!get_ckpt(r, c, e.bytes)) return false;
            e.checkpoints.push_back(std::move(c));
        }
        return !r.bad && r.at == b.size() - (split ? 8 : 0);
    }
    /// Only canonical, complete groups in the locked fingerprint folder are indexed. A crash before publication
    /// leaves temporary or orphaned stage files. They cannot authorize a read, even beside a valid serial.
    // `probe`: only lists what `dir` holds (nothing removed or evicted).  `size`: the cap follows from the bytes held (#10986);
    // under kSpillMinCap nothing is removed and the tier stays off.
    size_t adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool probe = false,
                        const std::function<uint64_t(uint64_t)>* size = nullptr) {
        if (probe || size) budget_.cap = UINT64_MAX;
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        if (ec) return 0;
        std::set<fs::path> listed;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            const std::string name = p.stem().string();
            if (name.size() < 6 || name.compare(0, 5, "conv-") != 0) continue;
            uint64_t serial = 0;
            for (size_t i = 5; i < name.size(); ++i) {
                const unsigned digit = unsigned(name[i] - '0');
                if (digit > 9 || serial > (UINT64_MAX - digit) / 10) { serial = 0; break; }
                serial = serial * 10 + digit;
            }
            if (!serial || serial == UINT64_MAX || meta_path(dir / ns_.file_for(serial).filename()) != p) continue;
            Found f;
            f.e.serial = serial;
            f.e.file = dir / ns_.file_for(serial).filename();
            std::string b;
            if (!session_index_read(p.string(), (size_t) std::min<uint64_t>(kMaxIndex, budget_.cap), b) ||
                !decode_index(b, f.e, id, budget_.cap)) continue;
            f.t = fs::last_write_time(p, ec);
            if (ec) continue;
            bool complete = true;
            for (size_t k = 0; k < f.e.parts(); ++k) {
                const auto path = dir / ns_.file_for(serial, k).filename();
                if (!fs::is_regular_file(fs::symlink_status(path, ec)) || ec || fs::hard_link_count(path, ec) != 1 || ec ||
                    fs::file_size(path, ec) != (f.e.layout.empty() ? f.e.bytes : f.e.layout[k].bytes) || ec) {
                    complete = false;
                    break;
                }
            }
            if (!complete) continue;
            listed.insert(p);
            for (size_t k = 0; k < f.e.parts(); ++k) listed.insert(dir / ns_.file_for(serial, k).filename());
            found.push_back(std::move(f));
        }
        if (size) {
            uint64_t held = 0;
            for (const auto& f : found) held += f.e.charge();
            budget_.cap = (*size)(held);
            if (budget_.cap < kSpillMinCap) { budget_.cap = 0; return 0; }
        }
        if (!probe) for (const auto& p : all)
            if (p.filename() != ".lock" && !listed.count(p)) fs::remove(p, ec);
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.used = ++tick_;
            if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
            if (f.e.charge() > budget_.cap) { if (!probe) remove_files(f.e); continue; }
            while (budget_.used > budget_.cap - f.e.charge()) drop_locked(lru_locked());
            budget_.used += f.e.charge();
            entries_.push_back(std::move(f.e));
        }
        return entries_.size();
    }
    /// an entry's index (first: a removed entry is never adopted again) and files
    void remove_files(const Entry& e) const {
        std::error_code ec;
        std::filesystem::remove(meta_path(e.file), ec);
        for (size_t k = 0; k < e.parts(); ++k) std::filesystem::remove(ns_.file_for(e.serial, k), ec);
    }
    void drop_locked(size_t i) {
        remove_files(entries_.at(i));
        budget_.drop(entries_[i].charge());
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    SpillNamespace ns_;
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
    size_t replaced_ = 0, evicted_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_until(lk, deadline, [&] { return queue_.empty() && !busy_; });
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// #9664: until a written image is ready to hand back (take_done) or nothing is left to write.  True: one is ready (already
    /// done ones count, so it returns at once); false: the writer is idle (or stopping) with none - waiting gives nothing back.
    bool wait_done() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !done_.empty() || (queue_.empty() && !busy_) || stop_; });
        return !done_.empty();
    }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

/// The SSD tier's start (generate.cpp and its test): the cap from `avail` free bytes (spill_start_cap), off under kSpillMinCap.
/// A persistent tier counts its own retained files as free space (they are disk it already has): the minimum is checked
/// with them read-only before anything is opened, and again on what open() adopted; under it nothing is removed and the
/// tier stays off.  Another replica's folder is never counted.  Returns the cap (0: off, `why` says why).
inline uint64_t spill_start(ConversationSpill& spill, const std::filesystem::path& root, uint64_t avail, int64_t flag_mib,
                            uint64_t floor_bytes, const SessionFileIdentity* persist, std::string& why,
                            size_t* cleaned = nullptr, size_t* adopted = nullptr) {
    const uint64_t cap = spill_start_cap(avail, flag_mib, floor_bytes);
    const uint64_t retained = persist ? ConversationSpill::retained_bytes(root, *persist) : 0;
    if (spill_start_cap(avail + retained, flag_mib, floor_bytes) < kSpillMinCap) {
        why = retained ? "the disk is full (also counting the " + std::to_string(retained >> 20) + " MiB the tier holds)"
                       : "the disk is full";
        return 0;
    }
    const std::function<uint64_t(uint64_t)> own = [&](uint64_t b) { return spill_start_cap(avail + b, flag_mib, floor_bytes); };
    if (!spill.open(root, cap, why, cleaned, persist, adopted, persist ? own : std::function<uint64_t(uint64_t)>{})) return 0;
    const uint64_t got = spill.budget().cap;
    if (got < kSpillMinCap) {   // (a folder held by another engine, or files changed since the look: its files stay)
        spill.close();
        why = "the disk is full";
        return 0;
    }
    return got;
}

}  // namespace strata::core
