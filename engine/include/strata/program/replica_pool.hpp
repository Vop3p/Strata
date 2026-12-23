// include/strata/program/replica_pool.hpp - second copies of the other card's hot experts (no GPU).
//
// Tensor-parallel decode on a layer split: every expert stays on its layer's card, and the cache's spare tail slots hold
// COPIES of the other card's hottest experts, so a window's expert work can go to either card.  A copy is the lowest
// class of the card's VRAM accounts: whoever borrows its slot (prompt path, slot session) just takes it.  Dropping one
// costs nothing (the original stays on the owner card) and never changes a result, only which card computes.
//   - the hottest copy sits in the LOWEST slot: loans take the tail, so they take the coldest copies first;
//   - lend() drops the table entries before the borrower writes; the caller uploads the table, then hands the slots over;
//   - after give_back() the copies come back one by one, hottest first; publish() refuses a copy whose slot was lent
//     while it was being filled (`epoch`), so a late copy never names memory that holds something else.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program {

class ReplicaPool {
public:
    struct Fill { int64_t slot = -1; int32_t layer = -1, expert = -1; uint64_t epoch = 0; };

    /// Slots [slot_lo, slot_hi) of the card's cache; `ranked`: the OTHER card's (layer, expert) pairs, hottest first.
    ReplicaPool(int n_layers, int n_expert, int64_t slot_lo, int64_t slot_hi, const std::vector<std::pair<int32_t, int32_t>>& ranked)
        : n_expert_(n_expert), lo_(slot_lo), table_((size_t) n_layers * (size_t) n_expert, -1) {
        const int64_t room = slot_hi > slot_lo ? slot_hi - slot_lo : 0;
        for (const auto& p : ranked) {
            if ((int64_t) s_.size() >= room) break;
            if (p.first < 0 || p.first >= n_layers || p.second < 0 || p.second >= n_expert) continue;
            s_.push_back({p.first, p.second});
        }
    }
    int64_t size() const { return (int64_t) s_.size(); }
    int64_t valid() const { int64_t n = 0; for (const Slot& s : s_) n += s.valid; return n; }
    /// [layer * n_expert + expert] -> the cache slot of a usable copy, or -1.
    const std::vector<int32_t>& table() const { return table_; }

    /// Slots [lo, hi) are borrowed: their copies are gone.  Returns how many table entries changed (0: no upload needed).
    int64_t lend(int64_t lo, int64_t hi) {
        int64_t n = 0;
        each(lo, hi, [&](Slot& s) {
            ++s.lent; ++s.epoch;
            if (s.valid) { s.valid = false; table_[at(s)] = -1; ++n; }
        });
        return n;
    }
    void give_back(int64_t lo, int64_t hi) { each(lo, hi, [](Slot& s) { if (s.lent > 0) --s.lent; }); }
    /// Every loan is over (between a prompt and its reply): the slots are the pool's again, their copies gone.
    void reclaim() { for (Slot& s : s_) s.lent = 0; }
    /// The hottest missing copies whose slot is free, at most `max`.
    std::vector<Fill> missing(int64_t max) const {
        std::vector<Fill> f;
        for (size_t i = 0; i < s_.size() && (int64_t) f.size() < max; ++i)
            if (!s_[i].valid && s_[i].lent == 0) f.push_back({lo_ + (int64_t) i, s_[i].layer, s_[i].expert, s_[i].epoch});
        return f;
    }
    /// The bytes of `f` are in its slot (the copy has finished).  False: the slot was lent meanwhile - not usable.
    bool publish(const Fill& f) {
        const int64_t i = f.slot - lo_;
        if (i < 0 || i >= size()) return false;
        Slot& s = s_[(size_t) i];
        if (s.lent != 0 || s.epoch != f.epoch || s.layer != f.layer || s.expert != f.expert) return false;
        s.valid = true;
        table_[at(s)] = (int32_t) f.slot;
        return true;
    }

private:
    struct Slot { int32_t layer, expert; bool valid = false; int lent = 0; uint64_t epoch = 0; };
    size_t at(const Slot& s) const { return (size_t) s.layer * (size_t) n_expert_ + (size_t) s.expert; }
    template <class F> void each(int64_t lo, int64_t hi, F f) {
        const int64_t a = lo > lo_ ? lo - lo_ : 0, b = hi - lo_ < size() ? hi - lo_ : size();
        for (int64_t i = a; i < b; ++i) f(s_[(size_t) i]);
    }
    int n_expert_;
    int64_t lo_;
    std::vector<Slot> s_;
    std::vector<int32_t> table_;
};

}  // namespace strata::program
