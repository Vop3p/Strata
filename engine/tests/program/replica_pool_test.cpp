// tests/program/replica_pool_test.cpp - the hot experts' second copies: loans, refills, late copies (no GPU).
#include "strata/program/replica_pool.hpp"
#include "strata/program/vram_ledger.hpp"

#include <cstdio>
#include <random>
#include <vector>

using strata::program::ReplicaPool;
static int g_fail = 0;
static void check(bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; } }

int main() {
    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int e = 0; e < 8; ++e) for (int l = 2; l < 4; ++l) ranked.push_back({l, e});
    {   // the hottest copy is in the lowest slot; nothing is usable before it is published
        ReplicaPool p(4, 8, 100, 110, ranked);
        check(p.size() == 10 && p.valid() == 0, "size / empty");
        auto f = p.missing(3);
        check(f.size() == 3 && f[0].slot == 100 && f[0].layer == 2 && f[0].expert == 0, "hottest first");
        for (auto& x : p.missing(100)) check(p.publish(x), "publish");
        check(p.valid() == 10 && p.table()[2 * 8 + 0] == 100 && p.table()[0] == -1, "table");
        // a tail loan drops the coldest copies only
        check(p.lend(106, 120) == 4 && p.valid() == 6 && p.table()[2 * 8 + 0] == 100, "tail loan");
        check(p.missing(100).empty(), "a lent slot is not refilled");
        p.give_back(106, 120);
        auto g = p.missing(100);
        check(g.size() == 4 && g[0].slot == 106, "refill after the loan");
        // a loan while the copy runs: the late copy is refused, also after the slot came back
        check(p.lend(106, 107) == 0, "nothing valid to drop");
        check(!p.publish(g[0]), "late copy, slot lent");
        p.give_back(106, 107);
        check(!p.publish(g[0]), "late copy, slot lent and back");
        check(p.publish(g[1]) && p.publish(p.missing(1)[0]), "the others and a fresh fill");
        // overlapping loans: usable only after both are back
        p.lend(100, 105); p.lend(103, 110); p.give_back(100, 105);
        check(p.missing(100).size() == 3, "overlap");
        check(p.lend(0, 100) == 0 && p.lend(110, 200) == 0, "outside the pool");
    }
    {   // against the ledger: random prompt loans; a usable copy is never inside an active loan
        using namespace strata::program::vram_ledger;
        std::mt19937 r(7);
        Card c(64, {}, 1);
        ReplicaPool p(4, 8, 50, 64, ranked);
        std::vector<int> out;
        for (int i = 0; i < 20000; ++i) {
            if (r() % 2 && out.size() < 3) {
                const int id = c.lend_tail("prompt", 1 + r() % 20, 4);
                if (id >= 0) { const Lease& l = c.leases()[(size_t) id]; p.lend(l.lo, l.hi); out.push_back(id); }
            } else if (!out.empty()) {
                const size_t k = r() % out.size();
                const Lease l = c.leases()[(size_t) out[k]];
                c.release(l.id); p.give_back(l.lo, l.hi); out.erase(out.begin() + (long) k);
            }
            for (auto& f : p.missing(r() % 4)) p.publish(f);
            for (int32_t s : p.table())
                for (int id : out) { const Lease& l = c.leases()[(size_t) id]; if (s >= l.lo && s < l.hi) { check(false, "copy inside a loan"); i = 20000; } }
        }
    }
    if (g_fail == 0) std::printf("replica_pool_test: ok\n");
    return g_fail != 0;
}
