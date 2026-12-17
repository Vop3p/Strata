// src/program/draft_kv_plan_test.cpp - which path computes the draft layer's prompt K/V (header-only, CPU).
//
//   1. STRATA_SPLIT_MTP_BATCH: unset, empty, 0 and text that is not a number are off; any other whole number is on;
//   2. one GPU: the batched pass is tried whatever the variable says (the default before this change);
//   3. a layer split: the default stays the drafter's own pass, silently; with the variable on the batched pass is
//      tried, unless the pack has no GGUF-form token table, which is reported instead;
//   4. no draft layer: nothing is tried and nothing is said.
#include "strata/program/draft_kv_plan.hpp"

#include <cstdio>
#include <initializer_list>

namespace dkv = strata::program::draft_kv;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("draft_kv_plan_test\n");
    check(!dkv::split_env_on(nullptr), "unset is off");
    check(!dkv::split_env_on(""), "empty is off");
    check(!dkv::split_env_on("0"), "0 is off");
    check(!dkv::split_env_on("off"), "text that is not a number is off");
    check(dkv::split_env_on("1"), "1 is on");
    check(dkv::split_env_on("2"), "any other whole number is on");
    // [claude] E1117: mode 2
    check(dkv::split_env_mode(nullptr) == 0 && dkv::split_env_mode("1") == 1 && dkv::split_env_mode("2") == 2, "the mode is the number");
    check(dkv::split_env_blocks_concurrent(1) && !dkv::split_env_blocks_concurrent(2) && !dkv::split_env_blocks_concurrent(0), "only mode 2 leaves the concurrent read on");
    check(dkv::split_env_allows(1, true) && dkv::split_env_allows(1, false), "mode 1: every read");
    check(dkv::split_env_allows(2, false) && !dkv::split_env_allows(2, true), "mode 2: not the concurrent read's chunks");
    check(!dkv::split_env_allows(0, false), "off is off");

    for (const bool env : {false, true})
        for (const bool native : {false, true}) {
            const dkv::Plan p = dkv::plan(true, false, env, native);
            check(p.try_batched && p.why == nullptr, "one GPU: the batched pass is tried, nothing is reported");
        }

    {
        const dkv::Plan p = dkv::plan(true, true, false, true);
        check(!p.try_batched && p.why == nullptr, "split, variable off: the drafter's own pass, silently");
    }
    {
        const dkv::Plan p = dkv::plan(true, true, false, false);
        check(!p.try_batched && p.why == nullptr, "split, variable off, no token table: still silent");
    }
    {
        const dkv::Plan p = dkv::plan(true, true, true, true);
        check(p.try_batched && p.why == nullptr, "split, variable on: the batched pass is tried on the last stage");
    }
    {
        const dkv::Plan p = dkv::plan(true, true, true, false);
        check(!p.try_batched && p.why != nullptr, "split, variable on, no token table: declined with a reason");
    }
    for (const bool multi : {false, true})
        for (const bool env : {false, true}) {
            const dkv::Plan p = dkv::plan(false, multi, env, true);
            check(!p.try_batched && p.why == nullptr, "no draft layer: nothing tried, nothing said");
        }

    // [claude] E1119: mode 3 = mode 2 + a concurrent read takes E-9 once its allocations were reserved
    check(!dkv::split_env_blocks_concurrent(3), "mode 3 keeps the concurrent read");
    check(dkv::split_env_blocks_concurrent(1), "mode 1 still turns the concurrent read off");
    check(dkv::split_env_allows(3, false), "mode 3, a read alone: E-9");
    check(dkv::split_env_allows(3, true, true), "mode 3, concurrent read, reserved: E-9");
    check(!dkv::split_env_allows(3, true, false), "mode 3, concurrent read, not reserved: the drafter's own pass");
    check(!dkv::split_env_allows(2, true, true), "mode 2, concurrent read: never E-9");
    check(dkv::split_env_allows(1, true, false), "mode 1: every chunk");
    check(!dkv::split_env_allows(0, false, true), "off: never");

    std::printf(g_fail == 0 ? "draft_kv_plan_test: all ok\n" : "draft_kv_plan_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
