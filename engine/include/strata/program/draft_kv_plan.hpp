// include/strata/program/draft_kv_plan.hpp - which code computes the draft layer's prompt K/V for a chunk.
//
// One GPU: the prompt path's batched pass (E-9, `Prefill::draft_kv`) tries first and the drafter's own
// per-8-row pass (`MtpDrafter::prefill`) takes what it declines.  A layer split: only the drafter's own pass
// ran, until `STRATA_SPLIT_MTP_BATCH=1` (opt-in) lets the last stage's prompt path try E-9 as well.  The
// drafter's K/V then come from Q8_1 x Q8_0 MMQ instead of its own mmvq, so its drafts can differ a little; the
// target's tokens are decided by the verify window and do not.
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include <cstdlib>

namespace strata::program::draft_kv {

/// `STRATA_SPLIT_MTP_BATCH`'s value: any whole number other than 0 turns it on; unset, empty, `0` and text
/// that is not a number leave it off.
inline bool split_env_on(const char* value) { return value != nullptr && std::atoi(value) != 0; }

/// [claude] E1117: `STRATA_SPLIT_MTP_BATCH=2`: E-9 only for a read that runs alone (no slot decoding beside it); a read
/// on the concurrent path (STRATA_PIPED_CONCURRENT) keeps the drafter's own pass, so the variable no longer turns
/// the concurrent read off.  `1` (and any other number): as before, every read, and no concurrent read.
inline int split_env_mode(const char* value) { return value != nullptr ? std::atoi(value) : 0; }
/// Does this value keep the concurrent read off (the batched K/V frees on the read's thread)?  Mode 2 does not.
/// [claude] E1119: `3`: as 2, and a read on the concurrent path takes E-9 too once its allocations were made before the
/// read (Prefill::reserve_draft_kv, `reserved`); where they could not be, that read keeps the drafter's own pass.
inline bool split_env_blocks_concurrent(int mode) { return mode != 0 && mode != 2 && mode != 3; }
/// Does this chunk try E-9?  `concurrent_read`: the chunk belongs to a read on the concurrent path.
inline bool split_env_allows(int mode, bool concurrent_read, bool reserved = false) {
    if (mode == 0) return false;
    if (!concurrent_read) return true;
    return mode == 3 ? reserved : mode != 2;
}

/// [claude] E1120: set by the DP read's wrap (prefill.cpp, STRATA_DP_MTP_ALL) while it calls the drafter's chunk callback
/// from the OTHER path's thread: E-9 would carve the drafter's stage's scratch region under that stage's chunk in
/// flight, so such a chunk keeps the drafter's own pass (which does not touch the region).
inline thread_local bool tls_foreign_path_chunk = false;

struct Plan {
    bool try_batched = false;      ///< call Prefill::draft_kv for this chunk
    const char* why = nullptr;     ///< when `try_batched` is false only because of a missing prerequisite: what is missing
};

/// `use_mtp`: the engine runs a draft layer. `multi_gpu`: a layer split. `split_env`: split_env_on(...) of the
/// variable. `has_native_embed`: the GGUF-form token embedding table exists (a --native pack): the split's
/// last stage reads it, a single GPU's path can also gather from its own weights.
inline Plan plan(bool use_mtp, bool multi_gpu, bool split_env, bool has_native_embed) {
    Plan p;
    if (!use_mtp) return p;
    if (!multi_gpu) {
        p.try_batched = true;
        return p;
    }
    if (!split_env) return p;   // the default on a split: the drafter's own pass, nothing to say
    if (!has_native_embed) {
        p.why = "the split's last stage has no GGUF-form token embedding table (not --native)";
        return p;
    }
    p.try_batched = true;
    return p;
}

}  // namespace strata::program::draft_kv
