// include/strata/kernels/tp_exchange.hpp - the cross-card exchange of the tensor-parallel decode (core/tp.hpp).
#pragma once

#include <cstdint>

namespace strata::kernels {

// ---- TENSOR PARALLEL (docs/STRATA_TP_DESIGN_20261022.txt): two cards run every layer at half the heads and exchange
// their partial sums through coherent pinned host memory, inside the window graph.  A card's exchange `k` of the window
// waits for flag >= *epoch + k, where `epoch` is a DEVICE word tp_window_begin filled from the host's per-window value:
// a captured graph then never repeats a flag value, so no flag needs a reset between windows.
/// The window's first TP node: epoch_d <- *epoch_h (mapped host memory), *cnt <- 0.
void tp_window_begin(uint32_t* epoch_d, unsigned* cnt, const uint32_t* epoch_h, void* stream);
/// Exchange `k` (1, 2, ...) of the window over the `n` floats at `mine` (a multiple of 4).  mode 0, the all-reduce: the
/// floats are stored into `peer_inbox`, `peer_flag` is raised to epoch + k once every block has stored (`cnt` counts
/// the blocks of this card's publishing exchanges: `pub` is the sum of tp_exchange_blocks over them, this one's included -
/// sends of different sizes in one window, e.g. the head split's q8_1 image and picks), the kernel waits for
/// `my_flag` >= epoch + k and writes mine = partial(rank 0) + partial(rank 1), the same order on both cards.  mode 1
/// (send): the store and the flag only.  mode 2 (receive): the wait, then mine <- my_inbox.
/// The grid tp_exchange launches for n floats (a send's share of the publish count).
int tp_exchange_blocks(int64_t n);
void tp_exchange(float* mine, float* peer_inbox, const float* my_inbox, uint32_t* peer_flag, const uint32_t* my_flag,
                 const uint32_t* epoch_d, uint32_t k, uint32_t pub, unsigned* cnt, int64_t n, int rank, int mode,
                 void* stream, bool vram = false);
/// Spin until *flag >= *epoch_d + k (a mapped host flag the host raises: the TP PLE rows, gathered once for both cards).
void tp_wait_epoch(const uint32_t* flag, const uint32_t* epoch_d, uint32_t k, void* stream);

/// One layer's expert assignment (tp_assign.hpp's rule, costs 1 + rows) as this card's residency row: res[e] for every
/// routed expert e = its slot in THIS card's cache when this card computes it, else -1 (resident_plan's partial plan
/// reads it).  `helper`: this card is not the layer's owner.  `own` / `copy`: the layer's rows of the two tables both
/// cards hold (the owner's slot; the helper's slot of the copy, -1: none).  An expert nobody holds sets *plan_err
/// (mapped).  n <= kTpAssignMax.
inline constexpr int kTpAssignMax = 128;
void tp_assign_res(const int32_t* ids, int n, const int32_t* own, const int32_t* copy, bool helper, int32_t* res,
                   uint32_t* plan_err, void* stream, int bias = 0);

}  // namespace strata::kernels
