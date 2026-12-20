// [claude] E1263: what a slot session is made of, per stage, at the production geometry - the part that does not
// depend on the cells used (GDN state, buffers, tables) and the K/V pools that a short request touches only in part.
// usage: session_composition <model.gguf> <max_context> <kv_resident> <layer_lo> <layer_hi>
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s model.gguf max_context kv_resident lo hi\n", argv[0]); return 2; }
    strata::GgufFile f(argv[1]);
    strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    int64_t K = 0;
    std::string err;
    if (!strata::core::geometry_from_gguf(f, g, K, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int64_t mc = std::atoll(argv[2]), kvr = std::atoll(argv[3]), lo = std::atoll(argv[4]), hi = std::atoll(argv[5]);
    strata::core::qsa_set_kv_int8(true);
    auto at = [&](int64_t res) {
        strata::core::qsa_set_kv_resident(res);
        return strata::core::session_bytes(g, mc, K, lo, hi, true);
    };
    const uint64_t full = at(kvr);
    std::printf("layers [%lld, %lld): session %.1f MiB at kv_resident %lld (n_layers %lld, qsa interval %lld)\n", (long long) lo,
                (long long) hi, full / 1048576.0, (long long) kvr, (long long) g.n_layers, (long long) g.qsa_interval);
    std::printf("  gdn buffers %.1f MiB, moe buffers %.1f MiB, block buffers %.1f MiB, qsa buffers %.1f MiB\n",
                strata::core::gdn_buffers_bytes(g) / 1048576.0, strata::core::moe_buffers_bytes(g, K) / 1048576.0,
                strata::core::block_buffers_bytes(g) / 1048576.0, strata::core::qsa_buffers_bytes(g, mc) / 1048576.0);
    for (int64_t r : {1024LL, 4096LL, 8192LL, 16384LL, 32768LL})
        std::printf("  kv_resident %6lld: session %.1f MiB\n", (long long) r, at(r) / 1048576.0);
    return 0;
}
