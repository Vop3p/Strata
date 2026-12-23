// tests/core/tp_geometry_test.cpp - the two cards' half geometries add up to the model's (no GPU).
#include "strata/core/tp.hpp"

#include <cstdio>

int main() {
    using namespace strata::core;
    const ModelGeometry g = kCompiledGeometry;   // (ModelGeometry{} is the Flash-Next shape in every build)
    ModelGeometry h[2];
    std::string err;
    for (int r = 0; r < 2; ++r)
        if (!tp_geometry(g, r, 2, h[r], err)) { std::fprintf(stderr, "FAIL: rank %d: %s\n", r, err.c_str()); return 1; }
    const bool ok = h[0].ssm_k_heads + h[1].ssm_k_heads == g.ssm_k_heads && h[0].ssm_v_heads + h[1].ssm_v_heads == g.ssm_v_heads &&
                    h[0].n_head + h[1].n_head == g.n_head && h[0].n_head_kv + h[1].n_head_kv == g.n_head_kv &&
                    h[0].ssm_conv_channels + h[1].ssm_conv_channels == g.ssm_conv_channels && h[0].n_layers == g.n_layers &&
                    h[0].n_embd == g.n_embd && h[0].n_head / h[0].n_head_kv == g.n_head / g.n_head_kv;
    std::printf("tp_geometry_test: %s (k %lld v %lld heads %lld kv %lld a card)\n", ok ? "ok" : "FAIL", (long long) h[0].ssm_k_heads,
                (long long) h[0].ssm_v_heads, (long long) h[0].n_head, (long long) h[0].n_head_kv);
    return ok ? 0 : 1;
}
