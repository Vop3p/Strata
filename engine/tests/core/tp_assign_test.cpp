// tests/core/tp_assign_test.cpp - tp_assign: every routed expert on exactly one card that has it; optional: a routing
// trace (generate --dump-routing) gives the slower card's share.  usage: tp_assign_test [route.bin copies0 copies1 split]
#include "strata/kernels/tp_assign.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

using strata::kernels::tp_assign;

int main(int argc, char** argv) {
    int fail = 0;
    std::mt19937 r(3);
    for (int it = 0; it < 200000; ++it) {
        const int n = 1 + (int) (r() % 64), E = 1 + (int) (r() % 40);
        std::vector<int32_t> ids((size_t) n), copy((size_t) E);
        for (auto& c : copy) c = r() % 3 ? -1 : 5;
        for (auto& i : ids) i = (int32_t) (r() % (unsigned) E);
        std::vector<uint8_t> h((size_t) n, 9), h2((size_t) n, 7);
        tp_assign(ids.data(), n, copy.data(), 2, 1, h.data());
        tp_assign(ids.data(), n, copy.data(), 2, 1, h2.data());
        if (h != h2) ++fail;
        for (int i = 0; i < n; ++i) {
            if (h[(size_t) i] > 1 || (h[(size_t) i] == 1 && copy[(size_t) ids[(size_t) i]] < 0)) ++fail;
            for (int j = 0; j < i; ++j) if (ids[(size_t) i] == ids[(size_t) j] && h[(size_t) i] != h[(size_t) j]) ++fail;
        }
    }
    std::printf("tp_assign_test: %s\n", fail ? "FAIL" : "ok");
    if (argc < 5) return fail != 0;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    const int32_t* d = (const int32_t*) raw.data();
    const size_t N = raw.size() / 72;   // layer, k = 8, 8 ids, 8 weights
    const int split = std::atoi(argv[4]);
    std::vector<int64_t> cnt(40 * 256, 0);
    for (size_t i = 0; i < N / 2; ++i) for (int j = 0; j < 8; ++j) ++cnt[(size_t) (d[i * 18] * 256 + d[i * 18 + 2 + (size_t) j])];
    std::vector<int32_t> copy(40 * 256, -1);
    for (int c = 0; c < 2; ++c) {   // card c holds copies of the OTHER card's layers
        std::vector<int> p;
        for (int i = 0; i < 40 * 256; ++i) if ((i / 256 < split) == (c == 1)) p.push_back(i);
        std::stable_sort(p.begin(), p.end(), [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
        for (int i = 0; i < std::atoi(argv[2 + c]) && i < (int) p.size(); ++i) copy[(size_t) p[(size_t) i]] = i;
    }
    for (int fixed = 0; fixed <= 2; ++fixed) {
        int64_t tot = 0, slow = 0;
        for (size_t a = N / 2; a < N;) {
            size_t b = a;
            std::vector<int32_t> ids;
            for (; b < N && d[b * 18] == d[a * 18]; ++b) ids.insert(ids.end(), d + b * 18 + 2, d + b * 18 + 10);
            if (b - a <= 5) {
                std::vector<uint8_t> h(ids.size());
                tp_assign(ids.data(), (int) ids.size(), copy.data() + d[a * 18] * 256, fixed, 1, h.data());
                int64_t w[2] = {0, 0};
                for (size_t i = 0; i < ids.size(); ++i) w[h[i]] += 1 + (std::find(ids.begin(), ids.begin() + (long) i, ids[i]) == ids.begin() + (long) i ? fixed : 0);
                tot += w[0] + w[1]; slow += std::max(w[0], w[1]);
            }
            a = b;
        }
        std::printf("  cost %d + rows: slower card %.3f of the expert work\n", fixed, (double) slow / (double) tot);
    }
    return fail != 0;
}
