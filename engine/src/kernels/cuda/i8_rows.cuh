// 1 to 16 columns times a dense matrix of GGUF rows, the rows read once (native_i8_rows, E1329; decoding: a draft and its verification).
// Lane = one 32-value sub-block, 32 of them side by side in memory, so a wave's loads are contiguous; R output rows a wave.  A sub-block is decoded once into registers (i8_load / i8_pack /
// i8_convert, the tile kernels' decode) and multiplied with every column, 8 columns in registers at a time; a column's codes are loaded once for the R rows.  The next step's weights are
// on their way during the products.  Columns: ggml Q8_1 blocks [column][n_in / 32] {half2 {scale, sum}, 32 codes} as they are.
// (Tried first and slower: lane = output row with the columns in scalar registers - 32 scattered loads a wave, 80-290 GB/s.)
#if defined(__HIPCC__)
namespace {
__device__ __forceinline__ int i8rw_dot(uint32_t a, uint32_t b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4((int) a, (int) b, c, false);
#else
    return ggml_cuda_dp4a((int) a, (int) b, c);
#endif
}
template <int T> __host__ __device__ constexpr bool i8rw_two() { return T == 11 || T == 14 || T == 17 || T == 22 || T == 29; }   // two scales a sub-block

template <int T, int NC, int R>
__global__ void __launch_bounds__(256) i8_rows_kernel(const uint8_t* W, const uint32_t* __restrict__ X, float* __restrict__ out, int nt, int N, int nb, uint32_t row_bytes) {
    constexpr int GW = i8_grid_words(T) > 4 ? i8_grid_words(T) : 0, SG = i8_sign_type(T) ? 512 : 0, GC = NC < 8 ? NC : 8;   // GC: columns in registers at once
    __shared__ __align__(16) uint32_t s_grid[GW > 0 ? GW : 1];
    __shared__ __align__(16) uint32_t s_sg[SG > 0 ? SG : 1];
    const int tid = threadIdx.x, lane = tid & 31, row0 = (blockIdx.x * 8 + (tid >> 5)) * R;
    if constexpr (GW > 0) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < GW; i += 256) s_grid[i] = src[i];
    }
    if constexpr (SG > 0) {
        uint32_t lo = 0, hi = 0, sb = tid;
        if constexpr (T != 21 && T != 22) sb = (tid & 127u) | (((uint32_t) __popc(tid & 127u) & 1u) << 7);
#pragma unroll
        for (int i = 0; i < 4; ++i) { lo |= ((sb >> i) & 1u) ? 0xFFu << (8 * i) : 0u; hi |= ((sb >> (4 + i)) & 1u) ? 0xFFu << (8 * i) : 0u; }
        s_sg[2 * tid] = lo; s_sg[2 * tid + 1] = hi;
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 23 || T == 20) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    __syncthreads();
    if (row0 >= N) return;
    I8P blob = I8_GPTR(W);
    I8Off of[R];
#pragma unroll
    for (int r = 0; r < R; ++r) of[r] = i8_offs<T>((uint32_t) min(row0 + r, N - 1) * row_bytes, lane & 3);
    const int nst = nb / 4;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    uint32_t raw[R][I8NR<T>];
    int st = lane >> 2;
#pragma unroll
    for (int r = 0; r < R; ++r) i8_load<T>(blob, of[r], min(st, nst - 1), raw[r]);
#pragma unroll 1
    for (int s0 = 0; s0 < nst; s0 += 8) {
        const bool ok = st < nst;
        const int sc = ok ? st : nst - 1, ib = 4 * (sc & 1) + (lane & 3), b = 4 * sc + (lane & 3);
        uint32_t q[R][8];
        int m0[R], m1[R];
        float fs[R], n0[R], n1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t w[I8NW<T>];
            float base, minv = 0.0f;
            i8_pack<T>(raw[r], ib, w);
            i8_convert<T>(w, s_grid, (const uint2*) s_sg, kv, q[r], m0[r], m1[r], base, ib, &minv);
            if (!ok) base = minv = 0.0f;
            fs[r] = T == 10 || i8rw_two<T>() ? base : base * (float) m0[r];
            n0[r] = T == 10 ? minv * (float) m0[r] : minv;
            n1[r] = T == 10 ? minv * (float) m1[r] : minv;
        }
        st += 8;
        const int sn = min(st, nst - 1);
#pragma unroll
        for (int r = 0; r < R; ++r) i8_load<T>(blob, of[r], sn, raw[r]);   // the next step's, on its way during the products
#pragma unroll
        for (int g = 0; g < NC; g += GC) {
            uint32_t a[GC][9];
#pragma unroll
            for (int c = 0; c < GC; ++c) {
                const uint32_t* xb = X + ((size_t) (g + c < nt ? g + c : 0) * nb + b) * 9;
#pragma unroll
                for (int k = 0; k < 9; ++k) a[c][k] = xb[k];
            }
#pragma unroll
            for (int c = 0; c < GC; ++c) {
                const float d = i8_half(a[c][0]);
                float t0 = 0.0f, t1 = 0.0f;
                if constexpr (i8_min_type(T)) {
                    int u0 = 0, u1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) { u0 = i8rw_dot(a[c][1 + k], 0x01010101u, u0); u1 = i8rw_dot(a[c][5 + k], 0x01010101u, T == 10 ? u1 : (k == 0 ? 0 : u1)); }
                    if constexpr (T == 10) { t0 = d * (float) u0; t1 = d * (float) u1; } else t0 = d * (float) (u0 + u1);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int ip = 0, jp = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (i8rw_two<T>() && k >= 4) jp = i8rw_dot(a[c][1 + k], q[r][k], jp); else ip = i8rw_dot(a[c][1 + k], q[r][k], ip);
                    }
                    const int v = i8rw_two<T>() ? __mul24(ip, m0[r]) + __mul24(jp, m1[r]) : ip;
                    float y = fmaf((float) v * fs[r], d, acc[r][g + c]);
                    if constexpr (i8_min_type(T)) { y = fmaf(n0[r], t0, y); if constexpr (T == 10) y = fmaf(n1[r], t1, y); }
                    acc[r][g + c] = y;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < N && c < nt) out[(size_t) c * N + row0 + r] = v;
        }
}
template <int T>
void i8_rows_launch(const void* W, const void* x, float* out, int nt, int N, int nb, uint32_t rb, int rows, cudaStream_t s) {
    const auto* w = (const uint8_t*) W; const auto* a = (const uint32_t*) x;
    const dim3 g2((unsigned) ((N + 15) / 16)), g4((unsigned) ((N + 31) / 32));
#define I8RW_GO(NC) do { if (rows >= 4) i8_rows_kernel<T, NC, 4><<<g4, 256, 0, s>>>(w, a, out, nt, N, nb, rb); else i8_rows_kernel<T, NC, 2><<<g2, 256, 0, s>>>(w, a, out, nt, N, nb, rb); } while (0)
    if (nt <= 5) I8RW_GO(5); else if (nt <= 8) I8RW_GO(8); else I8RW_GO(16);
#undef I8RW_GO
}
}  // namespace
#endif
