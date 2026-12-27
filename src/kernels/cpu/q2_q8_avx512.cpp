// src/kernels/cpu/q2_q8_avx512.cpp - Q2_0 rows against Q8_0 activations, AVX-512 VBMI + VNNI.
#include "basalt/kernels/cpu/q2_q8.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

inline float h2f(ggml_half h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline __m512i unpack64(const uint8_t* codes) {
    const __m128i packed = _mm_loadu_si128((const __m128i*) codes);
    const __m512i lanes = _mm512_cvtepu16_epi64(packed);
    const __m512i ctrl = _mm512_set1_epi64((long long) 0x0E0C0A0806040200ULL);
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), _mm512_set1_epi8(3));
}

inline __m512i sum4_i8(__m512i a) {
    const __m512i lo = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(a));
    const __m512i hi = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(a, 1));
    const __m512i plo = _mm512_madd_epi16(lo, _mm512_set1_epi16(1));
    const __m512i phi = _mm512_madd_epi16(hi, _mm512_set1_epi16(1));
    const __m512i slo = _mm512_add_epi32(plo, _mm512_srli_epi64(plo, 32));
    const __m512i shi = _mm512_add_epi32(phi, _mm512_srli_epi64(phi, 32));
    const __m512i elo = _mm512_maskz_compress_epi32(0x5555, slo);
    const __m512i ehi = _mm512_maskz_compress_epi32(0x5555, shi);
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_castsi512_si256(elo)), _mm512_castsi512_si256(ehi), 1);
}

inline __m512 scale8(float d0, float d1) {
    return _mm512_set_ps(d1, d1, d1, d1, d1, d1, d1, d1, d0, d0, d0, d0, d0, d0, d0, d0);
}

struct Planar {
    alignas(64) int8_t q[kMaxT][kMaxN];
    float d[kMaxT][kMaxN / 32];
    int sum[kMaxT][kMaxN / 32];
};

void prepare(const void* const* act, int nt, int n, Planar& p) {
    const int nb = n / 32;
    for (int t = 0; t < nt; ++t) {
        const block_q8_0* y = (const block_q8_0*) act[t];
        for (int b = 0; b < nb; ++b) {
            std::memcpy(p.q[t] + b * 32, y[b].qs, 32);
            p.d[t][b] = h2f(y[b].d);
            int s = 0;
            for (int i = 0; i < 32; ++i) s += y[b].qs[i];
            p.sum[t][b] = s;
        }
    }
}

template <int NT>
void rows_nt(const uint8_t* w, size_t row_bytes, int n, const Planar& p, float* const* out, int r0, int r1) {
    const int nb = n / 64;
    const int bb = (int) (row_bytes / (size_t) nb);
    const bool asym = bb == 20;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t) b * (size_t) bb;
            if (b + 1 < nb) _mm_prefetch((const char*) (blk + bb), _MM_HINT_T0);
            ggml_half h0, h1;
            std::memcpy(&h0, blk, 2);
            std::memcpy(&h1, blk + (asym ? 2 : 0), 2);
            const float wmin = asym ? h2f(h0) : 0.f;
            const float dw = asym ? h2f(h1) : h2f(h0);
            const __m512i codes = unpack64(blk + (asym ? 4 : 2));
            for (int t = 0; t < NT; ++t) {
                const __m512i acts = _mm512_loadu_si512((const void*) (p.q[t] + b * 64));
                const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), codes, acts);
                const __m512 sd = _mm512_mul_ps(_mm512_set1_ps(dw), scale8(p.d[t][2 * b], p.d[t][2 * b + 1]));
                if (!asym) {
                    const __m512i asum = sum4_i8(acts);
                    acc[t] = _mm512_fmadd_ps(sd, _mm512_cvtepi32_ps(_mm512_sub_epi32(dot, asum)), acc[t]);
                } else {
                    acc[t] = _mm512_fmadd_ps(sd, _mm512_cvtepi32_ps(dot), acc[t]);
                    const float corr = wmin * (p.d[t][2 * b] * (float) p.sum[t][2 * b] +
                                               p.d[t][2 * b + 1] * (float) p.sum[t][2 * b + 1]);
                    acc[t] = _mm512_add_ps(acc[t], _mm512_set1_ps(corr / 16.f));
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]);
    }
}

}  // namespace

void q2_q8_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || !q2_q8_fits(n) || nt > kMaxT) return;
    thread_local Planar planar;
    prepare(act, nt, n, planar);
    switch (nt) {
        case 1: rows_nt<1>(w, row_bytes, n, planar, out, r0, r1); break;
        case 2: rows_nt<2>(w, row_bytes, n, planar, out, r0, r1); break;
        case 3: rows_nt<3>(w, row_bytes, n, planar, out, r0, r1); break;
        case 4: rows_nt<4>(w, row_bytes, n, planar, out, r0, r1); break;
        case 5: rows_nt<5>(w, row_bytes, n, planar, out, r0, r1); break;
        case 6: rows_nt<6>(w, row_bytes, n, planar, out, r0, r1); break;
        case 7: rows_nt<7>(w, row_bytes, n, planar, out, r0, r1); break;
        default: rows_nt<8>(w, row_bytes, n, planar, out, r0, r1); break;
    }
}

}  // namespace basalt::kernels::cpu
