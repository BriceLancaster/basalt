// src/kernels/cpu/q2_q8_avx2.cpp - Q2_0 rows against Q8_0 activations, AVX2.
#include "basalt/kernels/cpu/q2_q8.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {
namespace {

inline float h2f(ggml_half h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline __m256i unpack32(const uint8_t* codes8) {
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) codes8));
    const __m256i a = _mm256_or_si256(b, _mm256_slli_epi32(b, 12));
    const __m256i even = _mm256_and_si256(a, _mm256_set1_epi32(0x00030003));
    const __m256i odd = _mm256_and_si256(_mm256_slli_epi32(a, 6), _mm256_set1_epi32(0x03000300));
    return _mm256_or_si256(even, odd);
}

inline int hsum_epi32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1))));
}

inline int sum_i8(const int8_t* q) {
    int s = 0;
    for (int i = 0; i < 32; ++i) s += q[i];
    return s;
}

inline float half_dot(const uint8_t* codes8, const block_q8_0& y) {
    const __m256i c = unpack32(codes8);
    const __m256i a = _mm256_loadu_si256((const __m256i*) y.qs);
    const __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(c, a), _mm256_set1_epi16(1));
    return h2f(y.d) * (float) (hsum_epi32(prod) - sum_i8(y.qs));
}

template <int NT>
void rows_nt(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const int nb = n / 64;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        float acc[NT] = {};
        for (int b = 0; b < nb; ++b) {
            const int bb = (int) (row_bytes / (size_t) nb);
            const uint8_t* blk = row + (size_t) b * (size_t) bb;
            const bool asym = bb == 20;
            ggml_half h0, h1;
            std::memcpy(&h0, blk, 2);
            std::memcpy(&h1, blk + (asym ? 2 : 0), 2);
            const float wmin = asym ? h2f(h0) : 0.f;
            const float dw = asym ? h2f(h1) : h2f(h0);
            const uint8_t* codes = blk + (asym ? 4 : 2);
            for (int t = 0; t < NT; ++t) {
                const block_q8_0* y = (const block_q8_0*) act[t];
                if (!asym) {
                    acc[t] += dw * (half_dot(codes, y[2 * b]) + half_dot(codes + 8, y[2 * b + 1]));
                } else {
                    auto half = [&](const uint8_t* c8, const block_q8_0& q) {
                        const __m256i c = unpack32(c8);
                        const __m256i a = _mm256_loadu_si256((const __m256i*) q.qs);
                        const __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(c, a), _mm256_set1_epi16(1));
                        return h2f(q.d) * (dw * (float) hsum_epi32(prod) + wmin * (float) sum_i8(q.qs));
                    };
                    acc[t] += half(codes, y[2 * b]) + half(codes + 8, y[2 * b + 1]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = acc[t];
    }
}

}  // namespace

void q2_q8_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || !q2_q8_fits(n)) return;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        switch (k) {
            case 1: rows_nt<1>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 2: rows_nt<2>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            case 3: rows_nt<3>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
            default: rows_nt<4>(w, row_bytes, n, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
