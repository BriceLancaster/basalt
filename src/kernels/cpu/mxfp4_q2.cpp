// src/kernels/cpu/mxfp4_q2.cpp - MXFP4 gateless experts requantized to Q2_0.
#include "basalt/kernels/cpu/mxfp4_q2.hpp"

#include "basalt/ggml/ggml.h"

#include "basalt/kernels/cpu/q2_q8.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {

uint64_t mxfp4_gateless_bytes(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 32 || n_ff % 32) return 0;
    return (uint64_t) n_ff * ggml_row_size(GGML_TYPE_MXFP4, n_embd) +
           (uint64_t) n_embd * ggml_row_size(GGML_TYPE_MXFP4, n_ff);
}

uint64_t q2_0_gateless_bytes(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 64 || n_ff % 64) return 0;
    return (uint64_t) n_ff * q2_ram_row_bytes(n_embd) + (uint64_t) n_embd * q2_ram_row_bytes(n_ff);
}

void q2_ram_to_float(const uint8_t* row, float* y, int64_t n) {
    for (int64_t i = 0; i < n / 64; ++i) {
        const uint8_t* blk = row + (size_t) i * 20;
        ggml_fp16_t hm, hs;
        std::memcpy(&hm, blk, 2);
        std::memcpy(&hs, blk + 2, 2);
        const float mn = ggml_fp16_to_fp32(hm);
        const float sc = ggml_fp16_to_fp32(hs);
        for (int j = 0; j < 64; ++j) {
            const int q = (blk[4 + j / 4] >> (2 * (j % 4))) & 3;
            y[i * 64 + j] = mn + (float) q * sc;
        }
    }
}

int ram_places_for_budget(uint64_t budget, uint64_t blob, int n_expert, bool spare) {
    if (blob == 0 || n_expert <= 0) return 0;
    const uint64_t places = budget / blob;
    if (places == 0) return 0;
    const uint64_t held = spare && places > 0 ? places - 1 : places;
    return (int) std::min<uint64_t>(held, (uint64_t) n_expert);
}

bool q2_q8_fits(int n) noexcept { return n > 0 && n % 64 == 0 && n <= 16384; }

namespace {

void quantize_row_q2_ram(const float* x, uint8_t* dst, int64_t k) {
    for (int64_t i = 0; i < k / 64; ++i) {
        const float* xb = x + i * 64;
        float mn = xb[0], mx = xb[0];
        for (int j = 1; j < 64; ++j) {
            mn = std::min(mn, xb[j]);
            mx = std::max(mx, xb[j]);
        }
        const float sc = (mx - mn) / 3.f;
        uint8_t* blk = dst + (size_t) i * 20;
        const ggml_fp16_t hm = ggml_fp32_to_fp16(mn);
        const ggml_fp16_t hs = ggml_fp32_to_fp16(sc);
        std::memcpy(blk, &hm, 2);
        std::memcpy(blk + 2, &hs, 2);
        std::memset(blk + 4, 0, 16);
        const float inv = sc > 0.f ? 1.f / sc : 0.f;
        for (int j = 0; j < 64; ++j) {
            int q = (int) std::lrintf((xb[j] - mn) * inv);
            if (q < 0) q = 0;
            if (q > 3) q = 3;
            blk[4 + j / 4] |= (uint8_t) (q << (2 * (j % 4)));
        }
    }
}

}  // namespace

bool mxfp4_to_q2_0_gateless(const uint8_t* src, uint8_t* dst, int64_t n_embd, int64_t n_ff, std::string& err) {
    const uint64_t mx = mxfp4_gateless_bytes(n_embd, n_ff);
    const uint64_t q2 = q2_0_gateless_bytes(n_embd, n_ff);
    if (!src || !dst || mx == 0 || q2 == 0) {
        err = "mxfp4 to q2_0: gateless geometry is not whole blocks";
        return false;
    }
    const auto* mx_tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (!mx_tr || !mx_tr->to_float) {
        err = "mxfp4 to q2_0: missing ggml conversion";
        return false;
    }
    const size_t mx_up = ggml_row_size(GGML_TYPE_MXFP4, n_embd);
    const size_t mx_dn = ggml_row_size(GGML_TYPE_MXFP4, n_ff);
    const size_t q2_up = q2_ram_row_bytes(n_embd);
    const size_t q2_dn = q2_ram_row_bytes(n_ff);
    std::vector<float> row((size_t) std::max(n_embd, n_ff));
    for (int64_t r = 0; r < n_ff; ++r) {
        mx_tr->to_float(src + (size_t) r * mx_up, row.data(), n_embd);
        quantize_row_q2_ram(row.data(), dst + (size_t) r * q2_up, n_embd);
    }
    const uint8_t* mx_down = src + (size_t) n_ff * mx_up;
    uint8_t* q2_down = dst + (size_t) n_ff * q2_up;
    for (int64_t r = 0; r < n_embd; ++r) {
        mx_tr->to_float(mx_down + (size_t) r * mx_dn, row.data(), n_ff);
        quantize_row_q2_ram(row.data(), q2_down + (size_t) r * q2_dn, n_ff);
    }
    return true;
}

void q2_q8_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                int r1) {
    if (nt <= 0 || r0 >= r1 || !q2_q8_fits(n) || w == nullptr || act == nullptr || out == nullptr) return;
    const int nb = n / 64;
    if (row_bytes != (size_t) nb * 20) return;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        for (int t = 0; t < nt; ++t) {
            const uint8_t* aq = (const uint8_t*) act[t];
            float acc = 0.f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t) b * 20;
                ggml_fp16_t hm, hs;
                std::memcpy(&hm, blk, 2);
                std::memcpy(&hs, blk + 2, 2);
                const float mn = ggml_fp16_to_fp32(hm);
                const float sc = ggml_fp16_to_fp32(hs);
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* qb = aq + (size_t) (2 * b + half) * 34;
                    ggml_fp16_t hd;
                    std::memcpy(&hd, qb, 2);
                    const float d = ggml_fp16_to_fp32(hd);
                    const int8_t* qs = (const int8_t*) (qb + 2);
                    int dot = 0, sum = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int q = (blk[4 + (half * 32 + j) / 4] >> (2 * ((half * 32 + j) % 4))) & 3;
                        dot += q * (int) qs[j];
                        sum += (int) qs[j];
                    }
                    acc += d * (sc * (float) dot + mn * (float) sum);
                }
            }
            out[t][r] = acc;
        }
    }
}

}  // namespace basalt::kernels::cpu
