// src/kernels/cpu/mxfp4_q2.cpp - MXFP4 gateless experts requantized to Q2_0.
#include "basalt/kernels/cpu/mxfp4_q2.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <vector>

namespace basalt::kernels::cpu {

uint64_t mxfp4_gateless_bytes(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 32 || n_ff % 32) return 0;
    return (uint64_t) n_ff * ggml_row_size(GGML_TYPE_MXFP4, n_embd) +
           (uint64_t) n_embd * ggml_row_size(GGML_TYPE_MXFP4, n_ff);
}

uint64_t q2_0_gateless_bytes(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 64 || n_ff % 64) return 0;
    return (uint64_t) n_ff * ggml_row_size(GGML_TYPE_Q2_0, n_embd) +
           (uint64_t) n_embd * ggml_row_size(GGML_TYPE_Q2_0, n_ff);
}

int ram_places_for_budget(uint64_t budget, uint64_t blob, int n_expert, bool spare) {
    if (blob == 0 || n_expert <= 0) return 0;
    const uint64_t places = budget / blob;
    if (places == 0) return 0;
    const uint64_t held = spare && places > 0 ? places - 1 : places;
    return (int) std::min<uint64_t>(held, (uint64_t) n_expert);
}

bool mxfp4_to_q2_0_gateless(const uint8_t* src, uint8_t* dst, int64_t n_embd, int64_t n_ff, std::string& err) {
    const uint64_t mx = mxfp4_gateless_bytes(n_embd, n_ff);
    const uint64_t q2 = q2_0_gateless_bytes(n_embd, n_ff);
    if (!src || !dst || mx == 0 || q2 == 0) {
        err = "mxfp4 to q2_0: gateless geometry is not whole blocks";
        return false;
    }
    const auto* mx_tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const auto* q2_tr = ggml_get_type_traits(GGML_TYPE_Q2_0);
    if (!mx_tr || !mx_tr->to_float || !q2_tr || !q2_tr->from_float_ref) {
        err = "mxfp4 to q2_0: missing ggml conversion";
        return false;
    }
    const size_t mx_up = ggml_row_size(GGML_TYPE_MXFP4, n_embd);
    const size_t mx_dn = ggml_row_size(GGML_TYPE_MXFP4, n_ff);
    const size_t q2_up = ggml_row_size(GGML_TYPE_Q2_0, n_embd);
    const size_t q2_dn = ggml_row_size(GGML_TYPE_Q2_0, n_ff);
    std::vector<float> row((size_t) std::max(n_embd, n_ff));
    for (int64_t r = 0; r < n_ff; ++r) {
        mx_tr->to_float(src + (size_t) r * mx_up, row.data(), n_embd);
        q2_tr->from_float_ref(row.data(), dst + (size_t) r * q2_up, n_embd);
    }
    const uint8_t* mx_down = src + (size_t) n_ff * mx_up;
    uint8_t* q2_down = dst + (size_t) n_ff * q2_up;
    for (int64_t r = 0; r < n_embd; ++r) {
        mx_tr->to_float(mx_down + (size_t) r * mx_dn, row.data(), n_ff);
        q2_tr->from_float_ref(row.data(), q2_down + (size_t) r * q2_dn, n_ff);
    }
    return true;
}

}  // namespace basalt::kernels::cpu
