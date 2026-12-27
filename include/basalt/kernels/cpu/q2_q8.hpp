// include/basalt/kernels/cpu/q2_q8.hpp - Q2_0 expert rows against ggml Q8_0 activations.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Width is a multiple of 64 and at most 16384.
bool q2_q8_fits(int n) noexcept;

/// out[t][r] = w_r . a[t] for rows [r0, r1). `act` holds ggml Q8_0 blocks. AVX-512 VBMI + VNNI.
void q2_q8_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1);

/// The same rows on AVX2, with AVX-VNNI when the CPU has it.
void q2_q8_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1);

/// The same rows on a host with neither AVX-512 nor AVX2. Reads the 20-byte RAM blocks, not ggml Q2_0.
void q2_q8_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                int r1);

}  // namespace basalt::kernels::cpu
