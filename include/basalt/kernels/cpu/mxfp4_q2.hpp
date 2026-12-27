// include/basalt/kernels/cpu/mxfp4_q2.hpp - MXFP4 gateless expert blobs requantized to Q2_0 for the RAM tier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels::cpu {

/// Bytes of a gateless Q2_0 blob [up n_ff x n_embd | down n_embd x n_ff]. 0 when a width is not whole Q2_0 blocks.
uint64_t q2_0_gateless_bytes(int64_t n_embd, int64_t n_ff);

/// Bytes of the matching MXFP4 gateless blob. 0 when a width is not whole MXFP4 blocks.
uint64_t mxfp4_gateless_bytes(int64_t n_embd, int64_t n_ff);

/// How many RAM places of `blob` fit in `budget` bytes, keeping one spare when `spare` is true.
int ram_places_for_budget(uint64_t budget, uint64_t blob, int n_expert, bool spare);

/// True when a CPU expert is a Q2_0 RAM home. SSD-only experts stay MXFP4 and take no Q2_0 bytes.
inline bool q2_cpu_ram_home(bool ram_lowbit, bool pinned) { return ram_lowbit && pinned; }

/// Dequantize each MXFP4 row and quantize it as Q2_0. `src` is a gateless MXFP4 blob, `dst` a Q2_0 blob of
/// `q2_0_gateless_bytes`. False with a reason when the geometry or the buffers do not match.
bool mxfp4_to_q2_0_gateless(const uint8_t* src, uint8_t* dst, int64_t n_embd, int64_t n_ff, std::string& err);

}  // namespace basalt::kernels::cpu
