// include/basalt/kernels/cpu/mxfp4_q2.hpp - MXFP4 gateless expert blobs requantized to Q2_0 for the RAM tier.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels::cpu {

/// Bytes of a gateless RAM blob [up n_ff x n_embd | down n_embd x n_ff]. Each 64-weight block is
/// fp16 min, fp16 scale, and 16 code bytes. 0 when a width is not whole 64-weight blocks.
uint64_t q2_0_gateless_bytes(int64_t n_embd, int64_t n_ff);

/// Row bytes of the RAM encoding for a width that is a multiple of 64.
inline size_t q2_ram_row_bytes(int64_t n) { return n > 0 && n % 64 == 0 ? (size_t) (n / 64) * 20 : 0; }

/// Whether this host has a kernel for the RAM encoding (AVX2 or AVX-512); false with a reason. No other dot product
/// reads its 20-byte blocks: ggml's Q2_0 blocks are 18 bytes.
bool q2_ram_host_ok(std::string& err);

/// Dequantize one RAM row of `n` values into `y`.
void q2_ram_to_float(const uint8_t* row, float* y, int64_t n);

/// Bytes of the matching MXFP4 gateless blob. 0 when a width is not whole MXFP4 blocks.
uint64_t mxfp4_gateless_bytes(int64_t n_embd, int64_t n_ff);

/// How many RAM places of `blob` fit in `budget` bytes, keeping one spare when `spare` is true.
int ram_places_for_budget(uint64_t budget, uint64_t blob, int n_expert, bool spare);

/// True when a CPU expert is a Q2_0 RAM home. SSD-only experts stay MXFP4 and take no Q2_0 bytes.
inline bool q2_cpu_ram_home(bool ram_lowbit, bool pinned) { return ram_lowbit && pinned; }

/// Short prompts read in decode windows. With RAM Q2, those windows compute RAM experts on the CPU
/// and must not copy the pack MXFP4 back from disk. Chunk prefill still stages the pack.
inline bool q2_window_prefill_stays_on_cpu(bool ram_lowbit, int prompt_tokens, int chunk_from) {
    return ram_lowbit && prompt_tokens > 0 && prompt_tokens <= chunk_from;
}

/// During that window prefill, do not refill SSD experts into RAM. Each refill reads the MXFP4 blob
/// and converts it to Q2 on the host, which stalls the gap between windows.
inline bool q2_window_prefill_skips_refill(bool ram_lowbit, bool defer_gpu_copies) {
    return ram_lowbit && defer_gpu_copies;
}

/// Dequantize each MXFP4 row and quantize it as asymmetric 2-bit. `src` is a gateless MXFP4 blob, `dst` a
/// RAM blob of `q2_0_gateless_bytes`. False with a reason when the geometry or the buffers do not match.
bool mxfp4_to_q2_0_gateless(const uint8_t* src, uint8_t* dst, int64_t n_embd, int64_t n_ff, std::string& err);

}  // namespace basalt::kernels::cpu
