// src/core/expert_tier_q2.cpp - the opt-in Q2_0 RAM expert tier: map the pack, convert RAM blobs, keep GPU copies on MXFP4.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/q2_refill.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/mxfp4_q2.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

bool ExpertTier::ram_lowbit() const { return s_.ram_lowbit; }

uint64_t ExpertTier::ram_stride(int layer) const {
    if (!s_.ram_lowbit || layer < 0 || (size_t) layer >= q2_bytes_.size() || q2_bytes_[(size_t) layer] == 0)
        return s_.layers[(size_t) layer].blob_bytes;
    return q2_bytes_[(size_t) layer];
}

uint64_t ExpertTier::ram_bytes_at(int layer, int e) const {
    (void) e;
    return ram_stride(layer);
}

const kernels::cpu::NativeFmt& ExpertTier::cpu_fmt(int layer) const {
    if (s_.ram_lowbit && (size_t) layer < cpu_fmt_.size() && cpu_fmt_[(size_t) layer].bytes)
        return cpu_fmt_[(size_t) layer];
    return fmt_[(size_t) layer];
}

const kernels::cpu::NativeFmt& ExpertTier::cpu_fmt_at(int layer, int e) const {
    if (kernels::cpu::q2_cpu_ram_home(s_.ram_lowbit, pinned(layer, e))) return cpu_fmt(layer);
    return fmt_[(size_t) layer];
}

const uint8_t* ExpertTier::mxfp4_src(int layer, int e) const {
    if (file_.data() != nullptr) return file_.data() + blob_off_at(layer, e);
    return blob_of(layer, e);
}

const uint8_t* ExpertTier::mxfp4_copy_src(int layer, int e) const {
    if (file_.data() != nullptr) file_.prefetch(blob_off_at(layer, e), blob_bytes_at(layer, e));
    return mxfp4_src(layer, e);
}

void ExpertTier::prefetch_mapped(const uint8_t* p, uint64_t bytes) const {
    if (file_.data() == nullptr || p == nullptr || bytes == 0) return;
    if (p < file_.data() || p >= file_.data() + file_.size()) return;
    file_.prefetch((uint64_t) (p - file_.data()), bytes);
}

bool ExpertTier::map_pack(std::string& err) {
    if (file_.data() != nullptr) return true;
    std::optional<platform::MappedFile> mf = platform::MappedFile::open_ro(s_.path, &err);
    if (!mf) return false;
    file_ = std::move(*mf);
    platform::ram_guard_reclaim_view(file_.data(), file_.size());
    return true;
}

bool ExpertTier::prepare_q2_ram(std::string& err) {
    if (!s_.ram_lowbit) return true;
    if (!kernels::cpu::q2_ram_host_ok(err)) {
        err = s_.name + ": " + err;
        return false;
    }
    q2_bytes_.assign((size_t) n_layers_, 0);
    cpu_fmt_.assign((size_t) n_layers_, {});
    for (int l = 0; l < n_layers_; ++l) {
        const ExpertTierSpec::Layer& el = s_.layers[(size_t) l];
        if (!el.blob_bytes) continue;
        if (el.relu2 <= 0.f || el.gu_type != GGML_TYPE_MXFP4 || el.d_type != GGML_TYPE_MXFP4 || el.has_per_expert()) {
            err = s_.name + ": --ram-lowbit q2_0 needs gateless MXFP4 experts";
            return false;
        }
        const uint64_t bytes = kernels::cpu::q2_0_gateless_bytes(s_.n_embd, s_.n_ff);
        if (bytes == 0 || kernels::cpu::mxfp4_gateless_bytes(s_.n_embd, s_.n_ff) != el.blob_bytes) {
            err = s_.name + ": --ram-lowbit q2_0 does not match this pack's expert geometry";
            return false;
        }
        kernels::cpu::NativeFmt f;
        if (!kernels::cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, s_.n_embd, s_.n_ff, f, err, el.clamp)) return false;
        kernels::cpu::native_fmt_gateless(f, el.relu2);
        f.up_row = f.gu_row = kernels::cpu::q2_ram_row_bytes(s_.n_embd);
        f.d_row = kernels::cpu::q2_ram_row_bytes(s_.n_ff);
        f.down_off = f.up_row * (size_t) s_.n_ff;
        f.bytes = bytes;
        q2_bytes_[(size_t) l] = bytes;
        cpu_fmt_[(size_t) l] = f;
    }
    if (!map_pack(err)) return false;
    return true;
}

bool ExpertTier::fill_q2_ram(int layer, int e, std::string& err) {
    if (!s_.ram_lowbit) return true;
    uint8_t* dst = ram_ptr(layer, e);
    const uint8_t* src = mxfp4_copy_src(layer, e);
    if (!dst || !src) {
        err = s_.name + ": Q2_0 RAM fill has no source or place";
        return false;
    }
    return kernels::cpu::mxfp4_to_q2_0_gateless(src, dst, s_.n_embd, s_.n_ff, err);
}

bool ExpertTier::convert_ram_q2(std::string& err) {
    if (!s_.ram_lowbit || cover_ <= 0) return true;
    if (!map_pack(err)) return false;
    const int n_threads = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    std::atomic<int> failed{0};
    std::string first_err;
    std::vector<std::thread> workers;
    const int total = n_layers_ * n_expert_;
    for (int t = 0; t < n_threads; ++t)
        workers.emplace_back([&] {
            std::string local;
            for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < total;) {
                const int l = i / n_expert_, e = i % n_expert_;
                if (ram_idx_[(size_t) l * n_expert_ + e] < 0) continue;
                if (!fill_q2_ram(l, e, local)) {
                    if (failed.fetch_add(1) == 0) first_err = local;
                    continue;
                }
                // The Q2_0 copy is in RAM. Drop the MXFP4 source pages so conversion does not keep the pack resident.
                if (file_.data() != nullptr)
                    file_.release(blob_off_at(l, e), blob_bytes_at(l, e));
            }
        });
    for (std::thread& w : workers) w.join();
    if (failed.load()) {
        err = first_err.empty() ? s_.name + ": Q2_0 RAM conversion failed" : first_err;
        return false;
    }
    basalt::log::info(s_.area.c_str(), "RAM expert tier Q2_0: %d of %d experts per layer, %llu bytes a blob", cover_,
                      n_expert_, (unsigned long long) ram_stride(0));
    return true;
}

uint8_t* ExpertTier::q2_read_dst(int layer, int e, int slot, int read) {
    if (!s_.ram_lowbit) return ram_[(size_t) layer] + (size_t) slot * ram_stride(layer);
    q2_read_mx_.resize(std::max(q2_read_mx_.size(), (size_t) read + 1));
    q2_read_mx_[(size_t) read].resize((size_t) blob_bytes_at(layer, e));
    return q2_read_mx_[(size_t) read].data();
}

bool ExpertTier::convert_q2_read(int layer, int expert, int read, std::string& err) {
    if (!s_.ram_lowbit) return true;
    uint8_t* dst = ram_ptr(layer, expert);
    if (!dst || (size_t) read >= q2_read_mx_.size()) {
        err = s_.name + ": Q2_0 RAM refill failed";
        return false;
    }
    return kernels::cpu::mxfp4_to_q2_0_gateless(q2_read_mx_[(size_t) read].data(), dst, s_.n_embd, s_.n_ff, err);
}

bool ExpertTier::convert_q2_reads(std::string& err) {
    if (!s_.ram_lowbit) return true;
    return convert_landed_reads(
        blobs_, read_states_, read_experts_, [&](int e) { return pinned(read_layer_, e); },
        [&](int e, int read) { return convert_q2_read(read_layer_, e, read, err); });
}

const uint8_t* ExpertTier::cpu_blob(int layer, int e) const {
    if (kernels::cpu::q2_cpu_ram_home(s_.ram_lowbit, pinned(layer, e))) return ram_ptr(layer, e);
    return blob_of(layer, e);
}

}  // namespace basalt::core
