// include/basalt/core/native_kv.hpp - the opaque BSLTKV01 session image bloomery pages.
//
// CPU-only pack and unpack of a native session: magic, identity, tokens, running-state bytes and ConversationKv
// cells (including a draft layer). Restore rejects a truncated or mismatched image with "size mismatch".
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

inline constexpr char kNativeKvMagic[8] = {'B', 'S', 'L', 'T', 'K', 'V', '0', '1'};
inline constexpr uint32_t kNativeKvVersion = 2;
inline constexpr const char* kNativeKvSizeMismatch = "size mismatch";

struct NativeKvIdentity {
    std::string pack_id;     ///< names the pack by its contents, wherever its files are
    std::string kv_format;
    int64_t n_ctx = 0;
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
};

struct NativeKvImage {
    NativeKvIdentity identity;
    std::vector<int32_t> ids;
    std::vector<uint8_t> running;
    std::vector<ConversationKv> kv;
};

inline void native_kv_put_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t) v);
    out.push_back((uint8_t) (v >> 8));
    out.push_back((uint8_t) (v >> 16));
    out.push_back((uint8_t) (v >> 24));
}

inline void native_kv_put_u64(std::vector<uint8_t>& out, uint64_t v) {
    native_kv_put_u32(out, (uint32_t) v);
    native_kv_put_u32(out, (uint32_t) (v >> 32));
}

inline void native_kv_put_i64(std::vector<uint8_t>& out, int64_t v) {
    native_kv_put_u64(out, (uint64_t) v);
}

inline void native_kv_put_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

inline void native_kv_put_str(std::vector<uint8_t>& out, const std::string& s) {
    native_kv_put_u32(out, (uint32_t) s.size());
    native_kv_put_bytes(out, s.data(), s.size());
}

inline bool native_kv_get_u32(const uint8_t*& p, const uint8_t* end, uint32_t& v) {
    if (end - p < 4) return false;
    v = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    p += 4;
    return true;
}

inline bool native_kv_get_u64(const uint8_t*& p, const uint8_t* end, uint64_t& v) {
    uint32_t lo = 0, hi = 0;
    if (!native_kv_get_u32(p, end, lo) || !native_kv_get_u32(p, end, hi)) return false;
    v = (uint64_t) lo | ((uint64_t) hi << 32);
    return true;
}

inline bool native_kv_get_i64(const uint8_t*& p, const uint8_t* end, int64_t& v) {
    uint64_t u = 0;
    if (!native_kv_get_u64(p, end, u)) return false;
    v = (int64_t) u;
    return true;
}

inline bool native_kv_get_bytes(const uint8_t*& p, const uint8_t* end, size_t n, const uint8_t*& out) {
    if (n > (size_t) (end - p)) return false;
    out = p;
    p += n;
    return true;
}

inline bool native_kv_get_str(const uint8_t*& p, const uint8_t* end, std::string& s) {
    uint32_t n = 0;
    if (!native_kv_get_u32(p, end, n)) return false;
    const uint8_t* b = nullptr;
    if (!native_kv_get_bytes(p, end, n, b)) return false;
    s.assign((const char*) b, n);
    return true;
}

inline void native_kv_buffer_assign(ConversationBuffer& buf, const uint8_t* p, size_t n) {
    buf.resize(n);
    if (n == 0) return;
    buf.visit(0, n, [&](uint8_t* dst, size_t m, size_t at) {
        std::memcpy(dst, p + at, m);
        return true;
    });
}

inline bool native_kv_buffer_copy(const ConversationBuffer& buf, std::vector<uint8_t>& out) {
    out.resize(buf.size());
    if (buf.empty()) return true;
    return buf.read(out.data(), 0, buf.size());
}

inline void native_kv_put_buffer(std::vector<uint8_t>& out, const ConversationBuffer& buf) {
    std::vector<uint8_t> bytes;
    native_kv_buffer_copy(buf, bytes);
    native_kv_put_u64(out, bytes.size());
    native_kv_put_bytes(out, bytes.data(), bytes.size());
}

inline bool native_kv_get_buffer(const uint8_t*& p, const uint8_t* end, ConversationBuffer& buf) {
    uint64_t n = 0;
    if (!native_kv_get_u64(p, end, n)) return false;
    const uint8_t* b = nullptr;
    if (!native_kv_get_bytes(p, end, (size_t) n, b)) return false;
    native_kv_buffer_assign(buf, b, (size_t) n);
    return true;
}

inline std::vector<uint8_t> native_kv_pack(const NativeKvImage& image) {
    std::vector<uint8_t> out;
    native_kv_put_bytes(out, kNativeKvMagic, 8);
    native_kv_put_u32(out, kNativeKvVersion);
    native_kv_put_str(out, image.identity.pack_id);
    native_kv_put_str(out, image.identity.kv_format);
    native_kv_put_i64(out, image.identity.n_ctx);
    native_kv_put_i64(out, image.identity.layer_lo);
    native_kv_put_i64(out, image.identity.layer_hi);
    native_kv_put_u32(out, (uint32_t) image.ids.size());
    if (!image.ids.empty())
        native_kv_put_bytes(out, image.ids.data(), image.ids.size() * sizeof(int32_t));
    native_kv_put_u64(out, image.running.size());
    native_kv_put_bytes(out, image.running.data(), image.running.size());
    native_kv_put_u32(out, (uint32_t) image.kv.size());
    for (const ConversationKv& layer : image.kv) {
        native_kv_put_u32(out, (uint32_t) layer.format);
        native_kv_put_i64(out, layer.cells);
        native_kv_put_i64(out, layer.heads);
        native_kv_put_i64(out, layer.head_dim);
        native_kv_put_i64(out, layer.page_size);
        native_kv_put_i64(out, layer.pooled_rows);
        native_kv_put_i64(out, layer.idx_dim);
        native_kv_put_i64(out, layer.held_from);
        native_kv_put_buffer(out, layer.k);
        native_kv_put_buffer(out, layer.v);
        native_kv_put_buffer(out, layer.k_scale);
        native_kv_put_buffer(out, layer.v_scale);
        native_kv_put_buffer(out, layer.pooled);
    }
    return out;
}

/// Unpacks `bytes`. On any magic, version, identity, format, carve, running-length or truncation error, `err`
/// contains `size mismatch` and the function returns false.
inline bool native_kv_unpack(const uint8_t* bytes, size_t n, const NativeKvIdentity& expect, size_t running_want,
                             NativeKvImage& image, std::string& err) {
    auto fail = [&](const char* why) {
        err = std::string(kNativeKvSizeMismatch) + ": " + why;
        return false;
    };
    if (bytes == nullptr || n < 12) return fail("truncated");
    if (std::memcmp(bytes, kNativeKvMagic, 8) != 0) return fail("magic");
    const uint8_t* p = bytes + 8;
    const uint8_t* end = bytes + n;
    uint32_t version = 0;
    if (!native_kv_get_u32(p, end, version) || version != kNativeKvVersion) return fail("version");
    NativeKvImage got;
    if (!native_kv_get_str(p, end, got.identity.pack_id) || !native_kv_get_str(p, end, got.identity.kv_format) ||
        !native_kv_get_i64(p, end, got.identity.n_ctx) || !native_kv_get_i64(p, end, got.identity.layer_lo) ||
        !native_kv_get_i64(p, end, got.identity.layer_hi))
        return fail("truncated");
    if (got.identity.pack_id != expect.pack_id) return fail("pack identity");
    if (got.identity.kv_format != expect.kv_format) return fail("kv format");
    if (got.identity.n_ctx != expect.n_ctx) return fail("n_ctx");
    if (got.identity.layer_lo != expect.layer_lo || got.identity.layer_hi != expect.layer_hi)
        return fail("layer carve");
    uint32_t n_ids = 0;
    if (!native_kv_get_u32(p, end, n_ids)) return fail("truncated");
    const uint8_t* id_bytes = nullptr;
    if (!native_kv_get_bytes(p, end, (size_t) n_ids * sizeof(int32_t), id_bytes)) return fail("truncated");
    got.ids.resize(n_ids);
    if (n_ids) std::memcpy(got.ids.data(), id_bytes, (size_t) n_ids * sizeof(int32_t));
    uint64_t running_n = 0;
    if (!native_kv_get_u64(p, end, running_n)) return fail("truncated");
    if (running_want != 0 && running_n != running_want) return fail("running-state length");
    const uint8_t* run = nullptr;
    if (!native_kv_get_bytes(p, end, (size_t) running_n, run)) return fail("truncated");
    got.running.assign(run, run + running_n);
    uint32_t n_kv = 0;
    if (!native_kv_get_u32(p, end, n_kv)) return fail("truncated");
    got.kv.resize(n_kv);
    for (uint32_t i = 0; i < n_kv; ++i) {
        ConversationKv& layer = got.kv[i];
        uint32_t format = 0;
        if (!native_kv_get_u32(p, end, format) || !native_kv_get_i64(p, end, layer.cells) ||
            !native_kv_get_i64(p, end, layer.heads) || !native_kv_get_i64(p, end, layer.head_dim) ||
            !native_kv_get_i64(p, end, layer.page_size) || !native_kv_get_i64(p, end, layer.pooled_rows) ||
            !native_kv_get_i64(p, end, layer.idx_dim) || !native_kv_get_i64(p, end, layer.held_from) ||
            !native_kv_get_buffer(p, end, layer.k) || !native_kv_get_buffer(p, end, layer.v) ||
            !native_kv_get_buffer(p, end, layer.k_scale) || !native_kv_get_buffer(p, end, layer.v_scale) ||
            !native_kv_get_buffer(p, end, layer.pooled))
            return fail("truncated");
        layer.format = (int) format;
    }
    if (p != end) return fail("trailing bytes");
    image = std::move(got);
    err.clear();
    return true;
}

inline NativeKvImage native_kv_from_saved(const SavedConversation& saved, const NativeKvIdentity& identity) {
    NativeKvImage image;
    image.identity = identity;
    image.ids = saved.live.ids;
    image.running.assign(saved.live.state_a.begin(), saved.live.state_a.end());
    image.kv = saved.kv;
    return image;
}

/// The K/V bytes a token takes, from `cells_bytes(n)`, the bytes of n tokens. Measured over many: a few tokens still take
/// whole pages.
template <class CellsBytes>
size_t native_kv_bytes_per_token(CellsBytes cells_bytes, int64_t context) {
    const int64_t n = std::clamp<int64_t>(context, 1, 4096);
    return ((size_t) cells_bytes(n) + (size_t) n - 1) / (size_t) n;
}

/// Training context from the loaded descriptor, else pack GGUF metadata.
inline int64_t native_training_ctx(int64_t desc_ctx, const Json& meta, const std::string& arch) {
    if (desc_ctx > 0) return desc_ctx;
    const auto kv_it = meta.members.find("gguf_kv");
    const Json* kvs = kv_it == meta.members.end() ? &meta : &kv_it->second;
    auto take = [&](const std::string& key) -> int64_t {
        const auto it = kvs->members.find(key);
        if (it == kvs->members.end() || !it->second.is_number()) return 0;
        const Json& v = it->second;
        const int64_t n = v.type == Json::Type::Float ? (int64_t) v.f
                         : v.neg ? (int64_t) (uint64_t(0) - v.u) : (int64_t) v.u;
        return n > 0 ? n : 0;
    };
    if (!arch.empty()) {
        if (const int64_t n = take(arch + ".context_length")) return n;
        if (const int64_t n = take(arch + ".max_position_embeddings")) return n;
    }
    if (const int64_t n = take("context_length")) return n;
    if (const int64_t n = take("max_position_embeddings")) return n;
    for (const auto& [key, value] : kvs->members) {
        if (key.size() >= 15 && key.compare(key.size() - 15, 15, ".context_length") == 0 && value.is_number()) {
            const int64_t n = value.type == Json::Type::Float ? (int64_t) value.f
                             : value.neg ? (int64_t) (uint64_t(0) - value.u) : (int64_t) value.u;
            if (n > 0) return n;
        }
    }
    return 0;
}

inline void native_kv_to_saved(NativeKvImage&& image, SavedConversation& saved) {
    saved = {};
    saved.layer_lo = image.identity.layer_lo;
    saved.layer_hi = image.identity.layer_hi;
    saved.live.ids = std::move(image.ids);
    saved.live.state_a.assign(image.running.begin(), image.running.end());
    saved.kv = std::move(image.kv);
}

}  // namespace basalt::core
