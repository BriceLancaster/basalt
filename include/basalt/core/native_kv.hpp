// include/basalt/core/native_kv.hpp - the opaque BSLTKV01 session image bloomery pages.
//
// CPU-only write and read of a native session: magic, identity, tokens, running-state bytes and K/V cells (including a
// draft layer), each a piece at a time, so that neither way holds a whole image in RAM. A truncated or mismatched image
// is refused with "size mismatch" before any of its cells is read. After each part come the hashes of its pieces, and at
// the end the hash of all that is neither running state nor cells: a damaged piece is refused before it is handed on.
#pragma once

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/conversation_stream.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

inline constexpr char kNativeKvMagic[8] = {'B', 'S', 'L', 'T', 'K', 'V', '0', '1'};
inline constexpr uint32_t kNativeKvVersion = 3;
inline constexpr const char* kNativeKvSizeMismatch = "size mismatch";
inline constexpr size_t kNativeKvPiece = size_t(16) << 20;   ///< the most cell bytes in RAM at one time

inline uint64_t native_kv_pieces(uint64_t bytes) { return (bytes + kNativeKvPiece - 1) / kNativeKvPiece; }

/// The hash of a piece: that of its blocks' hashes, which several threads take at once. One thread is slower than a fast
/// drive.
inline uint64_t native_kv_piece_hash(const uint8_t* p, size_t n) {
    constexpr size_t kBlock = kNativeKvPiece / 4;
    std::array<std::future<uint64_t>, 3> others;
    size_t blocks = 0;
    for (; n > kBlock; p += kBlock, n -= kBlock)
        others[blocks++] = std::async([p] { return conversation_store_hash(p, kBlock, 0); });
    std::array<uint64_t, 4> hashes{};
    hashes[blocks] = conversation_store_hash(p, n, 0);
    for (size_t i = 0; i < blocks; ++i) hashes[i] = others[i].get();
    return conversation_store_hash(hashes.data(), (blocks + 1) * sizeof hashes[0], 0);
}

struct NativeKvIdentity {
    std::string pack_id;     ///< names the pack by its contents, wherever its files are
    std::string kv_format;
    int64_t n_ctx = 0;
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
};

inline void native_kv_put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8) out.push_back((uint8_t) (v >> shift));
}

inline void native_kv_put_u64(std::vector<uint8_t>& out, uint64_t v) {
    native_kv_put_u32(out, (uint32_t) v);
    native_kv_put_u32(out, (uint32_t) (v >> 32));
}

inline void native_kv_put_str(std::vector<uint8_t>& out, const std::string& s) {
    native_kv_put_u32(out, (uint32_t) s.size());
    out.insert(out.end(), s.begin(), s.end());
}

/// Writes the image of `src` under `id`, in order, through put(bytes, n). `src` gives the tokens, the running state (its
/// first live part) and the cells. False when a read of `src` or a `put` failed.
template <class Put>
bool native_kv_write(const NativeKvIdentity& id, const ConversationSource& src, Put put) {
    std::vector<uint8_t> head, piece;   // `head` is all but the running state and the cells; `sent` bytes of it are put
    size_t sent = 0;
    const auto flush = [&] {
        const size_t from = std::exchange(sent, head.size());
        return put((const uint8_t*) head.data() + from, head.size() - from);
    };
    const auto part = [&](const ConversationBytes& b) {
        native_kv_put_u64(head, b.size);
        if (!flush()) return false;
        for (uint64_t at = 0; at < b.size;) {
            const uint64_t n = std::min<uint64_t>(b.size - at, kNativeKvPiece);
            const uint8_t* p = b.view ? b.view(at, n) : nullptr;
            if (p == nullptr) {
                if (piece.size() < n) piece.resize((size_t) n);
                if (!b.read(at, piece.data(), n)) return false;
                p = piece.data();
            }
            if (!put(p, (size_t) n)) return false;
            native_kv_put_u64(head, native_kv_piece_hash(p, (size_t) n));
            at += n;
        }
        return true;
    };
    head.assign(kNativeKvMagic, kNativeKvMagic + sizeof kNativeKvMagic);
    native_kv_put_u32(head, kNativeKvVersion);
    native_kv_put_str(head, id.pack_id);
    native_kv_put_str(head, id.kv_format);
    for (const int64_t v : {id.n_ctx, id.layer_lo, id.layer_hi}) native_kv_put_u64(head, (uint64_t) v);
    native_kv_put_u32(head, (uint32_t) src.ids->size());
    const uint8_t* const ids = (const uint8_t*) src.ids->data();
    head.insert(head.end(), ids, ids + src.ids->size() * sizeof(int32_t));
    if (!part(src.live[0])) return false;
    native_kv_put_u32(head, (uint32_t) src.kv.size());
    for (const ConversationKvSource& layer : src.kv) {
        native_kv_put_u32(head, (uint32_t) layer.format);
        for (const int64_t v : {layer.cells, layer.heads, layer.head_dim, layer.page_size, layer.pooled_rows, layer.idx_dim,
                                layer.held_from})
            native_kv_put_u64(head, (uint64_t) v);
        for (const ConversationBytes& b : layer.parts)
            if (!part(b)) return false;
    }
    native_kv_put_u64(head, conversation_store_hash(head.data(), head.size(), 0));
    return flush();
}

/// The bytes native_kv_write puts for the same `id` and `src`; no cell is read.
inline uint64_t native_kv_bytes(const NativeKvIdentity& id, const ConversationSource& src) {
    const auto part = [](const ConversationBytes& b) { return 8 + b.size + 8 * native_kv_pieces(b.size); };
    uint64_t n = sizeof kNativeKvMagic + 3 * 4 + id.pack_id.size() + id.kv_format.size() + 3 * 8 + 4 +
                 src.ids->size() * sizeof(int32_t) + part(src.live[0]) + 4 + 8;
    for (const ConversationKvSource& layer : src.kv) {
        n += 4 + 7 * 8;
        for (const ConversationBytes& b : layer.parts) n += part(b);
    }
    return n;
}

/// An image read where it is, from a file of `size` bytes: open() takes everything but the running state and the cells and
/// checks that the file holds those whole; they follow a piece at a time, each checked against its hash.
class NativeKvReader final : public ConversationKvRead {
public:
    using ReadAt = std::function<bool(uint64_t offset, void* dst, uint64_t n)>;

    NativeKvReader(ReadAt read, uint64_t size) : read_(std::move(read)), size_(size) {}

    /// On any magic, version, identity, format, carve, truncation or checksum error `err` contains `size mismatch` and the image is
    /// not usable.
    bool open(const NativeKvIdentity& expect, std::string& err) {
        const auto fail = [&](const char* why) {
            err = std::string(kNativeKvSizeMismatch) + ": " + why;
            return false;
        };
        char magic[sizeof kNativeKvMagic];
        uint32_t version = 0, n_ids = 0, n_kv = 0;
        if (size_ < sizeof magic + 4 || !take(magic, sizeof magic)) return fail("truncated");
        if (std::memcmp(magic, kNativeKvMagic, sizeof magic) != 0) return fail("magic");
        if (!number(version) || version != kNativeKvVersion) return fail("version");
        NativeKvIdentity got;
        if (!text(got.pack_id) || !text(got.kv_format) || !number(got.n_ctx) || !number(got.layer_lo) || !number(got.layer_hi))
            return fail("truncated");
        if (got.pack_id != expect.pack_id) return fail("pack identity");
        if (got.kv_format != expect.kv_format) return fail("kv format");
        if (got.n_ctx != expect.n_ctx) return fail("n_ctx");
        if (got.layer_lo != expect.layer_lo || got.layer_hi != expect.layer_hi) return fail("layer carve");
        if (!number(n_ids)) return fail("truncated");
        if ((int64_t) n_ids > expect.n_ctx) return fail("more tokens than n_ctx");
        if ((uint64_t) n_ids * sizeof(int32_t) > size_ - at_) return fail("truncated");
        ids.resize(n_ids);
        if (!take(ids.data(), (uint64_t) n_ids * sizeof(int32_t)) || !skip(running_)) return fail("truncated");
        if (!number(n_kv) || n_kv > (size_ - at_) / kLayerHead) return fail("truncated");
        shapes.resize(n_kv);
        parts_.resize(n_kv);
        for (size_t i = 0; i < shapes.size(); ++i) {
            ConversationKv& s = shapes[i];
            uint32_t format = 0;
            if (!number(format) || !number(s.cells) || !number(s.heads) || !number(s.head_dim) || !number(s.page_size) ||
                !number(s.pooled_rows) || !number(s.idx_dim) || !number(s.held_from))
                return fail("truncated");
            s.format = (int) format;
            for (Span& p : parts_[i])
                if (!skip(p)) return fail("truncated");
        }
        const uint64_t want = conversation_store_hash(head_.data(), head_.size(), 0);
        uint64_t got_hash = 0;
        if (!number(got_hash)) return fail("truncated");
        if (at_ != size_) return fail("trailing bytes");
        if (got_hash != want) return fail("checksum");
        head_ = {};
        err.clear();
        return true;
    }

    uint64_t running_bytes() const { return running_.size; }
    /// False with `err` when the file cannot be read, or its bytes are not those written (then `size mismatch`).
    bool read_running(uint8_t* dst, std::string& err) {
        for (uint64_t at = 0; at < running_.size; at += kNativeKvPiece)
            if (!piece(running_, at, dst + at, err)) return false;
        return true;
    }

    size_t layers() const override { return parts_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return parts_[layer][(size_t) part].size; }
    uint64_t cell_bytes() const {
        uint64_t n = 0;
        for (const auto& layer : parts_)
            for (const Span& p : layer) n += p.size;
        return n;
    }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        std::vector<uint8_t> buf;
        for (size_t i = 0; i < parts_.size(); ++i)
            for (int b = 0; b < 5; ++b) {
                const Span& p = parts_[i][(size_t) b];
                for (uint64_t at = 0; at < p.size;) {
                    const uint64_t n = std::min<uint64_t>(p.size - at, kNativeKvPiece);
                    if (buf.size() < n) buf.resize((size_t) n);
                    if (!piece(p, at, buf.data(), error)) return false;
                    if (!sink(i, b, at, buf.data(), n)) {
                        failed = true;
                        error = "copying the session image's cells failed";
                        return false;
                    }
                    at += n;
                }
            }
        return true;
    }

    std::vector<int32_t> ids;
    std::vector<ConversationKv> shapes;   ///< the layers with empty buffers
    bool failed = false;                  ///< a read stopped at the file or at a copy: no fault of the image's

private:
    struct Span {
        uint64_t at = 0, size = 0;
        std::vector<uint64_t> hashes;   ///< of its pieces
    };
    static constexpr uint64_t kLayerHead = 4 + 7 * 8 + 5 * 8;   // a layer with no cells
    static constexpr uint32_t kTextMax = 4096;

    bool take(void* dst, uint64_t n) {
        if (n > size_ - at_ || (n > 0 && !read_(at_, dst, n))) return false;
        at_ += n;
        head_.insert(head_.end(), (const uint8_t*) dst, (const uint8_t*) dst + n);
        return true;
    }
    template <class T>
    bool number(T& v) {
        uint8_t b[sizeof(T)];
        if (!take(b, sizeof b)) return false;
        uint64_t u = 0;
        for (size_t i = 0; i < sizeof b; ++i) u |= (uint64_t) b[i] << (8 * i);
        v = (T) u;
        return true;
    }
    bool text(std::string& s) {
        uint32_t n = 0;
        if (!number(n) || n > kTextMax) return false;
        s.resize(n);
        return take(s.data(), n);
    }
    bool skip(Span& p) {   // a size, as many bytes, left for later, and their hashes
        if (!number(p.size) || p.size > size_ - at_) return false;
        p.at = at_;
        at_ += p.size;
        const uint64_t n = native_kv_pieces(p.size);
        if (n * 8 > size_ - at_) return false;
        p.hashes.resize((size_t) n);
        for (uint64_t& h : p.hashes)
            if (!number(h)) return false;
        return true;
    }
    /// The piece of `p` at `at` into `dst`, checked.
    bool piece(const Span& p, uint64_t at, uint8_t* dst, std::string& err) {
        const uint64_t n = std::min<uint64_t>(p.size - at, kNativeKvPiece);
        if (!read_(p.at + at, dst, n)) {
            failed = true;
            err = "cannot read the session image";
            return false;
        }
        if (native_kv_piece_hash(dst, (size_t) n) == p.hashes[(size_t) (at / kNativeKvPiece)]) return true;
        err = std::string(kNativeKvSizeMismatch) + ": checksum";
        return false;
    }

    ReadAt read_;
    uint64_t size_ = 0, at_ = 0;
    std::vector<uint8_t> head_;   // what open() has read, for its hash
    Span running_;
    std::vector<std::array<Span, 5>> parts_;
};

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

}  // namespace basalt::core
