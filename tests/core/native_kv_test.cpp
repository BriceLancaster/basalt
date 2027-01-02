// tests/core/native_kv_test.cpp - BSLTKV01 pack, unpack, and the refusal of a wrong or damaged image (CPU only).
#include "basalt/core/native_kv.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

using basalt::core::ConversationBytes;
using basalt::core::ConversationKvSource;
using basalt::core::NativeKvReader;

struct Sample {
    basalt::core::NativeKvIdentity id{"pack.basalt|1234", "int8", 8192, 0, 40};
    std::vector<int32_t> ids{1, 2, 3, 4};
    std::vector<uint8_t> running{9, 8, 7, 6, 5};
    std::vector<uint8_t> k;                      ///< the main layer's K, larger than one piece
    std::vector<uint8_t> v{'v', 'v'}, dk{'d', 'k'};
    uint64_t largest = 0;                        ///< the most bytes one read asked for

    Sample() : k(basalt::core::kNativeKvPiece + 5) {
        for (size_t i = 0; i < k.size(); ++i) k[i] = (uint8_t) (i * 31 >> 3);
    }
    ConversationBytes bytes(const std::vector<uint8_t>& from) {
        ConversationBytes b;
        b.size = from.size();
        b.read = [this, &from](uint64_t at, uint8_t* dst, uint64_t n) {
            largest = std::max(largest, n);
            std::memcpy(dst, from.data() + at, n);
            return true;
        };
        return b;
    }
    basalt::core::ConversationSource source() {
        basalt::core::ConversationSource src;
        src.ids = &ids;
        src.live[0] = bytes(running);
        ConversationKvSource layer;
        layer.format = 1;
        layer.cells = 4;
        layer.heads = 2;
        layer.head_dim = 256;
        layer.page_size = 16;
        layer.pooled_rows = 1;
        layer.idx_dim = 128;
        layer.parts[0] = bytes(k);
        layer.parts[1] = bytes(v);
        src.kv.push_back(layer);
        layer.held_from = 0;
        layer.parts[0] = bytes(dk);
        src.kv.push_back(layer);
        return src;
    }
};

NativeKvReader reader(const std::vector<uint8_t>& image) {
    return {[&image](uint64_t at, void* dst, uint64_t n) {
                if (at + n > image.size()) return false;
                std::memcpy(dst, image.data() + at, n);
                return true;
            }, image.size()};
}
}  // namespace

int main() {
    Sample sample;
    const auto src = sample.source();
    std::vector<uint8_t> packed;
    const auto put = [&](const uint8_t* p, size_t n) { packed.insert(packed.end(), p, p + n); return true; };
    check(basalt::core::native_kv_write(sample.id, src, put), "an image is written");
    check(packed.size() > 12 && std::memcmp(packed.data(), "BSLTKV01", 8) == 0, "it starts with BSLTKV01");
    check(packed.size() == basalt::core::native_kv_bytes(sample.id, src), "its size is known before it is written");
    check(sample.largest == basalt::core::kNativeKvPiece, "its cells are read a piece at a time");
    size_t puts = 0;
    check(!basalt::core::native_kv_write(sample.id, src, [&](const uint8_t*, size_t) { return ++puts < 5; }) && puts == 5,
          "a write that fails ends it");

    NativeKvReader got = reader(packed);
    std::string err;
    check(got.open(sample.id, err) && err.empty(), "it opens");
    check(got.ids == sample.ids, "token ids survive the round trip");
    std::vector<uint8_t> running((size_t) got.running_bytes());
    check(got.read_running(running.data(), err) && running == sample.running, "running-state bytes survive the round trip");
    check(got.shapes.size() == 2 && got.shapes[0].held_from == -1 && got.shapes[1].held_from == 0 && got.shapes[0].head_dim == 256,
          "the layers' shapes survive, the draft layer after the main cells");
    std::vector<uint8_t> k((size_t) got.bytes(0, 0)), dk((size_t) got.bytes(1, 0));
    uint64_t largest = 0;
    check(got.read([&](size_t layer, int part, uint64_t at, const uint8_t* p, uint64_t n) {
        largest = std::max(largest, n);
        if (part == 0) std::memcpy((layer == 0 ? k : dk).data() + at, p, n);
        return true;
    }, err) && k == sample.k && dk == sample.dk && largest == basalt::core::kNativeKvPiece, "cell bytes survive, a piece at a time");
    check(!got.read([](size_t, int, uint64_t, const uint8_t*, uint64_t) { return false; }, err) && got.failed,
          "a copy that fails is no fault of the image's");

    auto reject = [&](const std::vector<uint8_t>& bytes, const basalt::core::NativeKvIdentity& expect, const char* what) {
        std::string why;
        NativeKvReader in = reader(bytes);
        check(!in.open(expect, why) && why.find(basalt::core::kNativeKvSizeMismatch) != std::string::npos, what);
    };
    reject({}, sample.id, "an empty file is a size mismatch");
    reject({packed.begin(), packed.begin() + 10}, sample.id, "truncated payload is a size mismatch");
    reject({packed.begin(), packed.end() - 1}, sample.id, "an image short of its last cell byte is a size mismatch");
    auto bad = packed;
    bad.push_back(0);
    reject(bad, sample.id, "bytes past the image are a size mismatch");
    bad = packed;
    bad[0] = 'X';
    reject(bad, sample.id, "wrong magic is a size mismatch");
    bad = packed;
    bad[8] = 9;
    reject(bad, sample.id, "wrong version is a size mismatch");
    bad[8] = 1;
    reject(bad, sample.id, "a version 1 image, which does not name its pack's contents, is refused");
    bad[8] = 2;
    reject(bad, sample.id, "a version 2 image, which has no checksums, is refused");
    auto other = sample.id;
    other.pack_id = "other|1";
    reject(packed, other, "pack identity mismatch is a size mismatch");
    other = sample.id;
    other.kv_format = "fp16";
    reject(packed, other, "kv format mismatch is a size mismatch");
    other = sample.id;
    other.layer_hi = 32;
    reject(packed, other, "layer carve mismatch is a size mismatch");
    auto small = sample.id;
    small.n_ctx = 3;
    bad.clear();
    const auto put_bad = [&](const uint8_t* p, size_t n) { bad.insert(bad.end(), p, p + n); return true; };
    (void) basalt::core::native_kv_write(small, src, put_bad);
    reject(bad, small, "more tokens than the session's n_ctx are a size mismatch");

    // a wrong bit in every byte around the large part, and in some of its own
    size_t missed = 0, passed_on = 0;
    std::string why;
    bad = packed;
    for (size_t at = 0; at < packed.size(); at += at > 512 && at + 512 < packed.size() ? 65521 : 1) {
        bad[at] ^= 0x10;
        NativeKvReader in = reader(bad);
        std::vector<uint8_t> state;
        const auto intact = [&](size_t layer, int part, uint64_t from, const uint8_t* p, uint64_t n) {
            const std::vector<uint8_t>& was = part == 1 ? sample.v : layer == 0 ? sample.k : sample.dk;
            passed_on += std::memcmp(p, was.data() + from, n) != 0;
            return true;
        };
        const bool taken = in.open(sample.id, why) && (state.resize((size_t) in.running_bytes()), in.read_running(state.data(), why)) &&
                           in.read(intact, why);
        bad[at] ^= 0x10;
        missed += taken || in.failed || why.find(basalt::core::kNativeKvSizeMismatch) == std::string::npos;
    }
    check(missed == 0, "one wrong bit anywhere is a size mismatch");
    check(passed_on == 0, "a damaged piece is never handed on");

    basalt::core::Json meta;
    meta.type = basalt::core::Json::Type::Object;
    basalt::core::Json kvs;
    kvs.type = basalt::core::Json::Type::Object;
    basalt::core::Json ctx;
    ctx.type = basalt::core::Json::Type::Int;
    ctx.u = 1048576;
    kvs.members["qwen4exp.context_length"] = ctx;
    meta.members["gguf_kv"] = kvs;
    const auto paged = [](int64_t n) { return (size_t) (n + 3) / 4 * 4 * 100; };   // whole pages of 4 tokens
    check(basalt::core::native_kv_bytes_per_token(paged, 65536) == 100, "a token is charged its own bytes, not a page's");
    check(basalt::core::native_kv_bytes_per_token(paged, 6) == 134, "a short context is charged the pages it takes");
    check(basalt::core::native_training_ctx(0, meta, "qwen4exp") == 1048576,
          "training_ctx reads qwen4exp.context_length from pack metadata");
    check(basalt::core::native_training_ctx(8192, meta, "qwen4exp") == 8192,
          "training_ctx prefers the loaded descriptor when it is set");
    basalt::core::Json empty;
    empty.type = basalt::core::Json::Type::Object;
    check(basalt::core::native_training_ctx(0, empty, "qwen4exp") == 0,
          "training_ctx stays 0 when neither the descriptor nor metadata names a context");

    if (g_fail) {
        std::printf("%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("native_kv_test: all checks passed\n");
    return 0;
}
