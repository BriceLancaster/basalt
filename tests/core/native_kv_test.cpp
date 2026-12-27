// tests/core/native_kv_test.cpp - BSLTKV01 pack, unpack, and size-mismatch rejection (CPU only).
#include "basalt/core/native_kv.hpp"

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

basalt::core::NativeKvImage sample() {
    basalt::core::NativeKvImage image;
    image.identity.pack_id = "pack.basalt|1234";
    image.identity.kv_format = "int8";
    image.identity.n_ctx = 8192;
    image.identity.layer_lo = 0;
    image.identity.layer_hi = 40;
    image.ids = {1, 2, 3, 4};
    image.running = {9, 8, 7, 6, 5};
    basalt::core::ConversationKv layer;
    layer.format = 1;
    layer.cells = 4;
    layer.heads = 2;
    layer.head_dim = 256;
    layer.page_size = 16;
    layer.pooled_rows = 1;
    layer.idx_dim = 128;
    layer.held_from = -1;
    basalt::core::native_kv_buffer_assign(layer.k, (const uint8_t*) "kk", 2);
    basalt::core::native_kv_buffer_assign(layer.v, (const uint8_t*) "vv", 2);
    image.kv.push_back(layer);
    basalt::core::ConversationKv draft = layer;
    draft.held_from = 0;
    basalt::core::native_kv_buffer_assign(draft.k, (const uint8_t*) "dk", 2);
    image.kv.push_back(draft);
    return image;
}
}  // namespace

int main() {
    const auto image = sample();
    const auto packed = basalt::core::native_kv_pack(image);
    check(packed.size() > 12 && std::memcmp(packed.data(), "BSLTKV01", 8) == 0, "packed image starts with BSLTKV01");

    basalt::core::NativeKvImage got;
    std::string err;
    const bool ok = basalt::core::native_kv_unpack(packed.data(), packed.size(), image.identity, image.running.size(),
                                                   got, err);
    check(ok, "round trip unpacks");
    check(got.ids == image.ids, "token ids survive the round trip");
    check(got.running == image.running, "running-state bytes survive the round trip");
    check(got.kv.size() == 2 && got.kv.back().held_from == 0, "draft layer is packed after the main cells");
    std::vector<uint8_t> k;
    check(basalt::core::native_kv_buffer_copy(got.kv[0].k, k) && k.size() == 2 && k[0] == 'k', "cell bytes survive");

    auto reject = [&](std::vector<uint8_t> bytes, basalt::core::NativeKvIdentity expect, size_t running, const char* what) {
        basalt::core::NativeKvImage out;
        std::string why;
        const bool passed = basalt::core::native_kv_unpack(bytes.data(), bytes.size(), expect, running, out, why);
        check(!passed && why.find(basalt::core::kNativeKvSizeMismatch) != std::string::npos, what);
    };

    reject(std::vector<uint8_t>(packed.begin(), packed.begin() + 10), image.identity, image.running.size(),
           "truncated payload is a size mismatch");
    auto bad_magic = packed;
    bad_magic[0] = 'X';
    reject(bad_magic, image.identity, image.running.size(), "wrong magic is a size mismatch");
    auto bad_ver = packed;
    bad_ver[8] = 9;
    reject(bad_ver, image.identity, image.running.size(), "wrong version is a size mismatch");
    bad_ver[8] = 1;
    reject(bad_ver, image.identity, image.running.size(), "a version 1 image, which does not name its pack's contents, is refused");
    auto other = image.identity;
    other.pack_id = "other|1";
    reject(packed, other, image.running.size(), "pack identity mismatch is a size mismatch");
    other = image.identity;
    other.kv_format = "fp16";
    reject(packed, other, image.running.size(), "kv format mismatch is a size mismatch");
    other = image.identity;
    other.layer_hi = 32;
    reject(packed, other, image.running.size(), "layer carve mismatch is a size mismatch");
    reject(packed, image.identity, image.running.size() + 1, "running-state length mismatch is a size mismatch");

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
