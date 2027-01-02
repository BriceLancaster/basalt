// tests/core/file_expert_ring_test.cpp - FileExpertSource's ring of experts read around the file cache: it opens without
// RAM, takes its places later, and HostBlob has the same bytes from the ring and from the mapped file (no GPU).
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int64_t kLayers = 2, kExperts = 4, kEmbd = 2048, kFf = 512;
    const int type = GGML_TYPE_Q8_0;
    NativeFmt fmt;
    std::string err;
    CHECK(native_fmt(type, type, kEmbd, kFf, fmt, err));
    const uint64_t blob = (uint64_t) fmt.bytes, total = blob * kLayers * kExperts;
    std::string text = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(kExperts) + ", total " +
                       std::to_string(total) + ")\n";
    for (int64_t l = 0; l < kLayers; ++l)
        text += std::to_string(l) + " " + std::to_string(type) + " " + std::to_string(type) + " " +
                std::to_string((uint64_t) l * blob * kExperts) + " " + std::to_string(blob) + "\n";
    CHECK(expert_layout_load_text(text, kLayers, kExperts, err, kEmbd, kFf));

    std::vector<uint8_t> data((size_t) total);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 31 + i / 4099);
    const std::filesystem::path path = std::filesystem::path(BASALT_TEST_TMPDIR) / "file_expert_ring_test.bin";
    std::ofstream(path, std::ios::binary).write((const char*) data.data(), (std::streamsize) data.size());

    FileExpertSource src;
    CHECK(!src.open_file_ring());   // no file yet
    for (int round = 0; round < 2; ++round) {   // a source opened again starts without the last file's ring
        CHECK(src.open(FileRange(path.string()), kLayers, kExperts, err));
        CHECK(src.file_ring() == nullptr);
        CHECK(!src.fill_file_ring(8 * blob, err));   // not opened
        if (!src.open_file_ring()) {
            std::printf("file_expert_ring_test: no unbuffered reads here\n");
            break;
        }
        CHECK(src.file_ring() == nullptr);               // opened, and without places it serves nothing
        CHECK(!src.fill_file_ring(blob, err));           // no room for two
        CHECK(src.file_ring() == nullptr);
        CHECK(src.fill_file_ring(3 * file_place_bytes(blob), err));
        FileRing* ring = src.file_ring();
        CHECK(ring != nullptr && ring->places() == 3);
        const auto same = [&](int64_t l, int64_t e) {
            const HostBlob host(src, l, e);
            return std::memcmp(host.get(), data.data() + (size_t) ((uint64_t) (l * kExperts + e) * blob), (size_t) blob) == 0;
        };
        CHECK(same(1, 2));                               // from the mapped file
        int fd = -1;
        uint64_t off = 0;
        CHECK(src.file_extent(1, 2, fd, off));
        bool landed = true;
        uint8_t* place = ring->claim(off, landed);
        CHECK(place != nullptr && !landed);
        ring->reads().start({{off, blob, place}});
        CHECK(ring->reads().wait(err));
        ring->release(place);
        CHECK(ring->find(off) == place);
        ring->release(place);
        CHECK(same(1, 2));                               // from the ring
        CHECK(same(0, 3));
        src.close();
        CHECK(src.file_ring() == nullptr);
    }
    std::filesystem::remove(path);
    if (g_fail == 0) std::printf("file_expert_ring_test: ok\n");
    return g_fail ? 1 : 0;
}
