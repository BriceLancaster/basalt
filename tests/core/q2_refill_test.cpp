// tests/core/q2_refill_test.cpp - a refill batch is converted to Q2_0 once: a later wait on the same batch writes nothing,
// also when its expert has moved to a card and has no RAM place any more. Runs without a GPU.
#include "basalt/core/q2_refill.hpp"

#include "basalt/kernels/cpu/mxfp4_q2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kExperts = 4, kPlaces = 3, kDim = 64, kFf = 128;
constexpr uint8_t kGuard = 0xA5;
using State = core::FileReads::State;

// One layer's RAM tier: a block of places behind a guard of one place, which is where a place of -1 points.
struct Layer {
    const size_t stride = (size_t) kernels::cpu::q2_0_gateless_bytes(kDim, kFf);
    std::vector<uint8_t> memory = std::vector<uint8_t>((size_t) (kPlaces + 1) * stride, kGuard);
    std::vector<uint8_t> read = std::vector<uint8_t>((size_t) kernels::cpu::mxfp4_gateless_bytes(kDim, kFf), 0);
    int place[kExperts] = {-1, -1, -1, -1};
    std::vector<core::FileReads::Blob> batch;
    core::FileReads::ReadState states[kExperts] = {};
    int experts[kExperts] = {};
    int conversions = 0;

    uint8_t* at(int p) { return memory.data() + (size_t) (p + 1) * stride; }
    bool untouched(int p) { return std::all_of(at(p), at(p) + stride, [](uint8_t b) { return b == kGuard; }); }
    void add(int e, int p, State state) {
        place[e] = p;
        experts[batch.size()] = e;
        states[batch.size()].store(state);
        batch.push_back({});
    }
    bool wait() {
        return core::convert_landed_reads(
            batch, states, experts, [&](int e) { return place[e] >= 0; },
            [&](int e, int) {
                ++conversions;
                std::string err;
                return kernels::cpu::mxfp4_to_q2_0_gateless(read.data(), at(place[e]), kDim, kFf, err);
            });
    }
};

}  // namespace

int main() {
    {   // converted by the first wait, then promoted to a card before the second
        Layer l;
        l.add(0, 0, State::Ready);
        l.add(1, 1, State::Ready);
        CHECK(l.wait());
        CHECK(l.conversions == 2 && !l.untouched(0) && !l.untouched(1));
        l.place[0] = -1;
        CHECK(l.wait());
        CHECK(l.conversions == 2);
        CHECK(l.untouched(-1));
    }
    {   // promoted before the first wait: no destination, and the rest of the batch still converts
        Layer l;
        l.add(0, 0, State::Ready);
        l.add(1, 1, State::Ready);
        l.place[0] = -1;
        CHECK(l.wait());
        CHECK(l.conversions == 1 && l.untouched(-1) && l.untouched(0) && !l.untouched(1));
    }
    {   // a read that failed is not converted
        Layer l;
        l.add(2, 2, State::Failed);
        CHECK(l.wait());
        CHECK(l.conversions == 0 && l.untouched(2));
    }
    if (g_fail) return 1;
    std::printf("q2_refill_test: PASS\n");
    return 0;
}
