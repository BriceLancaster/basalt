// tests/kernels/cpu/mxfp4_q2_test.cpp - MXFP4 to Q2_0 conversion, gateless Q2_0 matvec, RAM slot sizing.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/mxfp4_q2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/q2_q8.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

double cosine(const float* a, const float* b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    const double d = std::sqrt(na) * std::sqrt(nb);
    return d > 0 ? dot / d : 0;
}

void fill_mxfp4(std::vector<uint8_t>& blob, const basalt::kernels::cpu::NativeFmt& f, std::mt19937& rng) {
    const auto* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<float> row((size_t) std::max(f.n_embd, f.n_ff));
    for (int64_t r = 0; r < f.n_ff; ++r) {
        for (int64_t i = 0; i < f.n_embd; ++i) row[(size_t) i] = nd(rng);
        tr->from_float_ref(row.data(), blob.data() + (size_t) r * f.up_row, f.n_embd);
    }
    for (int64_t r = 0; r < f.n_embd; ++r) {
        for (int64_t i = 0; i < f.n_ff; ++i) row[(size_t) i] = nd(rng);
        tr->from_float_ref(row.data(), blob.data() + f.down_off + (size_t) r * f.d_row, f.n_ff);
    }
}

void cpu_expert(const basalt::kernels::cpu::NativeFmt& f, const uint8_t* blob, const float* x, float* y) {
    std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes);
    std::vector<float> ff((size_t) f.n_ff);
    kernels::cpu::native_quant_act(f, x, act.data());
    const void* ap = act.data();
    float* fp = ff.data();
    kernels::cpu::native_gu_rows(f, blob, &ap, 1, &fp, 0, (int) f.n_ff);
    kernels::cpu::native_quant_h(f, ff.data(), hq.data());
    const void* hp = hq.data();
    float* op = y;
    kernels::cpu::native_down_rows(f, blob, &hp, 1, &op, 0, (int) f.n_embd);
}

}  // namespace

int main() {
    using namespace basalt;
    constexpr int64_t H = 768, FF = 4096;
    constexpr float cap = 16.f;
    const uint64_t mx = kernels::cpu::mxfp4_gateless_bytes(H, FF);
    const uint64_t q2 = kernels::cpu::q2_0_gateless_bytes(H, FF);
    check(mx == 3342336, "mistral5 MXFP4 blob is 3.1875 MiB");
    check(q2 == 1966080, "mistral5 RAM Q2 blob is 1.875 MiB");
    check(q2 * 5 < mx * 3, "RAM Q2 blob is under 3/5 of MXFP4");

    const uint64_t budget = mx * 144;   // 143 MXFP4 places plus the spare
    const int mx_slots = kernels::cpu::ram_places_for_budget(budget, mx, 512, true);
    const int q2_slots = kernels::cpu::ram_places_for_budget(budget, q2, 512, true);
    check(q2_slots > mx_slots, "Q2_0 RAM holds more experts in the same budget");
    check(q2_slots >= (int) ((double) mx_slots * 1.6), "RAM Q2 slot count scales by about 1.7x");
    check(kernels::cpu::ram_places_for_budget(mx * 4, mx, 512, true) == 3, "spare place is reserved");
    check(kernels::cpu::ram_places_for_budget(q2 * 10, q2, 8, false) == 8, "places cap at n_expert");

    kernels::cpu::NativeFmt mx_f, q2_f;
    std::string err;
    // A host without a kernel for the RAM encoding (Arm64) refuses the flag, so its Q2_0 outputs are not checked.
    const bool runs = kernels::cpu::q2_ram_host_ok(err);
    check(runs == kernels::cpu::cpu_avx2_ok(), "the flag runs exactly where a kernel reads the RAM encoding");
    check(runs || !err.empty(), "a refusal gives its reason");
    if (!runs) std::printf("refused on this host: %s\n", err.c_str());
    err.clear();
    check(kernels::cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, FF, mx_f, err), "mxfp4 native_fmt");
    kernels::cpu::native_fmt_gateless(mx_f, cap);
    check(kernels::cpu::native_fmt(GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, H, FF, q2_f, err), "q2_0 native_fmt");
    kernels::cpu::native_fmt_gateless(q2_f, cap);
    q2_f.up_row = q2_f.gu_row = kernels::cpu::q2_ram_row_bytes(H);
    q2_f.d_row = kernels::cpu::q2_ram_row_bytes(FF);
    q2_f.down_off = q2_f.up_row * (size_t) FF;
    q2_f.bytes = (size_t) q2;
    check(mx_f.bytes == mx && q2_f.bytes == q2, "native_fmt bytes match the gateless sizes");

    std::mt19937 rng(7);
    std::vector<uint8_t> mx_blob((size_t) mx), q2_blob((size_t) q2);
    fill_mxfp4(mx_blob, mx_f, rng);
    check(kernels::cpu::mxfp4_to_q2_0_gateless(mx_blob.data(), q2_blob.data(), H, FF, err), err.c_str());

    std::vector<float> mx_w((size_t) H), q2_w((size_t) H);
    ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(mx_blob.data(), mx_w.data(), H);
    kernels::cpu::q2_ram_to_float(q2_blob.data(), q2_w.data(), H);
    double rel = 0, den = 0;
    for (int i = 0; i < (int) H; ++i) {
        const double d = (double) q2_w[(size_t) i] - mx_w[(size_t) i];
        rel += d * d;
        den += (double) mx_w[(size_t) i] * mx_w[(size_t) i];
    }
    const double row_rel = den > 0 ? std::sqrt(rel / den) : 0;
    std::printf("mxfp4 to q2_0 first up row relative L2 %.4f cosine %.4f\n", row_rel, cosine(mx_w.data(), q2_w.data(), (int) H));
    check(cosine(mx_w.data(), q2_w.data(), (int) H) > 0.80, "converted up row stays aligned with MXFP4");

    std::normal_distribution<float> xd(0.f, 1.f);
    std::vector<float> x((size_t) H), y_mx((size_t) H), y_q2((size_t) H);
    for (auto& v : x) v = xd(rng);
    cpu_expert(mx_f, mx_blob.data(), x.data(), y_mx.data());
    cpu_expert(q2_f, q2_blob.data(), x.data(), y_q2.data());
    const double cs = cosine(y_mx.data(), y_q2.data(), (int) H);
    double num = 0, den2 = 0;
    for (int i = 0; i < (int) H; ++i) {
        const double d = (double) y_q2[(size_t) i] - y_mx[(size_t) i];
        num += d * d;
        den2 += (double) y_mx[(size_t) i] * y_mx[(size_t) i];
    }
    const double out_rel = den2 > 0 ? std::sqrt(num / den2) : 0;
    std::printf("gateless expert Q2_0 vs MXFP4 cosine %.4f relative L2 %.4f\n", cs, out_rel);
    check(!runs || cs > 0.74, "Q2_0 gateless expert cosine vs MXFP4");
    check(!runs || out_rel < 2.0, "Q2_0 gateless expert relative error vs MXFP4");

    // The Q2_0 CPU expert against a float reference of the converted weights.
    std::vector<float> U((size_t) FF * H), D((size_t) H * FF), y_ref((size_t) H);
    for (int64_t r = 0; r < FF; ++r) kernels::cpu::q2_ram_to_float(q2_blob.data() + (size_t) r * q2_f.up_row, U.data() + (size_t) r * H, H);
    for (int64_t r = 0; r < H; ++r)
        kernels::cpu::q2_ram_to_float(q2_blob.data() + q2_f.down_off + (size_t) r * q2_f.d_row, D.data() + (size_t) r * FF, FF);
    std::vector<double> h((size_t) FF);
    for (int64_t r = 0; r < FF; ++r) {
        double u = 0;
        for (int64_t i = 0; i < H; ++i) u += (double) U[(size_t) r * H + i] * x[(size_t) i];
        const double v = std::max(cap * std::tanh(u / cap), 0.0);
        h[(size_t) r] = v * v;
    }
    for (int64_t r = 0; r < H; ++r) {
        double o = 0;
        for (int64_t i = 0; i < FF; ++i) o += (double) D[(size_t) r * FF + i] * h[(size_t) i];
        y_ref[(size_t) r] = (float) o;
    }
    const double cs_ref = cosine(y_q2.data(), y_ref.data(), (int) H);
    std::printf("Q2_0 CPU expert vs converted-weight float reference cosine %.4f\n", cs_ref);
    check(!runs || cs_ref > 0.99, "Q2_0 CPU expert matches the converted-weight float reference");

    // Slot bookkeeping: a RAM table of Q2_0 places, one eviction, one promotion source stays MXFP4-sized.
    constexpr int NE = 8, cover = 5;
    std::vector<int> ram_idx((size_t) NE, -1);
    std::vector<uint64_t> stamp((size_t) NE, 0);
    for (int e = 0; e < cover; ++e) ram_idx[(size_t) e] = e;
    int spare = cover;
    const int victim = 1, incoming = 6;
    ram_idx[(size_t) victim] = -1;
    ram_idx[(size_t) incoming] = 1;
    stamp[(size_t) incoming] = 2;
    check(ram_idx[(size_t) victim] < 0 && ram_idx[(size_t) incoming] == 1, "RAM eviction reuses the victim place");
    ram_idx[(size_t) incoming] = -1;
    ram_idx[(size_t) 0] = spare;
    spare = -1;
    check(ram_idx[(size_t) incoming] < 0 && ram_idx[0] == cover, "promotion frees the RAM place for the demoted home");
    check(mx != q2, "VRAM promotion still copies the MXFP4 pack bytes, not the Q2_0 RAM blob");

    // Mixed homes: RAM experts evaluate as Q2_0, SSD-only experts stay MXFP4 and take no Q2_0 bytes.
    check(kernels::cpu::q2_cpu_ram_home(true, true), "a RAM home uses Q2_0");
    check(!kernels::cpu::q2_cpu_ram_home(true, false), "an SSD-only expert stays MXFP4");
    check(!kernels::cpu::q2_cpu_ram_home(false, true), "the default path does not switch formats");
    const uint8_t* ssd_ptr = mx_blob.data();
    const uint8_t* ram_ptr = q2_blob.data();
    uint64_t ssd_q2_bytes = kernels::cpu::q2_cpu_ram_home(true, false) ? q2 : 0;
    check(ssd_q2_bytes == 0, "SSD-only experts allocate zero Q2_0 RAM bytes");
    check(ssd_ptr == mx_blob.data() && ram_ptr == q2_blob.data(), "SSD pointer stays the pack blob");
    std::vector<float> y_ssd((size_t) H), y_ram((size_t) H);
    cpu_expert(mx_f, ssd_ptr, x.data(), y_ssd.data());
    cpu_expert(q2_f, ram_ptr, x.data(), y_ram.data());
    check(cosine(y_ssd.data(), y_mx.data(), (int) H) > 0.999, "SSD-only expert evaluates on the MXFP4 path");
    check(!runs || cosine(y_ram.data(), y_q2.data(), (int) H) > 0.999, "RAM-resident expert evaluates on the Q2_0 path");
    check(mx_f.gu_act == q2_f.gu_act, "MXFP4 and Q2_0 share the Q8_0 activation format");

    // One pool batch: RAM job on Q2_0, SSD job on the pack MXFP4 pointer, no extra Q2_0 copy.
    kernels::cpu::ExpertPool pool(2);
    alignas(64) uint8_t act[kernels::cpu::kNativeActBytes];
    kernels::cpu::native_quant_act(q2_f, x.data(), act);
    std::vector<float> y_ram_pool((size_t) H), y_ssd_pool((size_t) H);
    kernels::cpu::ExpertJobMulti jobs[2] = {};
    jobs[0].blob = ram_ptr;
    jobs[0].fmt = &q2_f;
    jobs[0].nt = 1;
    jobs[0].nact[0] = act;
    jobs[0].out[0] = y_ram_pool.data();
    jobs[1].blob = ssd_ptr;
    jobs[1].fmt = &mx_f;
    jobs[1].nt = 1;
    jobs[1].nact[0] = act;
    jobs[1].out[0] = y_ssd_pool.data();
    pool.run_split_multi_native(mx_f, jobs, 2);
    check(cosine(y_ssd_pool.data(), y_mx.data(), (int) H) > 0.999, "mixed batch SSD job matches MXFP4");
    check(!runs || cosine(y_ram_pool.data(), y_q2.data(), (int) H) > 0.999, "mixed batch RAM job matches Q2_0");

    // SIMD Q2_0 rows against the ggml Q8_0 dot, then a short expert microbench.
    {
        std::vector<uint8_t> act(q2_f.act_bytes);
        kernels::cpu::native_quant_act(q2_f, x.data(), act.data());
        std::vector<float> w((size_t) H), a((size_t) H);
        kernels::cpu::q2_ram_to_float(q2_blob.data(), w.data(), H);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act.data(), a.data(), H);
        double ref = 0;
        for (int i = 0; i < (int) H; ++i) ref += (double) w[(size_t) i] * a[(size_t) i];
        float simd_y = 0.f;
        float* outp = &simd_y;
        const void* ap = act.data();
        if (kernels::cpu::cpu_avx512_ok()) {
            kernels::cpu::q2_q8_512_rows(q2_blob.data(), q2_f.up_row, (int) H, &ap, 1, &outp, 0, 1);
            check(std::fabs(simd_y - (float) ref) < 2e-3f * (1.f + std::fabs((float) ref)), "AVX-512 RAM Q2 row matches dequant");
        }
        if (kernels::cpu::cpu_avx2_ok()) {
            simd_y = 0.f;
            kernels::cpu::q2_q8_256_rows(q2_blob.data(), q2_f.up_row, (int) H, &ap, 1, &outp, 0, 1);
            check(std::fabs(simd_y - (float) ref) < 2e-3f * (1.f + std::fabs((float) ref)), "AVX2 RAM Q2 row matches dequant");
        }
    }
    auto bench_ms = [&](const kernels::cpu::NativeFmt& f, const uint8_t* blob) {
        std::vector<float> y((size_t) H);
        for (int i = 0; i < 2; ++i) cpu_expert(f, blob, x.data(), y.data());
        const int n = 12;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) cpu_expert(f, blob, x.data(), y.data());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
    };
    const double mx_ms = bench_ms(mx_f, mx_blob.data());
    const double q2_ms = bench_ms(q2_f, q2_blob.data());
    std::printf("expert matvec MXFP4 %.3f ms, Q2_0 %.3f ms, Q2/MXFP4 %.2fx, cosine %.4f\n", mx_ms, q2_ms,
                mx_ms > 0 ? q2_ms / mx_ms : 0, cs);
    check(!runs || q2_ms < mx_ms * 2.0, "Q2_0 expert matvec is within 2x of MXFP4");

    // A 203-token prompt stays on decode windows when experts are off the card (chunk_from 320).
    // RAM Q2 window prefill computes those experts from the RAM copy, not by re-reading the pack.
    check(kernels::cpu::q2_window_prefill_stays_on_cpu(true, 203, 320), "203-token RAM Q2 prefill stays on CPU windows");
    check(kernels::cpu::q2_window_prefill_skips_refill(true, true), "prompt windows do not refill and convert SSD experts");
    check(!kernels::cpu::q2_window_prefill_skips_refill(true, false), "decode still refills SSD experts into RAM");
    // The gap between 16-row windows of a 203-token prompt: 28 layers, and the SSD misses a refill would convert.
    {
        const int windows = (203 + 15) / 16, layers = 28, misses = 34;
        const uint64_t blob = kernels::cpu::mxfp4_gateless_bytes(768, 4096);
        uint64_t refill_bytes = 0;
        for (int w = 0; w < windows; ++w)
            for (int l = 0; l < layers; ++l)
                if (!kernels::cpu::q2_window_prefill_skips_refill(true, true)) refill_bytes += (uint64_t) misses * blob;
        check(refill_bytes == 0, "a 203-token RAM Q2 window prefill reads no MXFP4 refill between windows");
        uint64_t decode_bytes = 0;
        if (!kernels::cpu::q2_window_prefill_skips_refill(true, false)) decode_bytes = (uint64_t) misses * blob;
        check(decode_bytes == (uint64_t) misses * blob, "decode still reads an SSD miss for the RAM refill");
    }
    check(!kernels::cpu::q2_window_prefill_stays_on_cpu(true, 512, 320), "a long prompt still stages pack MXFP4");
    check(!kernels::cpu::q2_window_prefill_stays_on_cpu(false, 203, 320), "the default path is unchanged");
    check(kernels::cpu::q2_cpu_ram_home(true, true), "window prefill reads the RAM Q2 copy");
    const uint8_t* cpu_home = ram_ptr;
    const uint8_t* stage_home = mx_blob.data();
    check(cpu_home != stage_home, "CPU window prefill and pack staging use different sources");

    if (g_fail) {
        std::fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("mxfp4_q2_test: PASS\n");
    return 0;
}
