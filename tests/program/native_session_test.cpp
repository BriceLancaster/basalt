// tests/program/native_session_test.cpp - a native session and direct chats in one slot (CPU only): the model stands in
// for a real one by picking each token from every token its cells hold, so a reply from the wrong cells differs. A
// session's replies and its saved image must be the same with and without chats in between, and whether the model's cells
// go to the file from where they are or through a copy.
#include "session_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::program::serve;
using basalt::core::ConversationKv;
using basalt::model::Result;
using basalt::model::Status;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

bool g_in_place = false;        // the model gives and takes its cells a piece at a time (ModelSession::streams_cells)

constexpr int64_t kPage = 64;   // positions backed at once
int64_t pages(int64_t positions) { return (positions + kPage - 1) / kPage * kPage; }

struct Pool {
    int64_t room = 1 << 20;   // positions
    int64_t read = 0;         // tokens the sessions were fed
    bool fail_decode = false;
    bool fail_copy = false;   // cells going into a session a piece at a time
    int copies = 0;           // whole copies of a session's cells
};

/// The cells hold tokens; the running state is a hash of the tokens before its position.
struct TokenSession final : basalt::model::ModelSession {
    Pool& pool;
    std::vector<int32_t> cells;
    int64_t backed = 0, at = 0;
    uint64_t state = 0;

    explicit TokenSession(Pool& p) : pool(p) {}

    Result feed(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) { at = 0; state = 1; }
        if (pos != at) return {Status::Error, "the running state is at another position"};
        if (pos + n > backed) return {Status::Error, "cells past the backed ones"};
        cells.resize((size_t) pos);
        cells.insert(cells.end(), tokens, tokens + n);
        for (int i = 0; i < n; ++i) state = state * 1000003 + (uint64_t) tokens[i] + 7;
        at = pos + n;
        pool.read += n;
        return {};
    }
    int32_t pick() const {
        uint64_t h = state;
        for (const int32_t t : cells) h = h * 31 + (uint64_t) t;
        return (int32_t) (h % 900) + 50;
    }
    Result decode_window(const basalt::model::DecodeRequest& r) override {
        if (pool.fail_decode) return {Status::Refused, "the window is refused"};
        for (int i = 0; i < r.n_tokens; ++i) {
            if (Result f = feed(r.tokens + i, 1, r.pos + i); !f.ok()) return f;
            if (r.row_tokens) r.row_tokens[i] = pick();
        }
        if (r.next_token) *r.next_token = pick();
        return {};
    }
    Result prefill_chunk(const basalt::model::PrefillRequest& r) override { return feed(r.tokens, r.n_tokens, r.pos); }

    Result set_logit_bias(const float*) override { return {}; }
    size_t running_bytes() const override { return sizeof state; }
    Result running_state(int64_t pos, bool save, basalt::core::RunningState& s) override {
        if (save && pos != at) return {Status::Error, "no running state at this position"};
        s.head.resize(sizeof state);
        std::memcpy(s.head.data(), &state, sizeof state);
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(&state, head, sizeof state);
        at = pos;
        return {};
    }
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * sizeof(int32_t); }
    Result save_cells(std::vector<ConversationKv>& kv, int64_t positions) override {
        if (positions > backed) return {Status::Error, "cells to copy past the backed ones"};
        ++pool.copies;
        kv.assign(1, {});
        kv[0].cells = positions;
        kv[0].page_size = 1;
        kv[0].k.resize(cells_bytes(positions));
        std::vector<int32_t> all = cells;
        all.resize((size_t) positions, -1);
        kv[0].k.visit(0, cells_bytes(positions), [&](uint8_t* p, size_t n, size_t from) {
            std::memcpy(p, (const uint8_t*) all.data() + from, n);
            return true;
        });
        return {};
    }
    Result restore_cells(const std::vector<ConversationKv>& kv, int64_t positions) override {
        if (Result r = kv_back(positions); !r.ok()) return r;
        cells.resize((size_t) positions);
        if (!kv.at(0).k.read(cells.data(), 0, cells_bytes(positions))) return {Status::Error, "a short image"};
        return {};
    }
    bool streams_cells() const override { return g_in_place; }
    Result cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) override {
        if (positions > backed) return {Status::Error, "cells to read past the backed ones"};
        kv.assign(1, {});
        kv[0].cells = positions;
        kv[0].page_size = 1;
        kv[0].parts[0].size = cells_bytes(positions);
        kv[0].parts[0].read = [this](uint64_t at, uint8_t* dst, uint64_t n) {
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t from = at + i;
                const int32_t t = from / sizeof t < cells.size() ? cells[from / sizeof t] : -1;
                dst[i] = ((const uint8_t*) &t)[from % sizeof t];
            }
            return true;
        };
        return {};
    }
    Result restore_cells_read(const std::vector<ConversationKv>& shapes, basalt::core::ConversationKvRead& kv,
                              int64_t positions) override {
        if (shapes.size() != 1 || kv.layers() != 1 || kv.bytes(0, 0) != cells_bytes(positions))
            return {Status::Error, "cells of another layout"};
        if (Result r = kv_back(positions); !r.ok()) return r;
        cells.assign((size_t) positions, -1);
        std::string e;
        if (!kv.read([&](size_t, int, uint64_t at, const uint8_t* src, uint64_t n) {
                std::memcpy((uint8_t*) cells.data() + at, src, n);
                return !pool.fail_copy;
            }, e)) return {Status::Error, e};
        return {};
    }
    Result kv_back(int64_t positions) override {
        const int64_t more = pages(positions) - backed;
        if (more <= 0) return {};
        if (more > pool.room) return {Status::Refused, "the pool is short"};
        pool.room -= more;
        backed += more;
        return {};
    }
    void kv_trim(int64_t positions) override {
        const int64_t less = backed - pages(positions);
        if (less <= 0) return;
        pool.room += less;
        backed -= less;
        if ((int64_t) cells.size() > backed) cells.resize((size_t) backed);
    }
};

struct TokenModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    TokenModel() { d.arch = "test"; d.n_layers = 1; d.n_vocab = 1000; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override {
        return {};
    }
};

struct Engine {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile file;
    std::string err;
    basalt::model::Started started;
    Pool pool;
    std::unique_ptr<SessionRuntime> rt;

    explicit Engine(int slots, int64_t room = 1 << 20, const std::string& pack = {}) {
        pool.room = room;
        opts.model = pack;
        if (!pack.empty()) CHECK(file.open(pack, err, true));
        opts.batch = slots;
        opts.max_context = 4096;
        started.model = std::make_unique<TokenModel>();
        for (int b = 0; b < std::max(slots, 1); ++b) started.sessions.push_back(std::make_unique<TokenSession>(pool));
        rt = std::make_unique<SessionRuntime>(opts, file, err, started);
        CHECK(rt->init_before_input() == 0);
    }
    TokenSession& cells(int slot) { return static_cast<TokenSession&>(rt->slot_session(slot)); }

    void native(const std::string& cmd) {
        rt->admit_slot = rt->solo_slot = -1;
        rt->native_command("NSESSION " + cmd);
        CHECK(rt->active_slot() == 0);
    }
    /// A direct chat of `n` tokens from `first` on, in a slot of its own above slot 0.
    void chat(int slot, int first, int n) {
        rt->admit_slot = -1;
        rt->solo_slot = slot > 0 ? slot : -1;
        rt->line = "GEN 4" + words(first, n);
        CHECK(rt->run_request() != Flow::error);
        rt->solo_slot = -1;
    }
    static std::string words(int first, int n) {
        std::string s;
        for (int i = 0; i < n; ++i) s += " " + std::to_string(first + i % 40);
        return s;
    }
    std::vector<int32_t> ids(const std::string& id) { return rt->native_.find(id)->ids; }

    /// The tokens a save says it holds, checked against the cells and the state saved with them.
    std::vector<int32_t> saved(const std::string& id) {
        const std::string path = (std::filesystem::temp_directory_path() / "basalt native session test.kv").string();
        std::filesystem::remove(path);
        native("SAVE " + id + " " + path);
        const std::string raw = contents(path);
        std::filesystem::remove(path);
        basalt::core::NativeKvReader image(
            [&](uint64_t at, void* dst, uint64_t n) { std::memcpy(dst, raw.data() + at, n); return true; }, raw.size());
        std::string e;
        if (!image.open(rt->native_identity(rt->native_.find(id)->n_ctx), e)) return {};
        TokenSession fresh(pool);
        fresh.backed = 1 << 20;
        CHECK(fresh.feed(image.ids.data(), (int) image.ids.size(), 0).ok());
        std::vector<int32_t> cells(image.ids.size());
        CHECK(image.layers() == 1 && image.cell_bytes() == cells.size() * sizeof(int32_t));
        CHECK(image.read([&](size_t, int, uint64_t at, const uint8_t* p, uint64_t n) {
            std::memcpy((uint8_t*) cells.data() + at, p, n);
            return true;
        }, e) && cells == image.ids);
        uint64_t state = 0;
        CHECK(image.running_bytes() == sizeof state && image.read_running((uint8_t*) &state, e) && state == fresh.state);
        return image.ids;
    }
    static std::string contents(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }
};

/// A pack of two sections in `parts` files (1 or 2) of `dir`; `weights` fills the hash its table records for `dense`.
/// Returns the first file's path.
std::string write_pack(const std::filesystem::path& dir, const std::string& stem, uint8_t weights, int parts = 1) {
    using namespace basalt::core;
    std::filesystem::create_directories(dir);
    SectionEntry meta{}, dense{};
    std::memcpy(meta.name, "meta", 4);
    std::memcpy(dense.name, "dense", 5);
    meta.offset = kSectionAlign;
    dense.offset = parts == 1 ? 2 * kSectionAlign : kSectionAlign;
    meta.bytes = dense.bytes = 16;
    std::memset(meta.sha256, 1, sizeof meta.sha256);
    std::memset(dense.sha256, weights, sizeof dense.sha256);
    dense.part = (uint8_t) (parts - 1);
    std::string first;
    for (int k = 0; k < parts; ++k) {
        const std::vector<SectionEntry> own = k == 0 ? std::vector<SectionEntry>{meta, dense} : std::vector<SectionEntry>{dense};
        const uint64_t bytes = (parts == 1 ? 2 : 1) * kSectionAlign + 16;
        std::string raw((size_t) bytes, '\0');
        FileHeader h{};
        std::memcpy(h.magic, kModelMagic, sizeof h.magic);
        h.version = kModelVersion;
        h.n_sections = (uint32_t) own.size();
        h.file_bytes = bytes;
        h.part = (uint8_t) k;
        h.extra_parts = (uint8_t) (parts - 1);
        std::memcpy(raw.data(), &h, sizeof h);
        std::memcpy(raw.data() + sizeof h, own.data(), own.size() * sizeof(SectionEntry));
        if (k == 0 && parts == 2) {
            PartEntry later{};
            later.bytes = bytes;
            std::memcpy(raw.data() + sizeof h + own.size() * sizeof(SectionEntry), &later, sizeof later);
        }
        const std::string path = (dir / (stem + (parts == 1 ? "" : k == 0 ? "-01" : "-02") + ".basalt")).string();
        std::ofstream(path, std::ios::binary).write(raw.data(), (std::streamsize) raw.size());
        if (k == 0) first = path;
    }
    return first;
}

const std::string kFirst = "INFER a 8" + Engine::words(100, 200);
const std::string kSecond = "INFER a 8" + Engine::words(300, 20);

/// The session's tokens after two replies with nothing in between.
std::vector<int32_t> undisturbed() {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    g.native(kSecond);
    return g.ids("a");
}

void test_replies_are_the_same_after_a_chat(int slots, int chat_tokens) {
    Engine g(slots);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    CHECK(first.size() >= 207);
    g.chat(0, 500, chat_tokens);
    CHECK(!g.rt->native_.holds(0));
    CHECK(g.saved("a") == first);
    const int64_t before = g.pool.read;
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
    CHECK(g.pool.read - before < 60);   // the session's tokens came back from RAM
    CHECK(g.saved("a") == g.ids("a"));
}

void test_a_chat_goes_on_after_a_reply() {
    Engine g(1);
    g.chat(0, 500, 300);
    g.native("CREATE a 2048");
    g.native(kFirst);
    CHECK(g.rt->native_.holds(0));
    const int64_t before = g.pool.read;
    g.chat(0, 500, 320);
    CHECK(g.pool.read - before < 330);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_tokens_are_read_again_without_a_copy() {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    g.chat(0, 500, 30);
    g.rt->native_.find("a")->leave(std::nullopt);   // as when RAM took no copy
    CHECK(g.saved("a").empty());
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
    CHECK(g.saved("a") == g.ids("a"));
}

void test_a_load_ends_the_chat_in_its_slot() {
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_native_session_load.kv").string();
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.native("SAVE a " + path);
    g.native("DROP a");
    g.chat(0, 500, 300);
    g.native("CREATE a 2048");
    g.native("LOAD a " + path);
    std::filesystem::remove(path);
    CHECK(g.ids("a") == first);
    CHECK(!g.rt->bs[0].cached && !g.rt->live_ok);
    g.chat(0, 500, 320);   // must not go on from the session's cells
    CHECK(g.saved("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_a_save_belongs_to_the_contents_of_its_pack() {
    const auto dir = std::filesystem::temp_directory_path() / "basalt_native_session_packs";
    std::filesystem::remove_all(dir);
    const std::string home = write_pack(dir / "a", "m", 7);
    const std::string image = (dir / "image.kv").string();
    std::vector<int32_t> first;
    {
        Engine g(1, 1 << 20, home);
        g.native("CREATE a 2048");
        g.native(kFirst);
        first = g.ids("a");
        g.native("SAVE a " + image);
    }
    CHECK(!first.empty());
    const auto loaded = [&](const std::string& pack, const std::string& from) {
        Engine g(1, 1 << 20, pack);
        g.native("CREATE a 2048");
        g.native("LOAD a " + from);
        const auto ids = g.ids("a");
        g.native(kSecond);   // the session answers whether or not it took the image
        CHECK(g.ids("a").size() >= ids.size() + 20);
        if (!ids.empty()) CHECK(g.ids("a") == undisturbed());
        return ids;
    };
    CHECK(loaded(home, image) == first);
    CHECK(loaded(write_pack(dir / "b", "renamed", 7), image) == first);     // moved and renamed
    CHECK(loaded(write_pack(dir / "c", "m", 7, 2), image) == first);        // the same sections in two files
    CHECK(loaded(write_pack(dir / "a", "m", 8), image).empty());            // other weights, same path and size
    write_pack(dir / "a", "m", 7);
    std::fstream old(image, std::ios::binary | std::ios::in | std::ios::out);
    old.seekp(8);
    old.put(1);
    old.close();
    CHECK(loaded(home, image).empty());                                     // an image of format version 1
    std::filesystem::remove_all(dir);
}

void test_a_failed_reply_leaves_the_session_as_it_was(bool chat_before) {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    if (chat_before) g.chat(0, 500, 300);
    g.pool.fail_decode = true;
    g.native(kSecond);
    g.pool.fail_decode = false;
    CHECK(g.ids("a") == first);
    CHECK(g.saved("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_an_undone_reply_leaves_the_session_as_it_was(bool chat_before) {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native("UNDO a");     // nothing to undo yet
    g.native(kFirst);
    g.native("UNDO a");     // the first reply: the session is empty again
    CHECK(g.ids("a").empty() && !g.rt->native_.find("a")->before);
    g.native(kFirst);
    const auto first = g.ids("a");
    if (chat_before) g.chat(0, 500, 300);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
    g.native("UNDO a");
    CHECK(g.ids("a") == first);
    CHECK(g.saved("a") == first);
    const int64_t before = g.pool.read;
    g.native("UNDO a");     // one reply goes back, no further
    CHECK(g.ids("a") == first);
    g.native(kSecond);
    CHECK(g.pool.read - before < 60);   // the state came back, the tokens were not read again
    g.native("KEEP a");
    CHECK(!g.rt->native_.find("a")->before);
    g.native("UNDO a");
    CHECK(g.ids("a") == undisturbed());
}

void test_a_session_goes_on_from_the_tokens_it_is_given() {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.native("DROP a");
    g.native("CREATE a 2048");
    std::string given = "TOKENS a";
    for (const int32_t t : first) given += " " + std::to_string(t);
    g.native(given);
    CHECK(g.ids("a") == first);
    g.native("TOKENS a 5 1000");        // 1000 is past the vocabulary
    g.native("TOKENS a 5 x");
    g.native("TOKENS a" + Engine::words(1, 2048));
    CHECK(g.ids("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
    CHECK(g.saved("a") == g.ids("a"));
}

void test_each_slot_keeps_its_own_session() {
    Engine g(2);
    g.native("CREATE a 2048");
    g.native("CREATE b 2048");
    g.native(kFirst);
    g.native("INFER b 8" + Engine::words(700, 150));
    CHECK(g.rt->native_.holds(0) && g.rt->native_.holds(1));
    const auto b = g.ids("b");
    g.chat(1, 500, 300);
    CHECK(g.rt->native_.holds(0) && !g.rt->native_.holds(1));
    CHECK(g.saved("b") == b);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
    g.native("INFER b 8 5 6 7");
    CHECK(g.saved("b") == g.ids("b") && g.ids("b").size() >= b.size() + 10);
}

void test_a_short_pool_takes_an_idle_session() {
    Engine g(2, 512);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.chat(1, 500, 400);   // does not fit beside the session
    CHECK(!g.rt->native_.holds(0) && g.cells(0).backed == 0);
    CHECK(g.saved("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_a_save_takes_no_whole_copy_where_the_cells_are_read_in_place() {
    const auto dir = std::filesystem::temp_directory_path();
    const std::string path = (dir / "basalt_native_session_a.kv").string();
    std::string image[2];
    for (const bool in_place : {false, true}) {
        g_in_place = in_place;
        Engine g(1);
        g.native("CREATE a 2048");
        g.native(kFirst);
        const auto first = g.ids("a");
        const int before = g.pool.copies;
        g.rt->guard_floor = 1ull << 60;   // no RAM for a whole copy
        g.native("SAVE a " + path);
        CHECK(std::filesystem::exists(path) == in_place);
        CHECK(g.pool.copies == before);
        g.rt->guard_floor = 0;
        g.native("SAVE a " + path);
        image[in_place] = Engine::contents(path);
        CHECK(!image[in_place].empty() && g.ids("a") == first);
        g.rt->guard_floor = 1ull << 60;
        g.native("DROP a");
        g.native("CREATE a 2048");
        g.native("LOAD a " + path);
        CHECK((g.ids("a") == first) == in_place);
        CHECK(std::filesystem::remove(path));
    }
    CHECK(image[0] == image[1]);
}

void test_a_reply_needs_no_ram_for_a_copy_of_the_session() {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.rt->guard_floor = 1ull << 60;
    const int before = g.pool.copies;
    g.pool.fail_decode = true;
    g.native(kSecond);
    g.pool.fail_decode = false;
    CHECK(g.ids("a") == first && !g.rt->native_.holds(0));
    g.native(kSecond);
    CHECK(g.pool.copies == before);
    CHECK(g.ids("a") == undisturbed());
}

void test_a_save_that_cannot_be_written_leaves_the_session_as_it_was() {
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto dir = std::filesystem::temp_directory_path() / "basalt_native_session_no_folder";
    std::filesystem::remove_all(dir);
    g.native("SAVE a " + (dir / "a.kv").string());
    CHECK(!std::filesystem::exists(dir));
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_a_load_that_fails_can_be_tried_again() {
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_native_session_again.kv").string();
    Engine g(2, 512);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.native("SAVE a " + path);
    const std::string image = Engine::contents(path);
    g.native("DROP a");
    g.native("CREATE a 2048");
    const auto refused = [&] {
        g.native("LOAD a " + path);
        CHECK(g.ids("a").empty() && !g.rt->native_.holds(0));
        CHECK(Engine::contents(path) == image);
    };
    g.cells(0).kv_trim(0);
    const int64_t room = std::exchange(g.pool.room, 0);
    refused();
    g.pool.room = room;
    g.pool.fail_copy = true;
    if (g_in_place) refused();
    g.pool.fail_copy = false;
    g.native("LOAD a " + path);
    std::filesystem::remove(path);
    CHECK(g.ids("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

void test_a_damaged_image_is_refused_wherever_the_damage_is() {
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_native_session_damaged.kv").string();
    const auto write = [&](const std::string& raw) {
        std::ofstream(path, std::ios::binary | std::ios::trunc).write(raw.data(), (std::streamsize) raw.size());
    };
    Engine g(1);
    g.native("CREATE a 2048");
    g.native(kFirst);
    const auto first = g.ids("a");
    g.native("SAVE a " + path);
    const std::string image = Engine::contents(path);
    CHECK(image.size() > 2 * first.size() * sizeof(int32_t));
    g.native("DROP a");
    g.native("CREATE a 2048");
    for (size_t at = 0; at < image.size(); at += 13) {
        std::string damaged = image;
        damaged[at] = (char) (damaged[at] ^ 0x10);
        write(damaged);
        g.native("LOAD a " + path);
        CHECK(g.ids("a").empty() && !g.rt->native_.holds(0));
        CHECK(Engine::contents(path) == damaged);
    }
    g.native(kFirst);   // the session answers after a refusal, from its own tokens alone
    CHECK(g.ids("a") == first);
    write(image);
    g.native("LOAD a " + path);
    std::filesystem::remove(path);
    CHECK(g.ids("a") == first);
    g.native(kSecond);
    CHECK(g.ids("a") == undisturbed());
}

/// A chat in RAM holds the session's text in other pieces. A chat's prompt would take that spelling; the session keeps its own.
void test_a_held_chat_does_not_respell_a_session() {
    Engine g(1);
    std::string e;
    CHECK(g.rt->text_tokenizer.load(R"({"a":1,"b":2,"ab":3,"c":4})", "", "[1,1,1,1,1]", e));
    g.opts.prompt_cache = 4;
    g.rt->conversations.emplace((size_t) 1 << 20, (size_t) 4);
    basalt::core::SavedConversation held;
    held.live.ids.assign(21, 3);
    held.live.ids[0] = 4;
    held.live.state_a = decltype(held.live.state_a)(sizeof(uint64_t));
    held.kv.resize(1);
    CHECK(g.rt->conversations->put(std::move(held), 0));
    std::vector<int32_t> spelled{4};
    std::string words = " 4";
    for (int i = 0; i < 20; ++i) { spelled.insert(spelled.end(), {1, 2}); words += " 1 2"; }
    spelled.push_back(4);
    g.native("CREATE a 2048");
    g.native("INFER a 4" + words + " 4");
    const auto ids = g.ids("a");
    CHECK(ids.size() > spelled.size() && std::equal(spelled.begin(), spelled.end(), ids.begin()));
}

void all_tests() {
    for (const int slots : {0, 1})
        for (const int tokens : {30, 300}) test_replies_are_the_same_after_a_chat(slots, tokens);
    test_a_chat_goes_on_after_a_reply();
    test_tokens_are_read_again_without_a_copy();
    test_a_load_ends_the_chat_in_its_slot();
    test_a_save_belongs_to_the_contents_of_its_pack();
    test_a_failed_reply_leaves_the_session_as_it_was(false);
    test_a_failed_reply_leaves_the_session_as_it_was(true);
    test_an_undone_reply_leaves_the_session_as_it_was(false);
    test_an_undone_reply_leaves_the_session_as_it_was(true);
    test_a_session_goes_on_from_the_tokens_it_is_given();
    test_each_slot_keeps_its_own_session();
    test_a_held_chat_does_not_respell_a_session();
    test_a_short_pool_takes_an_idle_session();
    test_a_reply_needs_no_ram_for_a_copy_of_the_session();
    test_a_save_that_cannot_be_written_leaves_the_session_as_it_was();
    test_a_load_that_fails_can_be_tried_again();
    test_a_damaged_image_is_refused_wherever_the_damage_is();
}

}  // namespace

int main() {
    for (const bool in_place : {false, true}) {
        g_in_place = in_place;
        all_tests();
    }
    test_a_save_takes_no_whole_copy_where_the_cells_are_read_in_place();
    std::printf("native_session_test: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
