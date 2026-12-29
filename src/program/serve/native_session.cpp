// src/program/serve/native_session.cpp - named native sessions: create, list, infer, save, load, drop, and geometry.
#include "session_runtime.hpp"

#include "basalt/core/native_kv.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace basalt::program::serve {

namespace {

/// The pack by its contents: the SHA-256 over each section's name, size and recorded SHA-256. Paths, parts and offsets
/// stay out, so a pack keeps its id when it is moved, renamed or split.
std::string native_pack_id(const basalt::core::ModelFile& file) {
    std::vector<std::string> rows;
    for (const auto& s : file.sections())
        rows.push_back(s.name + '\0' + std::to_string(s.bytes) + '\0' + std::string(s.sha256.begin(), s.sha256.end()));
    std::sort(rows.begin(), rows.end());
    std::string all;
    for (const std::string& r : rows) all += r;
    return basalt::program::sha256_hex(all);
}

bool native_write_file(const std::string& path, const std::vector<uint8_t>& bytes, std::string& e) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { e = "cannot write the session image"; return false; }
    if (!bytes.empty()) out.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    if (!out) { e = "cannot write the session image"; return false; }
    return true;
}

bool native_read_file(const std::string& path, std::vector<uint8_t>& bytes, std::string& e) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { e = std::string(basalt::core::kNativeKvSizeMismatch) + ": truncated"; return false; }
    in.seekg(0, std::ios::end);
    const auto n = in.tellg();
    if (n < 0) { e = std::string(basalt::core::kNativeKvSizeMismatch) + ": truncated"; return false; }
    bytes.resize((size_t) n);
    in.seekg(0, std::ios::beg);
    if (!bytes.empty()) in.read((char*) bytes.data(), (std::streamsize) bytes.size());
    if (!in) { e = std::string(basalt::core::kNativeKvSizeMismatch) + ": truncated"; return false; }
    return true;
}

/// The refusal of a command: `code` is for programs, the rest for people.
void reply_err(const char* code, const std::string& e) {
    std::printf("NSESSION ERR code=%s %s\n", code, e.c_str());
    std::fflush(stdout);
}

constexpr const char* kCommands = "expected NSESSION CREATE/LIST/DROP/INFER/KEEP/UNDO/TOKENS/SAVE/LOAD";

std::string native_kv_format(const basalt::program::CommonOptions& o) {
    return o.kv.empty() ? std::string("default") : o.kv;
}

}  // namespace

basalt::core::NativeKvIdentity SessionRuntime::native_identity(int64_t n_ctx) const {
    basalt::core::NativeKvIdentity id;
    id.pack_id = native_pack_id(model_file);
    id.kv_format = native_kv_format(o);
    id.n_ctx = n_ctx;
    id.layer_lo = 0;
    id.layer_hi = model_.desc().n_layers;
    return id;
}

/// Slot `slot` for a native session about to write its cells: an idle chat there leaves for the tiers that take it, as
/// when the pool is short, and nothing goes on naming the cells as the chat's.
void SessionRuntime::native_claim_slot(int slot) {
    if ((size_t) slot < bs.size() && bs[(size_t) slot].cached) {
        bs[(size_t) slot].end_partial();
        pool_park(slot, false);
    } else if (slot == 0 && live_ok && !live.empty()) {
        pool_park(-1, false);
    }
    if (slot == 0 && (!live.empty() || !checks.empty())) clear_solo_book();
}

/// Slot `slot`'s cells are about to go to a chat, or back to the pool: the native session they hold leaves with a copy of
/// its state while RAM admits one. Its next reply or save uses the copy; without one the reply reads its tokens again.
void SessionRuntime::native_leave_cells(int slot) {
    NativeSession* s = native_.holder(slot);
    if (s == nullptr) return;
    ckd_finish();   // a turn checkpoint's state may still be on its way to the host
    const auto t0 = Clock::now();
    basalt::model::ModelSession& cells = *sessions_[(size_t) slot];
    const size_t need = cells.running_bytes() + cells.cells_bytes((int64_t) s->ids.size()) + s->ids.size() * sizeof(int32_t);
    std::optional<basalt::core::SavedConversation> copy;
    std::string why = "RAM is short";
    if (capture_admit(need, guard_park_floor())) {
        copy.emplace();
        if (!native_capture(*s, *copy, why)) copy.reset();
    }
    if (copy)
        basalt::log::info("basalt serve", "slot %d's native session of %zu tokens left its cells for RAM (%.0f MiB) in %.0f ms",
                          slot, s->ids.size(), (double) copy->bytes() / 1048576.0,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    else
        basalt::log::warn("basalt serve", "slot %d's native session of %zu tokens lost its cells (%s): its next reply reads "
                          "them again", slot, s->ids.size(), why.c_str());
    s->leave(std::move(copy));
}

/// A native session in another slot than `keep` gives its cells back, for a request no idle chat could make room for.
bool SessionRuntime::native_give_room(int keep) {
    const NativeSession* s = native_.holder_beside(keep);
    if (s == nullptr || s->slot == native_slot_) return false;
    const int slot = s->slot;
    native_leave_cells(slot);
    sessions_[(size_t) slot]->kv_trim(0);
    sessions_[(size_t) slot]->trim_kv(0);
    return true;
}

bool SessionRuntime::native_capture(const NativeSession& s, basalt::core::SavedConversation& image, std::string& e) {
    const int active = active_;
    set_active(s.slot);
    const bool ok = s.ids.empty() || capture(image, s.ids, {}, {}, true, e);
    set_active(active);
    image.layer_lo = 0;
    image.layer_hi = model_.desc().n_layers;
    return ok;
}

/// `image` into the session's own slot, which native_claim_slot emptied. A failure leaves its tokens as they were and its
/// cells to no one.
bool SessionRuntime::native_restore(NativeSession& s, const basalt::core::SavedConversation& image, std::string& e) {
    s.in_cells = false;
    const int64_t positions = (int64_t) image.live.ids.size();
    if (positions == 0) {
        s.enter({});
        return true;
    }
    const int active = active_;
    set_active(s.slot);
    if (!running_state_fits(positions, image.live.state_a.size())) {
        e = std::string(basalt::core::kNativeKvSizeMismatch) + ": running-state length";
        set_active(active);
        return false;
    }
    basalt::model::Result r = pool_back(s.slot, positions, s.slot != 0);
    if (r.ok()) r = session().restore_cells(image.kv, positions);
    if (r.ok()) r = restore_running_from(image.live.state_a, positions);
    if (r.ok()) r = session().set_history(image.live.ids.data(), positions);
    set_active(active);
    if (!r.ok()) { e = r.message; return false; }
    s.enter(image.live.ids);
    return true;
}

/// The request in `line` in the session's slot, as the solo session's or as an SGEN's; `tokens` gets what the slot's cells
/// hold after it. The books it ran on are emptied: the cells are the native session's, not an idle chat's.
Flow SessionRuntime::native_request(const NativeSession& s, std::vector<int32_t>& tokens) {
    std::vector<int32_t> held = s.in_cells ? s.ids : std::vector<int32_t>{};
    native_infer_ = true;
    native_slot_ = s.slot;
    if (s.slot > 0) {
        BSlot& sl = bs[(size_t) s.slot];
        sl.cached = !held.empty();
        sl.cvec = cvec_cached;
        sl.ids = std::move(held);
        sl.imgs.clear();
        sl.checks.clear();
        solo_slot = s.slot;
    } else {
        live = std::move(held);
        live_ok = !live.empty();
        live_imgs.clear();
        checks.clear();
    }
    const Flow flow = run_request();
    ckd_finish();   // a checkpoint save may still be landing in the chain cleared below
    if (s.slot > 0) {
        BSlot& sl = bs[(size_t) s.slot];
        tokens = std::move(sl.ids);
        sl.cached = false;
        sl.ids.clear();
        sl.imgs.clear();
        sl.checks.clear();
        solo_slot = -1;
    } else {
        tokens = std::move(live);
    }
    if (s.slot == 0 || flow == Flow::error) {   // an error leaves the slot's request before the solo book is back
        live.clear();
        live_imgs.clear();
        live_ok = false;
        checks.clear();
    }
    set_active(0);
    native_infer_ = false;
    native_slot_ = -1;
    return flow;
}

/// The session as it was at `turn`. Where its state is missing or RAM will not give it back, the next reply reads the tokens.
void SessionRuntime::native_go_back(NativeSession& s, NativeSession::Turn turn) {
    std::string e;
    s.before.reset();
    s.ids = std::move(turn.ids);
    s.leave(std::nullopt);
    if (!turn.image) return;
    native_claim_slot(s.slot);
    if (!native_restore(s, *turn.image, e)) s.leave(std::move(turn.image));
}

void SessionRuntime::native_infer(NativeSession& s, int64_t max_new, const std::string& rest) {
    std::string keys;
    std::vector<int32_t> add;
    {
        std::string tok;
        std::istringstream in(rest);
        while (in >> tok) {
            if (tok.find('=') != std::string::npos) keys += " " + tok;
            else add.push_back((int32_t) std::strtol(tok.c_str(), nullptr, 10));
        }
    }
    if (add.empty()) { reply_err("bad_request", "empty prompt"); return; }
    s.before.reset();
    const size_t prompt = s.ids.size() + add.size();
    if ((int64_t) prompt + max_new > std::min<int64_t>(s.n_ctx, o.max_context)) {
        std::printf("ERR WINDOW_EXCEEDED context_overflow prompt=%zu max_new=%lld context=%lld: WINDOW_EXCEEDED\n",
                    prompt, (long long) max_new, (long long) s.n_ctx);
        std::fflush(stdout);
        return;
    }
    std::string e;
    native_claim_slot(s.slot);
    std::optional<basalt::core::SavedConversation> before;   // the state a failed reply goes back to
    if (s.in_cells) {
        before.emplace();
        if (!native_capture(s, *before, e)) { reply_err("engine_error", e); return; }
    } else if (s.image) {
        before = std::move(s.image);
        s.image.reset();
        if (!native_restore(s, *before, e))
            basalt::log::warn("basalt serve", "slot %d's native session could not come back from RAM (%s): its %zu tokens are "
                              "read again", s.slot, e.c_str(), s.ids.size());
    }
    line = "GEN " + std::to_string(max_new) + keys;
    for (const int32_t t : s.ids) line += " " + std::to_string(t);
    for (const int32_t t : add) line += " " + std::to_string(t);
    std::vector<int32_t> tokens;
    const Flow flow = native_request(s, tokens);
    NativeSession::Turn turn{std::move(s.ids), std::move(before)};
    if (flow != Flow::error && tokens.size() >= prompt) {
        s.enter(std::move(tokens));
        s.before = std::move(turn);
        return;
    }
    native_go_back(s, std::move(turn));
}

void SessionRuntime::native_command(const std::string& cmd) {
    if (cmd.rfind("GEOMETRY", 0) == 0) {
        const auto geom = session().native_geom();
        const int64_t attn = geom.attention_layers > 0 ? geom.attention_layers : model_.desc().n_layers;
        const int64_t gdn = geom.gdn_layers;
        const size_t kv_one = basalt::core::native_kv_bytes_per_token(
            [this](int64_t n) { return session().cells_bytes(n); }, o.max_context);
        uint64_t pack = model_file.pack_bytes();
        if (pack == 0) basalt::platform::file_size(o.model, pack);
        uint64_t vram = 0;
        for (const CardFacts& c : card_facts())
            if (c.expert_bytes > 0) vram += (uint64_t) c.expert_bytes;
        const int64_t training = basalt::core::native_training_ctx(model_.desc().context_length, model_file.meta(),
                                                                  model_.desc().arch);
        std::printf("GEOMETRY arch=%s training_ctx=%lld attention_layers=%lld gdn_layers=%lld kv_heads=%lld "
                    "head_dim=%lld kv_format=%s kv_bytes_per_token=%zu running_bytes=%zu weights_vram_bytes=%llu "
                    "weights_ram_bytes=%llu slots=%zu window=%lld\n",
                    model_.desc().arch.c_str(), (long long) training, (long long) attn,
                    (long long) gdn, (long long) geom.kv_heads, (long long) geom.head_dim, native_kv_format(o).c_str(),
                    kv_one, session().running_bytes(), (unsigned long long) vram, (unsigned long long) pack,
                    sessions_.size(), (long long) o.max_context);
        std::fflush(stdout);
        return;
    }
    std::istringstream in(cmd);
    std::string tag, op, id;
    in >> tag >> op >> id;
    if (tag != "NSESSION" || op.empty()) { reply_err("bad_request", kCommands); return; }
    std::string e;
    if (op == "LIST") {
        std::string all;
        for (const auto& [name, s] : native_.all())
            all += " id=" + name + ",n_ctx=" + std::to_string(s.n_ctx) + ",tokens=" + std::to_string(s.ids.size()) + ",owner=" + s.owner;
        std::printf("NSESSION OK LIST%s\n", all.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "CREATE") {
        int64_t n_ctx = 0;
        std::string owner;
        in >> n_ctx >> owner;
        if (id.empty() || n_ctx < 1) { reply_err("bad_request", "NSESSION CREATE <id> <n_ctx> [owner]"); return; }
        if (n_ctx > o.max_context) { reply_err("window_exceeded", "WINDOW_EXCEEDED: n_ctx exceeds the engine context"); return; }
        if (native_.find(id) != nullptr) { reply_err("session_exists", "native session already exists"); return; }
        const int slot = native_.free_slot(sessions_.size());
        if (slot < 0) { reply_err("no_free_slot", "no free native slot"); return; }
        native_.add(id, slot, n_ctx, owner);
        std::printf("NSESSION OK CREATE %s n_ctx=%lld kv_bytes=0 running_bytes=%zu\n", id.c_str(), (long long) n_ctx,
                    sessions_[(size_t) slot]->running_bytes());
        std::fflush(stdout);
        return;
    }
    NativeSession* const found = native_.find(id);
    if (found == nullptr) { reply_err("session_not_found", "unknown native session"); return; }
    NativeSession& s = *found;
    if (op == "DROP") {
        native_.drop(id);
        std::printf("NSESSION OK DROP %s\n", id.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "KEEP") {   // the last reply stands: the answer names the tokens it added, prompt and all
        if (!s.before) { reply_err("bad_request", "no reply to keep"); return; }
        std::string added;
        for (size_t i = s.before->ids.size(); i < s.ids.size(); ++i) added += " " + std::to_string(s.ids[i]);
        s.before.reset();
        std::printf("NSESSION OK KEEP %s%s\n", id.c_str(), added.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "UNDO") {
        if (!s.before) { reply_err("bad_request", "no reply to undo"); return; }
        native_go_back(s, std::move(*s.before));
        std::printf("NSESSION OK UNDO %s\n", id.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "TOKENS") {   // the session holds these from now on, and its next reply reads them
        std::vector<int32_t> ids;
        for (long long t = 0; in >> t;) {
            if (t < 0 || t >= model_.desc().n_vocab) { reply_err("bad_request", "a token outside the vocabulary"); return; }
            ids.push_back((int32_t) t);
        }
        if (!in.eof()) { reply_err("bad_request", "NSESSION TOKENS <id> <ids>"); return; }
        if ((int64_t) ids.size() >= std::min<int64_t>(s.n_ctx, o.max_context)) {
            reply_err("window_exceeded", "WINDOW_EXCEEDED: the tokens fill the session's context");
            return;
        }
        native_go_back(s, {std::move(ids), std::nullopt});
        std::printf("NSESSION OK TOKENS %s\n", id.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "SAVE") {
        std::string path;
        in >> path;
        if (path.empty()) { reply_err("bad_request", "NSESSION SAVE <id> <path>"); return; }
        if (!s.has_state()) {
            reply_err("state_not_held", "a chat took the session's cells and RAM kept no copy; its next reply reads its tokens again");
            return;
        }
        basalt::core::SavedConversation image;
        if (!s.image && !native_capture(s, image, e)) { reply_err("engine_error", e); return; }
        const auto packed = basalt::core::native_kv_pack(
            basalt::core::native_kv_from_saved(s.image ? *s.image : image, native_identity(s.n_ctx)));
        if (!native_write_file(path, packed, e)) { reply_err("engine_error", e); return; }
        std::printf("NSESSION OK SAVE %s bytes=%zu\n", id.c_str(), packed.size());
        std::fflush(stdout);
        return;
    }
    if (op == "LOAD") {
        std::string path;
        in >> path;
        if (path.empty()) { reply_err("bad_request", "NSESSION LOAD <id> <path>"); return; }
        uint64_t file_bytes = 0;
        basalt::platform::file_size(path, file_bytes);
        if (!capture_admit(2 * file_bytes, guard_park_floor())) {   // the file's bytes and the state unpacked from them
            reply_err("engine_error", "RAM is short for the session image");
            return;
        }
        std::vector<uint8_t> bytes;
        if (!native_read_file(path, bytes, e)) { reply_err("size_mismatch", e); return; }
        basalt::core::NativeKvImage peek;
        std::string ignore;
        const auto ident = native_identity(s.n_ctx);
        if (!basalt::core::native_kv_unpack(bytes.data(), bytes.size(), ident, 0, peek, ignore)) {
            reply_err("size_mismatch", ignore.empty() ? std::string(basalt::core::kNativeKvSizeMismatch) : ignore);
            return;
        }
        std::vector<uint8_t>().swap(bytes);
        if (!peek.ids.empty()) {
            basalt::model::ModelSession& cells = *sessions_[(size_t) s.slot];
            size_t running_want = cells.running_bytes();
            basalt::core::RunningState rs;
            if (cells.running_state((int64_t) peek.ids.size(), false, rs).ok()) running_want = rs.bytes();
            if (peek.running.size() != running_want) {
                reply_err("size_mismatch", std::string(basalt::core::kNativeKvSizeMismatch) + ": running-state length");
                return;
            }
        }
        basalt::core::SavedConversation saved;
        basalt::core::native_kv_to_saved(std::move(peek), saved);
        native_claim_slot(s.slot);
        if (!native_restore(s, saved, e)) {
            if (e.find(basalt::core::kNativeKvSizeMismatch) == std::string::npos)
                e = std::string(basalt::core::kNativeKvSizeMismatch) + ": " + e;
            reply_err("size_mismatch", e);
            return;
        }
        std::printf("NSESSION OK LOAD %s\n", id.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "INFER") {
        long long max_new = 0;
        in >> max_new;
        std::string rest;
        std::getline(in, rest);
        if (max_new < 1) { reply_err("bad_request", "NSESSION INFER <id> <max_new> [k=v ...] <ids>"); return; }
        native_infer(s, max_new, rest);
        return;
    }
    reply_err("bad_request", kCommands);
}

}  // namespace basalt::program::serve
