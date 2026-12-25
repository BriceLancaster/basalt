// src/program/serve/native_session.cpp - named native sessions: create, infer, save, load, drop, and geometry.
#include "session_runtime.hpp"

#include "basalt/core/native_kv.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace basalt::program::serve {

namespace {

std::string native_pack_id(const basalt::program::CommonOptions& o, const basalt::core::ModelFile& file) {
    uint64_t bytes = file.pack_bytes();
    if (bytes == 0) basalt::platform::file_size(o.model, bytes);
    return o.model + "|" + std::to_string(bytes);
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

std::string native_kv_format(const basalt::program::CommonOptions& o) {
    return o.kv.empty() ? std::string("default") : o.kv;
}

}  // namespace

basalt::core::NativeKvIdentity SessionRuntime::native_identity(int64_t n_ctx) const {
    basalt::core::NativeKvIdentity id;
    id.pack_id = native_pack_id(o, model_file);
    id.kv_format = native_kv_format(o);
    id.n_ctx = n_ctx;
    id.layer_lo = 0;
    id.layer_hi = model_.desc().n_layers;
    return id;
}

int SessionRuntime::native_free_slot() const {
    std::vector<char> used(sessions_.size(), 0);
    for (const auto& [_, s] : native_) used[(size_t) s.slot] = 1;
    for (size_t i = 0; i < used.size(); ++i)
        if (!used[i]) return (int) i;
    return -1;
}

bool SessionRuntime::native_bind(const std::string& id, std::string& e) {
    auto it = native_.find(id);
    if (it == native_.end()) { e = "unknown native session"; return false; }
    set_active(it->second.slot);
    live = it->second.ids;
    live_imgs.clear();
    live_ok = !live.empty();
    checks.clear();
    return true;
}

bool SessionRuntime::native_capture(NativeSession& s, basalt::core::SavedConversation& image, std::string& e) {
    set_active(s.slot);
    live = s.ids;
    live_imgs.clear();
    const std::vector<ConvCheckpoint> none;
    if (s.ids.empty()) {
        image = {};
        image.layer_lo = 0;
        image.layer_hi = model_.desc().n_layers;
        return true;
    }
    if (!capture(image, s.ids, {}, none, true, e, nullptr, false)) return false;
    image.layer_lo = 0;
    image.layer_hi = model_.desc().n_layers;
    return true;
}

bool SessionRuntime::native_restore(NativeSession& s, const basalt::core::SavedConversation& image, std::string& e) {
    set_active(s.slot);
    const int64_t positions = (int64_t) image.live.ids.size();
    if (positions == 0) {
        s.ids.clear();
        live.clear();
        live_ok = false;
        return true;
    }
    if (!running_state_fits(positions, image.live.state_a.size())) {
        e = std::string(basalt::core::kNativeKvSizeMismatch) + ": running-state length";
        return false;
    }
    basalt::model::Result r = session().restore_cells(image.kv, positions);
    if (r.ok()) r = restore_running_from(image.live.state_a, positions);
    if (r.ok()) r = session().set_history(image.live.ids.data(), positions);
    if (!r.ok()) { e = r.message; return false; }
    s.ids = image.live.ids;
    live = s.ids;
    live_ok = true;
    return true;
}

void SessionRuntime::native_command(const std::string& cmd) {
    auto reply_err = [](const std::string& e) {
        std::printf("NSESSION ERR %s\n", e.c_str());
        std::fflush(stdout);
    };
    if (cmd.rfind("GEOMETRY", 0) == 0) {
        const auto geom = session().native_geom();
        const int64_t attn = geom.attention_layers > 0 ? geom.attention_layers : model_.desc().n_layers;
        const int64_t gdn = geom.gdn_layers;
        size_t kv_one = session().cells_bytes(1);
        if (kv_one == 0) kv_one = session().cells_bytes(16) / 16;
        uint64_t pack = model_file.pack_bytes();
        if (pack == 0) basalt::platform::file_size(o.model, pack);
        uint64_t vram = 0;
        for (const CardFacts& c : card_facts())
            if (c.expert_bytes > 0) vram += (uint64_t) c.expert_bytes;
        const int64_t training = basalt::core::native_training_ctx(model_.desc().context_length, model_file.meta(),
                                                                  model_.desc().arch);
        std::printf("GEOMETRY arch=%s training_ctx=%lld attention_layers=%lld gdn_layers=%lld kv_heads=%lld "
                    "head_dim=%lld kv_format=%s kv_bytes_per_token=%zu running_bytes=%zu weights_vram_bytes=%llu "
                    "weights_ram_bytes=%llu\n",
                    model_.desc().arch.c_str(), (long long) training, (long long) attn,
                    (long long) gdn, (long long) geom.kv_heads, (long long) geom.head_dim, native_kv_format(o).c_str(),
                    kv_one, session().running_bytes(), (unsigned long long) vram, (unsigned long long) pack);
        std::fflush(stdout);
        return;
    }
    std::istringstream in(cmd);
    std::string tag, op, id;
    in >> tag >> op >> id;
    if (tag != "NSESSION" || op.empty()) { reply_err("expected NSESSION CREATE/DROP/INFER/SAVE/LOAD"); return; }
    std::string e;
    if (op == "CREATE") {
        int64_t n_ctx = 0;
        in >> n_ctx;
        if (id.empty() || n_ctx < 1) { reply_err("NSESSION CREATE <id> <n_ctx>"); return; }
        if (n_ctx > o.max_context) { reply_err("WINDOW_EXCEEDED: n_ctx exceeds the engine context"); return; }
        if (native_.count(id)) { reply_err("native session already exists"); return; }
        const int slot = native_free_slot();
        if (slot < 0) { reply_err("no free native slot"); return; }
        NativeSession s;
        s.slot = slot;
        s.n_ctx = n_ctx;
        native_[id] = s;
        set_active(slot);
        live.clear();
        live_ok = false;
        std::printf("NSESSION OK CREATE %s n_ctx=%lld kv_bytes=0 running_bytes=%zu\n", id.c_str(), (long long) n_ctx,
                    session().running_bytes());
        std::fflush(stdout);
        return;
    }
    auto it = native_.find(id);
    if (it == native_.end()) { reply_err("unknown native session"); return; }
    NativeSession& s = it->second;
    if (op == "DROP") {
        native_.erase(it);
        std::printf("NSESSION OK DROP %s\n", id.c_str());
        std::fflush(stdout);
        return;
    }
    if (op == "SAVE") {
        std::string path;
        in >> path;
        if (path.empty()) { reply_err("NSESSION SAVE <id> <path>"); return; }
        basalt::core::SavedConversation image;
        if (!native_capture(s, image, e)) { reply_err(e); return; }
        const auto packed = basalt::core::native_kv_pack(
            basalt::core::native_kv_from_saved(image, native_identity(s.n_ctx)));
        if (!native_write_file(path, packed, e)) { reply_err(e); return; }
        std::printf("NSESSION OK SAVE %s bytes=%zu\n", id.c_str(), packed.size());
        std::fflush(stdout);
        return;
    }
    if (op == "LOAD") {
        std::string path;
        in >> path;
        if (path.empty()) { reply_err("NSESSION LOAD <id> <path>"); return; }
        std::vector<uint8_t> bytes;
        if (!native_read_file(path, bytes, e)) { reply_err(e); return; }
        basalt::core::NativeKvImage peek;
        std::string ignore;
        const auto ident = native_identity(s.n_ctx);
        if (!basalt::core::native_kv_unpack(bytes.data(), bytes.size(), ident, 0, peek, ignore)) {
            reply_err(ignore.empty() ? std::string(basalt::core::kNativeKvSizeMismatch) : ignore);
            return;
        }
        if (!peek.ids.empty()) {
            size_t running_want = session().running_bytes();
            basalt::core::RunningState rs;
            set_active(s.slot);
            if (session().running_state((int64_t) peek.ids.size(), false, rs).ok()) running_want = rs.bytes();
            if (peek.running.size() != running_want) {
                reply_err(std::string(basalt::core::kNativeKvSizeMismatch) + ": running-state length");
                return;
            }
        }
        basalt::core::SavedConversation saved;
        basalt::core::native_kv_to_saved(peek, saved);
        if (!native_restore(s, saved, e)) {
            if (e.find(basalt::core::kNativeKvSizeMismatch) == std::string::npos)
                e = std::string(basalt::core::kNativeKvSizeMismatch) + ": " + e;
            reply_err(e);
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
        if (max_new < 1) { reply_err("NSESSION INFER <id> <max_new> [k=v ...] <ids>"); return; }
        std::vector<int32_t> add;
        {
            std::string tok;
            std::istringstream ids_in(rest);
            while (ids_in >> tok) {
                if (tok.find('=') != std::string::npos) continue;
                add.push_back((int32_t) std::strtol(tok.c_str(), nullptr, 10));
            }
        }
        if (add.empty()) { reply_err("empty prompt"); return; }
        const int64_t need = (int64_t) s.ids.size() + (int64_t) add.size() + max_new;
        if (need > s.n_ctx || need > o.max_context) {
            std::printf("ERR WINDOW_EXCEEDED context_overflow prompt=%zu max_new=%lld context=%lld: WINDOW_EXCEEDED\n",
                        s.ids.size() + add.size(), max_new, (long long) s.n_ctx);
            std::fflush(stdout);
            return;
        }
        basalt::core::SavedConversation rollback;
        const bool had = !s.ids.empty();
        if (had && !native_capture(s, rollback, e)) { reply_err(e); return; }
        if (!native_bind(id, e)) { reply_err(e); return; }
        native_infer_ = true;
        std::string gen = "GEN " + std::to_string(max_new);
        // sampling keys from the INFER line, then the continuation ids: live tokens followed by the new prompt
        {
            std::istringstream keys(rest);
            std::string tok;
            while (keys >> tok)
                if (tok.find('=') != std::string::npos) gen += " " + tok;
        }
        for (int32_t t : s.ids) gen += " " + std::to_string(t);
        for (int32_t t : add) gen += " " + std::to_string(t);
        line = gen;
        const Flow flow = run_request();
        native_infer_ = false;
        const bool failed = flow == Flow::error || live.size() < s.ids.size() + add.size();
        if (failed) {
            std::string re;
            if (had) native_restore(s, rollback, re);
            else { s.ids.clear(); live.clear(); live_ok = false; }
        } else {
            s.ids = live;
        }
        return;
    }
    reply_err("expected NSESSION CREATE/DROP/INFER/SAVE/LOAD");
}

}  // namespace basalt::program::serve
