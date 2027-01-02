// src/program/serve/native_slots.hpp - the named native sessions, and where each one's tokens are (header-only, CPU).
//
// A native session keeps its slot from create to drop, but a chat may run in that slot in between, and the cells then
// hold the chat. Only `in_cells` says that the slot's cells are the session's: whoever writes or trims a slot's cells
// asks for its holder first, and the holder leaves with a copy of its state when RAM takes one.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

struct NativeSession {
    int slot = 0;
    int64_t n_ctx = 0;
    std::string owner;                                    ///< who made it, as the client named itself; may be empty
    std::vector<int32_t> ids;
    bool in_cells = false;                                ///< the slot's cells and running state hold `ids`
    std::optional<basalt::core::SavedConversation> image; ///< the state of `ids`, kept while they are not in the cells
    /// What the session held before its last reply: the tokens, and their state where the engine had it.
    struct Turn {
        std::vector<int32_t> ids;
        std::optional<basalt::core::SavedConversation> image;
    };
    std::optional<Turn> before;                           ///< from a reply's DONE to its KEEP or UNDO

    /// Its cells hold `tokens` now; a copy of an earlier state is of no more use.
    void enter(std::vector<int32_t> tokens) {
        ids = std::move(tokens);
        in_cells = !ids.empty();
        image.reset();
        before.reset();
    }
    /// Its cells go to someone else. Without a copy the next reply reads `ids` again.
    void leave(std::optional<basalt::core::SavedConversation> copy) {
        in_cells = false;
        image = std::move(copy);
    }
    /// Whether its state can be written out without reading `ids` again.
    bool has_state() const { return ids.empty() || in_cells || image.has_value(); }
};

class NativeSlots {
public:
    NativeSession* find(const std::string& id) {
        const auto it = by_id_.find(id);
        return it == by_id_.end() ? nullptr : &it->second;
    }
    void add(const std::string& id, int slot, int64_t n_ctx, std::string owner = {}) {
        NativeSession s;
        s.slot = slot;
        s.n_ctx = n_ctx;
        s.owner = std::move(owner);
        by_id_.insert_or_assign(id, std::move(s));
    }
    void drop(const std::string& id) { by_id_.erase(id); }
    const std::map<std::string, NativeSession>& all() const { return by_id_; }

    /// The first of `slots` slots that no session keeps, -1 when all are kept.
    int free_slot(size_t slots) const {
        std::vector<char> used(slots, 0);
        for (const auto& [_, s] : by_id_)
            if ((size_t) s.slot < slots) used[(size_t) s.slot] = 1;
        for (size_t i = 0; i < slots; ++i)
            if (!used[i]) return (int) i;
        return -1;
    }
    /// The session whose tokens slot `slot`'s cells hold, or null.
    NativeSession* holder(int slot) {
        for (auto& [_, s] : by_id_)
            if (s.slot == slot && s.in_cells) return &s;
        return nullptr;
    }
    bool holds(int slot) const {
        for (const auto& [_, s] : by_id_)
            if (s.slot == slot && s.in_cells) return true;
        return false;
    }
    /// A session whose cells could make room for slot `slot`, or null.
    NativeSession* holder_beside(int slot) {
        for (auto& [_, s] : by_id_)
            if (s.slot != slot && s.in_cells) return &s;
        return nullptr;
    }

private:
    std::map<std::string, NativeSession> by_id_;
};

}  // namespace basalt::program::serve
