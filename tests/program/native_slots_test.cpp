// tests/program/native_slots_test.cpp - which native session a slot's cells hold (header-only, CPU).
#include "program/serve/native_slots.hpp"

#include <cstdio>

using basalt::core::SavedConversation;
using basalt::program::serve::NativeSlots;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int run_native_slots_test() {
    NativeSlots slots;
    check(slots.free_slot(2) == 0, "the first slot is free");
    slots.add("a", 0, 64);
    check(slots.free_slot(1) == -1, "a one-slot engine has no second session");
    check(slots.free_slot(2) == 1, "the next session takes the next slot");
    slots.add("b", 1, 64, "client:7");
    check(slots.find("a") != nullptr && slots.find("c") == nullptr, "a session is found by its id");

    auto& a = *slots.find("a");
    auto& b = *slots.find("b");
    check(a.has_state() && !slots.holds(0), "a new session has nothing in its slot and nothing to read again");
    a.enter({});
    check(!slots.holds(0), "no tokens hold no cells");
    a.enter({1, 2, 3});
    check(slots.holds(0) && slots.holder(0) == &a && !slots.holds(1), "a reply leaves the session in its own slot");
    check(slots.holder_beside(1) == &a && slots.holder_beside(0) == nullptr, "only another slot's session makes room");

    SavedConversation copy;
    copy.live.ids = a.ids;
    a.leave(std::move(copy));
    check(!slots.holds(0) && slots.holder(0) == nullptr, "a chat in the slot ends the session's hold on the cells");
    check(a.ids.size() == 3 && a.has_state() && a.image->live.ids == a.ids, "its tokens and their copy stay");
    a.enter({1, 2, 3, 4});
    check(slots.holds(0) && !a.image, "the next reply replaces the copy");
    a.leave(std::nullopt);
    check(a.ids.size() == 4 && !a.has_state(), "without a copy only the tokens stay, to be read again");

    check(a.owner.empty() && b.owner == "client:7" && slots.all().size() == 2, "each session names its owner");

    b.enter({9});
    slots.drop("a");
    check(slots.free_slot(2) == 0 && slots.holds(1), "a drop frees that session's slot and no other");
    return failures ? 1 : 0;
}
