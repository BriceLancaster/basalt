// src/core/file_visit.cpp - one layer's experts that only the file holds, computed as their reads land.
#include "basalt/core/file_visit.hpp"

namespace basalt::core {

bool FileVisit::run(FileRing& ring, const std::vector<Want>& wants,
                    const std::function<void(const std::vector<Landed>&)>& run, std::string& err) {
    using State = FileReads::State;
    if (states_ < wants.size()) {
        states_ = wants.size() * 2;
        state_ = std::make_unique<FileReads::ReadState[]>(states_);
    }
    place_.assign(wants.size(), nullptr);
    landed_.clear();
    bool own_work = true;
    size_t first = 0;
    do {
        reads_.clear();
        held_.clear();
        size_t last = first;
        for (; last < wants.size(); ++last) {
            bool landed = false;
            uint8_t* p = ring.claim(wants[last].off, landed);
            if (p == nullptr) break;
            held_.push_back(p);
            place_[last] = p;
            state_[last].store(landed ? State::Ready : State::Pending, std::memory_order_relaxed);
            if (!landed) reads_.push_back({wants[last].off, wants[last].bytes, p, &state_[last]});
        }
        if (last == first && first < wants.size()) {
            err = "no free place for an expert read from the file";
            if (own_work) run({});
            return false;
        }
        if (!reads_.empty()) ring.reads().start(reads_);
        if (own_work) run({});
        own_work = false;
        bool ok = true;
        for (;;) {
            const FileReads::ReadState* pending = nullptr;
            landed_.clear();
            for (size_t i = first; i < last; ++i) {
                if (place_[i] == nullptr) continue;
                if (state_[i].load(std::memory_order_acquire) == State::Ready) {
                    landed_.push_back({i, place_[i]});
                    place_[i] = nullptr;
                } else if (pending == nullptr) {
                    pending = &state_[i];
                }
            }
            if (!landed_.empty()) run(landed_);
            else if (pending == nullptr) break;
            else if (!ring.reads().wait_one(*pending, err)) {
                ok = false;
                break;
            }
        }
        if (!reads_.empty()) ok = ring.reads().wait(err) && ok;
        for (size_t i = first; i < last; ++i) {
            ring.release(held_[i - first], state_[i].load(std::memory_order_acquire) == State::Ready);
        }
        if (!ok) return false;
        first = last;
    } while (first < wants.size());
    return true;
}

}  // namespace basalt::core
