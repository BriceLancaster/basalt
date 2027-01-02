// src/core/file_ring.cpp - a model's own reads of the experts only the file holds, into a ring of host memory.
#include "basalt/core/file_ring.hpp"

#include <algorithm>

namespace basalt::core {

bool FileRing::open(const std::string& path, int fd, uint8_t* base, int places, uint64_t stride, std::string& err) {
    if (!open(path, fd, err)) return false;
    set_places(base, places, stride);
    return true;
}

void FileRing::set_places(uint8_t* base, int places, uint64_t stride) {
    std::lock_guard<std::mutex> lk(mu_);
    base_ = base;
    stride_ = stride;
    places_.assign((size_t) places, {});
    landed_.clear();
    next_ = held_ = 0;
}

uint8_t* FileRing::hold(size_t i) {
    if (places_[i].holds++ == 0) ++held_;
    return place((int) i);
}

size_t FileRing::landed_at(uint64_t off) const {
    const auto it = landed_.find(off);
    return it == landed_.end() ? places_.size() : it->second;
}

uint8_t* FileRing::claim(uint64_t off, bool& landed) {
    std::lock_guard<std::mutex> lk(mu_);
    if (const size_t i = landed_at(off); i < places_.size()) {
        landed = true;
        return hold(i);
    }
    landed = false;
    if (held_ == places_.size()) return nullptr;
    while (places_[next_].holds > 0) next_ = (next_ + 1) % places_.size();
    const size_t i = next_;
    next_ = (next_ + 1) % places_.size();
    if (places_[i].landed && landed_at(places_[i].off) == i) landed_.erase(places_[i].off);
    places_[i] = {off, 0, false};
    return hold(i);
}

const uint8_t* FileRing::find(uint64_t off) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t i = landed_at(off);
    return i < places_.size() && held_ < places_.size() / 2 ? hold(i) : nullptr;
}

void FileRing::release(const uint8_t* place, bool landed) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t i = (size_t) (place - base_) / stride_;
    Place& p = places_[i];
    if (landed && !p.landed) {
        p.landed = true;
        landed_[p.off] = i;
    }
    if (--p.holds == 0) --held_;
}

void FileRing::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    for (Place& p : places_) p.landed = false;
    landed_.clear();
}

}  // namespace basalt::core
