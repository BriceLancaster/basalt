// src/core/file_ring.cpp - a model's own reads of the experts only the file holds, into a ring of host memory.
#include "basalt/core/file_ring.hpp"

#include <algorithm>

namespace basalt::core {

bool FileRing::open(const std::string& path, int fd, uint8_t* base, int places, uint64_t stride, std::string& err) {
    if (!reads_.open(path, fd, err)) return false;
    base_ = base;
    stride_ = stride;
    places_.assign((size_t) places, {});
    return true;
}

uint8_t* FileRing::hold(size_t i) {
    if (places_[i].holds++ == 0) ++held_;
    return place((int) i);
}

size_t FileRing::landed_at(uint64_t off) const {
    size_t i = 0;
    while (i < places_.size() && !(places_[i].landed && places_[i].off == off)) ++i;
    return i;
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
    Place& p = places_[(size_t) (place - base_) / stride_];
    p.landed = p.landed || landed;
    if (--p.holds == 0) --held_;
}

void FileRing::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    for (Place& p : places_) p.landed = false;
}

}  // namespace basalt::core
