// include/basalt/core/file_ring.hpp - a model's own reads of the experts only the file holds, into a ring of host memory.
//
// Computing an expert from the mapped pack faults its pages in one after the other. A model that knows which experts it
// needs next reads them here instead (FileReads), each whole into a place of the ring. A place keeps its bytes until the
// ring comes round to it, so a second use soon after, or the RAM tier's own copy of the expert, takes them from memory.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// The stride of places for blobs of up to `bytes`, so that the reads land in them without a staging copy.
constexpr uint64_t file_place_bytes(uint64_t bytes) {
    constexpr uint64_t unit = platform::DirectFile::alignment();
    return (bytes + unit - 1) / unit * unit;
}

class FileRing {
public:
    /// `places` places of `stride` bytes at `base`, which stays the caller's; `path` and `fd` as in FileReads::open.
    bool open(const std::string& path, int fd, uint8_t* base, int places, uint64_t stride, std::string& err);
    /// The same in two steps, for a caller that sizes its memory by unbuffered(): the file, then the places.
    bool open(const std::string& path, int fd, std::string& err) { return reads_.open(path, fd, err); }
    void set_places(uint8_t* base, int places, uint64_t stride);
    bool is_open() const { return base_ != nullptr; }
    int places() const { return (int) places_.size(); }
    uint8_t* place(int i) const { return base_ + (size_t) i * stride_; }
    /// Whether the reads go around the OS file cache (FileReads::unbuffered), which then needs no room for them.
    bool unbuffered() const { return reads_.unbuffered(); }
    /// The reads into the places: one batch at a time, of the thread that claims.
    FileReads& reads() { return reads_; }

    /// A place for the bytes of the file at `off`, held until release(); nullptr when every place is held. `landed`: they
    /// are there already. Otherwise the caller reads them into it. One thread claims.
    uint8_t* claim(uint64_t off, bool& landed);
    /// The place that already has the bytes at `off`, held until release(); nullptr without one, or while half of
    /// the places are held: a claim always gets one once the claims before it are released. From any thread.
    const uint8_t* find(uint64_t off);
    /// Gives a hold back. `landed`: the bytes a claim was for are in the place.
    void release(const uint8_t* place, bool landed = true);
    /// Forgets every place's bytes, for a caller that fills the places itself. Nothing is held.
    void clear();

private:
    struct Place {
        uint64_t off = 0;
        int holds = 0;
        bool landed = false;
    };
    uint8_t* hold(size_t i);
    size_t landed_at(uint64_t off) const;   ///< places() without one

    FileReads reads_;
    uint8_t* base_ = nullptr;
    uint64_t stride_ = 0;
    std::mutex mu_;
    std::vector<Place> places_;
    std::unordered_map<uint64_t, size_t> landed_;   ///< the place that has the bytes at an offset
    size_t next_ = 0;
    size_t held_ = 0;             ///< places with a hold
};

}  // namespace basalt::core
