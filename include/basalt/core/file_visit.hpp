// include/basalt/core/file_visit.hpp - one layer's experts that only the file holds, read into a FileRing and computed as
// they land.
#pragma once

#include "basalt/core/file_ring.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

class FileVisit {
public:
    /// An expert's bytes in the file.
    struct Want {
        uint64_t off = 0, bytes = 0;
    };
    /// A want whose bytes are at `bytes` until the callback that hands it over returns.
    struct Landed {
        size_t want = 0;
        const uint8_t* bytes = nullptr;
    };

    /// Reads every want through the ring and hands each to `run` once, as it lands.  `run` is called first with none:
    /// the caller's other work runs then, beside the reads.  More wants than the ring has places for take several rounds.
    /// False (with `err`) when a read failed: the wants handed over are done, the others are not.  One thread at a time.
    bool run(FileRing& ring, const std::vector<Want>& wants, const std::function<void(const std::vector<Landed>&)>& run,
             std::string& err);

private:
    std::unique_ptr<FileReads::ReadState[]> state_;
    size_t states_ = 0;
    std::vector<const uint8_t*> place_;   ///< this round's, by want; nullptr once computed
    std::vector<uint8_t*> held_;
    std::vector<FileReads::Blob> reads_;
    std::vector<Landed> landed_;
};

}  // namespace basalt::core
