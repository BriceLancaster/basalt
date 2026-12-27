// include/basalt/core/q2_refill.hpp - the Q2_0 conversion of a refill batch, once its MXFP4 reads have landed.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cstddef>
#include <vector>

namespace basalt::core {

/// Converts each landed blob of `batch` into its expert's RAM place and empties the batch: the tier waits for its reads
/// more than once a window, and an expert converted by one wait may have left RAM for a card by the next. `experts[i]` is
/// blob i's expert, `pinned(e)` whether it still has a RAM place (without one it has no destination and is skipped), and
/// `convert(e, i)` converts it. False, with the batch kept, when a conversion fails.
template <class Pinned, class Convert>
bool convert_landed_reads(std::vector<FileReads::Blob>& batch, const FileReads::ReadState* states, const int* experts,
                          Pinned&& pinned, Convert&& convert) {
    for (size_t i = 0; i < batch.size(); ++i) {
        if (states[i].load(std::memory_order_acquire) != FileReads::State::Ready || !pinned(experts[i])) continue;
        if (!convert(experts[i], (int) i)) return false;
    }
    batch.clear();
    return true;
}

}  // namespace basalt::core
