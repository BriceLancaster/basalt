// src/models/mistral5/routing_dump.cpp - see routing_dump.hpp.
#include "models/mistral5/routing_dump.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

namespace basalt::models::mistral5 {

std::string& dump_routing_file() {
    static std::string path;
    return path;
}

bool RoutingDump::open(const std::string& path, int layers, int k, int rows_cap, int draft_steps, std::string& err) {
    close();
    if (path.empty()) return true;
    if (layers < 1 || k < 1 || rows_cap < 1) {
        err = "the routing dump has no layers, top-k or rows";
        return false;
    }
    file_ = platform::open_file_utf8(path, "wb");
    if (file_ == nullptr) {
        err = "cannot write " + path;
        return false;
    }
    path_ = path;
    layers_ = layers;
    k_ = k;
    rows_cap_ = rows_cap;
    draft_steps_ = draft_steps > 0 ? draft_steps : 0;
    const size_t win = (size_t) layers_ * (size_t) rows_cap_ * (size_t) k_;
    if (cudaMalloc(&ids_d_, win * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&w_d_, win * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for the routing dump";
        close();
        return false;
    }
    ids_h_.assign(win, 0);
    w_h_.assign(win, 0.f);
    if (draft_steps_ > 0) {
        const size_t dr = (size_t) draft_steps_ * (size_t) rows_cap_ * (size_t) k_;
        if (cudaMalloc(&draft_ids_d_, dr * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&draft_w_d_, dr * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the routing dump";
            close();
            return false;
        }
    }
    return true;
}

void RoutingDump::capture(int layer, int rows, const int32_t* ids, const float* weights, cudaStream_t stream) {
    if (file_ == nullptr || ids == nullptr || weights == nullptr || layer < 0 || layer >= layers_ || rows < 1 ||
        rows > rows_cap_)
        return;
    const size_t n = (size_t) rows * (size_t) k_;
    const size_t at = (size_t) layer * (size_t) rows_cap_ * (size_t) k_;
    if (cudaMemcpyAsync(ids_d_ + at, ids, n * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(w_d_ + at, weights, n * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
}

void RoutingDump::capture_draft(int step, int layer, int rows, const int32_t* ids, const float* weights,
                                cudaStream_t stream) {
    (void) layer;   // draft records are indexed by step; the layer is written from arm_drafts
    if (file_ == nullptr || draft_ids_d_ == nullptr || ids == nullptr || weights == nullptr || step < 0 ||
        step >= draft_steps_ || rows < 1 || rows > rows_cap_)
        return;
    const size_t n = (size_t) rows * (size_t) k_;
    const size_t at = (size_t) step * (size_t) rows_cap_ * (size_t) k_;
    if (cudaMemcpyAsync(draft_ids_d_ + at, ids, n * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(draft_w_d_ + at, weights, n * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
}

void RoutingDump::arm_drafts(int steps, int rows, int layer) {
    if (file_ == nullptr || steps < 1 || rows < 1) return;
    draft_armed_ = steps;
    draft_rows_ = rows;
    draft_layer_ = layer;
}

bool RoutingDump::write_row(int layer, const int32_t* ids, const float* weights, std::string& err) {
    const int32_t rec[2] = {layer, (int32_t) k_};
    if (std::fwrite(rec, sizeof rec, 1, file_) != 1 ||
        std::fwrite(ids, sizeof(int32_t), (size_t) k_, file_) != (size_t) k_ ||
        std::fwrite(weights, sizeof(float), (size_t) k_, file_) != (size_t) k_) {
        err = "cannot write " + path_;
        return false;
    }
    ++records_;
    return true;
}

bool RoutingDump::flush(int rows, std::string& err) {
    if (file_ == nullptr || rows < 1) return true;
    if (rows > rows_cap_) {
        err = "the routing dump window is wider than its buffers";
        return false;
    }
    const size_t win = (size_t) layers_ * (size_t) rows_cap_ * (size_t) k_;
    if (cudaMemcpy(ids_h_.data(), ids_d_, win * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(w_h_.data(), w_d_, win * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "the routing dump read-back failed";
        return false;
    }
    for (int r = 0; r < rows; ++r) {
        for (int l = 0; l < layers_; ++l) {
            const size_t at = ((size_t) l * (size_t) rows_cap_ + (size_t) r) * (size_t) k_;
            if (!write_row(l, ids_h_.data() + at, w_h_.data() + at, err)) return false;
        }
    }
    return true;
}

bool RoutingDump::flush_drafts(std::string& err) {
    if (file_ == nullptr || draft_ids_d_ == nullptr || draft_armed_ < 1 || draft_rows_ < 1) return true;
    const int steps = draft_armed_;
    const int rows = draft_rows_;
    if (steps > draft_steps_ || rows > rows_cap_) {
        err = "the routing dump draft is wider than its buffers";
        return false;
    }
    const size_t dr = (size_t) draft_steps_ * (size_t) rows_cap_ * (size_t) k_;
    std::vector<int32_t> ids(dr);
    std::vector<float> ws(dr);
    if (cudaMemcpy(ids.data(), draft_ids_d_, dr * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(ws.data(), draft_w_d_, dr * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "the routing dump draft read-back failed";
        return false;
    }
    for (int s = 0; s < steps; ++s) {
        for (int r = 0; r < rows; ++r) {
            const size_t at = ((size_t) s * (size_t) rows_cap_ + (size_t) r) * (size_t) k_;
            if (!write_row(draft_layer_, ids.data() + at, ws.data() + at, err)) return false;
        }
    }
    draft_rows_ = 0;
    draft_armed_ = 0;
    return true;
}

void RoutingDump::close() {
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
        if (!path_.empty())
            basalt::log::info("basalt mistral5", "routing dumped %s (%lld records of layer, k, ids, weights)", path_.c_str(),
                              (long long) records_);
    }
    if (ids_d_) cudaFree(ids_d_);
    if (w_d_) cudaFree(w_d_);
    if (draft_ids_d_) cudaFree(draft_ids_d_);
    if (draft_w_d_) cudaFree(draft_w_d_);
    ids_d_ = nullptr;
    w_d_ = nullptr;
    draft_ids_d_ = nullptr;
    draft_w_d_ = nullptr;
    ids_h_.clear();
    w_h_.clear();
    records_ = 0;
    path_.clear();
    draft_layer_ = -1;
    draft_rows_ = 0;
    draft_armed_ = 0;
}

}  // namespace basalt::models::mistral5
