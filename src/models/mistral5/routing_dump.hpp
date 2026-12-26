// src/models/mistral5/routing_dump.hpp - --dump-routing PATH: one binary record per layer per row, the same layout
// qwen4exp writes (int32 layer, int32 k, k int32 ids, k float weights). Off unless the flag named a file: capture and
// flush then return at once.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class RoutingDump {
public:
    RoutingDump() = default;
    RoutingDump(const RoutingDump&) = delete;
    RoutingDump& operator=(const RoutingDump&) = delete;
    ~RoutingDump() { close(); }

    /// Opens `path` and allocates the window and draft capture buffers. False with `err` set on failure.
    bool open(const std::string& path, int moe_layers, int k, int rows_cap, int draft_steps, std::string& err);
    bool on() const { return file_ != nullptr; }

    /// Device to device: this layer's ids and weights of `rows` rows into the window buffers. No-op when off.
    void capture(int layer, int rows, const int32_t* ids, const float* weights, cudaStream_t stream);
    /// The MTP layer of draft step `step` (one row, or `rows` rows of a batch draft). No-op when off.
    void capture_draft(int step, int layer, int rows, const int32_t* ids, const float* weights, cudaStream_t stream);

    /// After the window has synced: host copies and writes one record per row per captured layer.
    bool flush(int rows, std::string& err);
    /// After the drafter has synced: writes the captured draft steps.
    bool flush_drafts(int steps, std::string& err);

    void close();

private:
    bool write_row(int layer, const int32_t* ids, const float* weights, std::string& err);

    std::FILE* file_ = nullptr;
    int layers_ = 0, k_ = 0, rows_cap_ = 0, draft_steps_ = 0, draft_layer_ = -1, draft_rows_ = 0;
    int32_t* ids_d_ = nullptr;
    float* w_d_ = nullptr;
    int32_t* draft_ids_d_ = nullptr;
    float* draft_w_d_ = nullptr;
    std::vector<int32_t> ids_h_;
    std::vector<float> w_h_;
    int64_t records_ = 0;
    std::string path_;
};

/// --dump-routing PATH (empty: off), set while the flags are read.
std::string& dump_routing_file();

}  // namespace basalt::models::mistral5
