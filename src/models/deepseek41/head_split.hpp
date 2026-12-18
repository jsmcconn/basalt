// src/models/deepseek41/head_split.hpp - the output head by vocabulary over two like cards (gpu-mode peer): the main card
// multiplies the first rows of the BF16 output matrix, the peer the rest, and the caller's stream ends with every logit
// in place. A row's logit has the bits of the whole product, whichever part holds it (kernels::native_bf16_mmvq).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace basalt::models::deepseek41 {

class HeadSplit {
public:
    /// The widest window it takes: one column tile of the product.
    static constexpr int kMaxCols = 8;

    static bool supported(int type, int n_in, int n_out);
    /// Whether two cards run the product at the same rate, which the fixed share assumes: one compute capability, one SM count.
    static bool like_cards(int a, int b);
    /// The main card's rows, whole row blocks of the product. The peer's part is smaller: its input and its logits also
    /// cross the bus.
    static int main_rows(int n_out);
    /// The device bytes create() takes on each card.
    static uint64_t main_bytes(int n_out);
    static uint64_t peer_bytes(int n_in, int n_out);

    /// The buffers on both cards beside `weights`, the whole matrix on the main card, which must outlive this. Null when
    /// they do not fit. The caller then places peer_src()'s bytes at peer_dst() and calls warm().
    static std::unique_ptr<HeadSplit> create(const void* weights, int n_in, int n_out, int main_device, int peer_device);
    /// Every stream run() was given has ended.
    ~HeadSplit();
    HeadSplit(const HeadSplit&) = delete;
    HeadSplit& operator=(const HeadSplit&) = delete;

    const uint8_t* peer_src() const { return w0_ + main_weight_bytes_; }
    void* peer_dst() const { return w1_; }
    uint64_t peer_weight_bytes() const { return peer_weight_bytes_; }
    int peer_rows() const { return rows1_; }

    /// Runs the peer's part once, so a request does not pay its first launch. False: the split stays off.
    bool warm();
    /// y[c * n_out + r] for `ncols` Q8_1 columns, enqueued on `stream` (of the main card, current, not capturing). False
    /// when the caller must run the whole product on `stream`, which then writes every logit: a wider window, or a failure
    /// (logged once, the split off from then on). Calls come from one thread at a time, on any of the main card's streams.
    bool run(const void* x_q8_1, float* y, int ncols, void* stream);

private:
    HeadSplit() = default;

    const uint8_t* w0_ = nullptr;
    int n_in_ = 0, rows0_ = 0, rows1_ = 0, main_dev_ = 0, peer_dev_ = 0;
    uint64_t main_weight_bytes_ = 0, peer_weight_bytes_ = 0;
    bool on_ = false;
    // the peer: its rows, its copy of the input, its logits
    void *w1_ = nullptr, *x1_ = nullptr;
    float* y1_ = nullptr;
    cudaStream_t ps_ = nullptr;
    cudaEvent_t out_ = nullptr;   ///< the peer's partial rows are in the output
    // the main card: its part's logits before they take the whole row's stride
    float* y0_ = nullptr;
    cudaEvent_t in_ = nullptr;    ///< the input is ready on main
    cudaEvent_t done_ = nullptr;  ///< the last run's logits are in place, its staging free
};

}  // namespace basalt::models::deepseek41
