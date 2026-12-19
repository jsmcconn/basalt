// src/models/deepseek41/head_split.cpp - the output head by vocabulary over two like cards (head_split.hpp).
#include "models/deepseek41/head_split.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <exception>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kBf16 = 30;
constexpr int kRowBlock = 16;   // rows of one block of the product
constexpr int kMainShare = 9, kShares = 16;

uint64_t logit_bytes(int rows) { return (uint64_t) HeadSplit::kMaxCols * (uint64_t) rows * sizeof(float); }

}  // namespace

bool HeadSplit::supported(int type, int n_in, int n_out) {
    return type == kBf16 && n_in > 0 && n_in % 128 == 0 && n_out % kRowBlock == 0 && main_rows(n_out) > 0;
}

bool HeadSplit::like_cards(int a, int b) {
    if (a == b) return false;
    int access = 0;
    if (cudaDeviceCanAccessPeer(&access, b, a) != cudaSuccess || !access) {
        cudaGetLastError();
        return false;
    }
    for (const cudaDeviceAttr q :
         {cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor, cudaDevAttrMultiProcessorCount}) {
        int va = 0, vb = 0;
        if (cudaDeviceGetAttribute(&va, q, a) != cudaSuccess || cudaDeviceGetAttribute(&vb, q, b) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (va != vb) return false;
    }
    return true;
}

int HeadSplit::main_rows(int n_out) { return n_out / kRowBlock * kMainShare / kShares * kRowBlock; }

uint64_t HeadSplit::main_bytes(int n_out) { return core::cuda_malloc_bytes(logit_bytes(main_rows(n_out))); }

uint64_t HeadSplit::peer_bytes(int n_in, int n_out) {
    const int rows = n_out - main_rows(n_out);
    return core::cuda_malloc_bytes(kernels::native_mmvq_weight_bytes(kBf16, n_in, rows)) +
           core::cuda_malloc_bytes(kernels::native_q8_1_bytes(n_in, kMaxCols)) + core::cuda_malloc_bytes(logit_bytes(rows));
}

std::unique_ptr<HeadSplit> HeadSplit::create(const void* weights, int n_in, int n_out, int main_device, int peer_device) {
    std::unique_ptr<HeadSplit> s(new HeadSplit);
    s->w0_ = static_cast<const uint8_t*>(weights);
    s->n_in_ = n_in;
    s->rows0_ = main_rows(n_out);
    s->rows1_ = n_out - s->rows0_;
    s->main_dev_ = main_device;
    s->peer_dev_ = peer_device;
    s->main_weight_bytes_ = kernels::native_mmvq_weight_bytes(kBf16, n_in, s->rows0_);
    s->peer_weight_bytes_ = kernels::native_mmvq_weight_bytes(kBf16, n_in, s->rows1_);
    const size_t xb = kernels::native_q8_1_bytes(n_in, kMaxCols);
    bool ok = false;
    {
        core::OnDevice peer(peer_device);
        ok = cudaMalloc(&s->w1_, s->peer_weight_bytes_) == cudaSuccess && cudaMalloc(&s->x1_, xb) == cudaSuccess &&
             cudaMalloc((void**) &s->y1_, logit_bytes(s->rows1_)) == cudaSuccess &&
             cudaStreamCreateWithFlags(&s->ps_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&s->out_, cudaEventDisableTiming) == cudaSuccess;
    }
    {
        core::OnDevice main(main_device);
        ok = ok && cudaMalloc((void**) &s->y0_, logit_bytes(s->rows0_)) == cudaSuccess &&
             cudaEventCreateWithFlags(&s->in_, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&s->done_, cudaEventDisableTiming) == cudaSuccess;
    }
    if (ok) return s;
    cudaGetLastError();
    return nullptr;
}

HeadSplit::~HeadSplit() {
    {
        core::OnDevice peer(peer_dev_);
        if (ps_) {
            cudaStreamSynchronize(ps_);
            cudaStreamDestroy(ps_);
        }
        if (out_) cudaEventDestroy(out_);
        if (w1_) cudaFree(w1_);
        if (x1_) cudaFree(x1_);
        if (y1_) cudaFree(y1_);
    }
    core::OnDevice main(main_dev_);
    if (y0_) cudaFree(y0_);
    if (in_) cudaEventDestroy(in_);
    if (done_) cudaEventDestroy(done_);
}

bool HeadSplit::warm() {
    core::OnDevice peer(peer_dev_);
    try {
        if (cudaMemsetAsync(x1_, 0, kernels::native_q8_1_bytes(n_in_, 1), ps_) == cudaSuccess) {
            kernels::native_mmvq(kBf16, w1_, x1_, y1_, n_in_, rows1_, 1, ps_);
            on_ = cudaStreamSynchronize(ps_) == cudaSuccess;
        }
    } catch (const std::exception&) {   // no code for the card, or no launch on it
    }
    if (!on_) cudaGetLastError();
    return on_;
}

bool HeadSplit::run(const void* x_q8_1, float* y, int ncols, void* stream) {
    if (!on_ || ncols < 1 || ncols > kMaxCols) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    const size_t xb = kernels::native_q8_1_bytes(n_in_, ncols);
    const size_t b0 = (size_t) rows0_ * sizeof(float), b1 = (size_t) rows1_ * sizeof(float), row = b0 + b1;
    std::string why;
    const auto ck = [&](cudaError_t e) {
        if (e != cudaSuccess) why = cudaGetErrorString(e);
        return e == cudaSuccess;
    };
    bool ok = false;
    try {
        // one staging for every caller's stream: this run's copies start once the last run's logits are in place
        ok = ck(cudaStreamWaitEvent(st, done_, 0)) && ck(cudaEventRecord(in_, st));
        if (ok) {
            core::OnDevice peer(peer_dev_);
            ok = ck(cudaStreamWaitEvent(ps_, in_, 0)) && ck(cudaMemcpyPeerAsync(x1_, peer_dev_, x_q8_1, main_dev_, xb, ps_));
            if (ok) kernels::native_mmvq(kBf16, w1_, x1_, y1_, n_in_, rows1_, ncols, ps_);
            // Disjoint vocabulary bands can be assembled in parallel. Transfer
            // each column once, directly to its final full-vocabulary offset.
            for (int i = 0; ok && i < ncols; ++i)
                ok = ck(cudaMemcpyPeerAsync(y + (size_t)i * (rows0_ + rows1_) + rows0_, main_dev_,
                                            y1_ + (size_t)i * rows1_, peer_dev_, b1, ps_));
            ok = ok && ck(cudaEventRecord(out_, ps_));
        }
        if (ok) {
            kernels::native_mmvq(kBf16, w0_, x_q8_1, y0_, n_in_, rows0_, ncols, st);
            ok = ck(cudaMemcpy2DAsync(y, row, y0_, b0, b0, (size_t) ncols, cudaMemcpyDeviceToDevice, st)) &&
                 ck(cudaStreamWaitEvent(st, out_, 0)) &&
                 ck(cudaEventRecord(done_, st));
        }
    } catch (const std::exception& e) {
        ok = false;
        why = e.what();
    }
    if (ok) return true;
    cudaGetLastError();
    // A failed enqueue can leave direct writes to y outstanding.
    {
        core::OnDevice peer(peer_dev_);
        cudaStreamSynchronize(ps_);
    }
    on_ = false;
    basalt::log::warn("basalt deepseek41", "the output head runs whole on GPU %d from here: the split failed: %s", main_dev_,
                      why.c_str());
    return false;
}

}  // namespace basalt::models::deepseek41
